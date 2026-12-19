"""Bug regression: deep_gemm contiguous path must apply gemm1_alpha + clamp.

MiniMax-M3-MXFP8 (swigluoai) and gpt-oss route gated-SiLU experts through
DeepGemmRunnerCore with ``gemm1_alpha`` and ``gemm1_clamp_limit`` set. The
contiguous (deepep-normal/compact) path dropped both parameters and computed
plain ``silu(gate) * up``, silently corrupting routed-expert outputs; only the
masked (low-latency) path applied the correct
``min(gate, limit) * sigmoid(alpha * gate) * (clamp(up, +-limit) + 1)``.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GPT_OSS_ALPHA = 1.702
GPT_OSS_LIMIT = 7.0
NUM_LOCAL_EXPERTS = 4
HIDDEN = 128
INTERMEDIATE = 256
ROWS = 64


def _reference_activation(gate_up: torch.Tensor) -> torch.Tensor:
    # The masked path's kernel semantics (ep_moe_kernels GEMM1_ALPHA branch):
    # min(gate, limit) * sigmoid(alpha * gate) * (clamp(up, +-limit) + 1).
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate = gate.clamp(min=None, max=GPT_OSS_LIMIT)
    up = up.clamp(min=-GPT_OSS_LIMIT, max=GPT_OSS_LIMIT)
    return gate * torch.sigmoid(gate * GPT_OSS_ALPHA) * (up + 1.0)


def _torch_per_token_group_quant_fp8(x: torch.Tensor, group_size: int, **kwargs):
    """Pure-torch stand-in for sglang_per_token_group_quant_fp8 (row-major
    fp32 scales), so the runner unit test runs on CPU CI."""
    rows, cols = x.shape
    groups = cols // group_size
    xf = x.float().view(rows, groups, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    scale = (amax / 448.0).squeeze(-1)
    q = (xf / scale[:, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(rows, cols), scale.view(rows, groups)


def _plain_silu_and_mul(input, out, **kwargs):
    gate, up = input.float().chunk(2, dim=-1)
    torch.mul(
        torch.nn.functional.silu(gate).to(out.dtype), up.to(out.dtype), out=out
    )
    return out


def _make_runner(dg, weight_dtype: torch.dtype):
    return dg.DeepGemmRunnerCore(
        MoeRunnerConfig(
            num_experts=NUM_LOCAL_EXPERTS,
            num_local_experts=NUM_LOCAL_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            top_k=2,
            activation="silu",
            is_gated=True,
            gemm1_alpha=GPT_OSS_ALPHA,
            gemm1_clamp_limit=GPT_OSS_LIMIT,
        )
    )


def _install_mocks(test_case, dg, gate_up: torch.Tensor):
    """Substitute both GEMMs; capture what the activation fed into GEMM-2."""
    captured = {}

    def grouped_gemm(inputs, weight, output, m_indices, **kwargs):
        # fp8 passes weight as a (tensor, scale) tuple; bf16 as a raw tensor.
        w = weight[0] if isinstance(weight, tuple) else weight
        if w.shape[1] == 2 * INTERMEDIATE:
            output.copy_(gate_up)
        else:
            # GEMM-2: record the (possibly quantized) down input as the
            # activation's product, dequantized for comparison. The fp8 path
            # passes a (tensor, scale) tuple; bf16 passes the raw tensor.
            if isinstance(inputs, tuple):
                q, scale = inputs
                captured["down_input"] = (
                    q.detach().clone(),
                    scale.detach().clone(),
                )
            else:
                captured["down_input"] = (inputs.detach().clone(), None)

    gemm = Mock(side_effect=grouped_gemm)
    enter_scope(
        test_case, patch.object(dg.deep_gemm_wrapper, "grouped_gemm_nt_f8f8bf16_contig", gemm)
    )
    enter_scope(
        test_case, patch.object(dg.deep_gemm_wrapper, "grouped_gemm_nt_bf16_contig", gemm)
    )
    enter_scope(
        test_case, patch.object(dg.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False)
    )
    enter_scope(
        test_case,
        patch.object(dg.deep_gemm_wrapper, "DEEPGEMM_NEED_TMA_ALIGNED_SCALES", False),
    )
    enter_scope(test_case, patch.object(dg, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE))
    enter_scope(
        test_case,
        patch.object(dg, "get_parallel", lambda: SimpleNamespace(tp_group=None)),
    )
    enter_scope(test_case, patch.object(dg, "is_allocation_symmetric", lambda: False))
    # _legacy_silu_and_mul is CUDA-only at import time; supply the plain
    # silu*mul it would compute so the CPU test fails on the dropped
    # alpha/clamp semantics rather than on a missing symbol.
    if dg._legacy_silu_and_mul is None:
        enter_scope(test_case, patch.object(dg, "_legacy_silu_and_mul", _plain_silu_and_mul))
    # The activation branches lazily import the triton quantizer; substitute
    # the equivalent pure-torch computation so the dispatch stays under test
    # on CPU.
    import sglang.kernels.ops.quantization.fp8_kernel as fp8_kernel

    enter_scope(
        test_case,
        patch.object(fp8_kernel, "sglang_per_token_group_quant_fp8", _torch_per_token_group_quant_fp8),
    )
    return captured


def _dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # sglang_per_token_group_quant_fp8 layout: scale [rows, K/128] fp32.
    rows, cols = q.shape
    groups = cols // 128
    qf = q.float().view(rows, groups, 128)
    sf = scale.float().view(rows, groups, 1)
    return (qf * sf).view(rows, cols)


class TestDeepGemmContiguousGemm1Alpha(CustomTestCase):
    def test_bf16_contiguous_applies_alpha_and_clamp(self):
        from sglang.srt.layers.moe.moe_runner import deep_gemm as dg

        torch.manual_seed(0)
        gate_up = (
            torch.randn(ROWS, 2 * INTERMEDIATE, dtype=torch.bfloat16) * 6
        ).contiguous()
        expected = _reference_activation(gate_up)

        captured = _install_mocks(self, dg, gate_up)
        runner = _make_runner(dg, torch.bfloat16)
        runner_input = dg.DeepGemmRunnerInput(
            hidden_states=torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16),
            hidden_states_scale=torch.ones((ROWS, 1)),
            m_indices=torch.zeros(ROWS, dtype=torch.int32),
            use_masked_gemm=False,
        )
        state = {
            "all_tokens": ROWS,
            "hidden_states_device": gate_up.device,
            "hidden_states_shape": (ROWS, HIDDEN),
        }
        out = runner.run(
            runner_input,
            dg.DeepGemmMoeQuantInfo(
                w13_weight=torch.empty(
                    (NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN),
                    dtype=torch.bfloat16,
                ),
                w2_weight=torch.empty(
                    (NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE), dtype=torch.bfloat16
                ),
            ),
            state,
        )
        self.assertEqual(out.hidden_states.shape, (ROWS, HIDDEN))
        down = captured["down_input"]
        # BF16 path feeds GEMM-2 the raw activated tensor.
        actual = (
            down[0].float() if down[1] is None else _dequant(down[0], down[1])
        )
        self.assertTrue(
            torch.allclose(actual, expected, atol=2e-2, rtol=2e-2),
            msg=(
                "contiguous bf16 path dropped gemm1_alpha/clamp: "
                f"max_abs_diff={float((actual - expected).abs().max()):.4f}"
            ),
        )

    def test_fp8_contiguous_applies_alpha_and_clamp(self):
        from sglang.srt.layers.moe.moe_runner import deep_gemm as dg

        torch.manual_seed(1)
        gate_up = (
            torch.randn(ROWS, 2 * INTERMEDIATE, dtype=torch.bfloat16) * 6
        ).contiguous()
        expected = _reference_activation(gate_up)

        captured = _install_mocks(self, dg, gate_up)
        runner = _make_runner(dg, torch.float8_e4m3fn)
        runner_input = dg.DeepGemmRunnerInput(
            hidden_states=torch.empty((ROWS, HIDDEN), dtype=torch.float8_e4m3fn),
            hidden_states_scale=torch.ones((ROWS, 1)),
            m_indices=torch.zeros(ROWS, dtype=torch.int32),
            use_masked_gemm=False,
        )
        state = {
            "all_tokens": ROWS,
            "hidden_states_device": gate_up.device,
            "hidden_states_shape": (ROWS, HIDDEN),
        }
        runner.run(
            runner_input,
            dg.DeepGemmMoeQuantInfo(
                w13_weight=torch.empty(
                    (NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN),
                    dtype=torch.float8_e4m3fn,
                ),
                w2_weight=torch.empty(
                    (NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE), dtype=torch.float8_e4m3fn
                ),
                use_fp8=True,
                w13_scale=torch.ones(
                    (NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 128)
                ),
                w2_scale=torch.ones((NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 128)),
                block_shape=[128, 128],
            ),
            state,
        )
        down = captured["down_input"]
        actual = down[0].float() if down[1] is None else _dequant(down[0], down[1])
        self.assertTrue(
            # e4m3's top-binade ULP gives up to ~3.6% inherent error (half-ULP
            # of 32 at magnitude 448); the dropped-alpha bug produces absolute
            # diffs in the hundreds.
            torch.allclose(actual, expected, atol=0.5, rtol=5e-2),
            msg=(
                "contiguous fp8 path dropped gemm1_alpha/clamp: "
                f"max_abs_diff={float((actual - expected).abs().max()):.4f}"
            ),
        )


if __name__ == "__main__":
    unittest.main()
