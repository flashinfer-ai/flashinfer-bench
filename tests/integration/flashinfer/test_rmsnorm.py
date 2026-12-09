import sys

import pytest
import torch

from flashinfer_bench.apply import ApplyConfig, ApplyRuntime
from flashinfer_bench.data import (
    AxisConst,
    AxisVar,
    BuildSpec,
    Correctness,
    Definition,
    Environment,
    Evaluation,
    EvaluationStatus,
    Performance,
    RandomInput,
    Solution,
    SourceFile,
    SupportedLanguages,
    TensorSpec,
    Trace,
    TraceSet,
    Workload,
)

_EPS = 1e-6

_SOLUTION_SRC = (
    "import torch\n"
    "def run(hidden_states, residual, weight):\n"
    "    x = hidden_states.to(torch.float32) + residual.to(torch.float32)\n"
    "    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)\n"
    "    y = (x * inv_rms) * weight.to(torch.float32)\n"
    "    return y.to(hidden_states.dtype)\n"
)


def _reference_fused_add_rmsnorm(inp, res, weight, eps=_EPS):
    x = inp.to(torch.float32) + res.to(torch.float32)
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x.to(inp.dtype), ((x * inv_rms) * weight.to(torch.float32)).to(inp.dtype)


def _make_trace_set(tmp_path, H, B):
    def_name = f"fused_add_rmsnorm_h{H}"

    definition = Definition(
        name=def_name,
        op_type="rmsnorm",
        axes={"M": AxisVar(), "H": AxisConst(value=H)},
        inputs={
            "hidden_states": TensorSpec(shape=["M", "H"], dtype="bfloat16"),
            "residual": TensorSpec(shape=["M", "H"], dtype="bfloat16"),
            "weight": TensorSpec(shape=["H"], dtype="bfloat16"),
        },
        outputs={"output": TensorSpec(shape=["M", "H"], dtype="bfloat16")},
        reference=("def run(hidden_states, residual, weight):\n    return hidden_states\n"),
    )

    solution = Solution(
        name=f"{def_name}__python_direct_call",
        definition=def_name,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content=_SOLUTION_SRC)],
        description="Tests",
    )

    workload = Workload(
        axes={"M": B}, inputs={"hidden_states": RandomInput(), "residual": RandomInput()}, uuid="w0"
    )
    trace = Trace(
        definition=def_name,
        workload=workload,
        solution=solution.name,
        evaluation=Evaluation(
            status=EvaluationStatus.PASSED,
            log="/dev/null",
            environment=Environment(hardware="cpu", libs={}),
            timestamp="now",
            correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
            performance=Performance(latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0),
        ),
    )

    return TraceSet(
        root=tmp_path,
        definitions={def_name: definition},
        solutions={def_name: [solution]},
        traces={def_name: [trace]},
    )


def _make_runtime(tmp_path, monkeypatch, H, B):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    return ApplyRuntime(_make_trace_set(tmp_path, H, B), ApplyConfig())


def test_rmsnorm_adapter_substitution(tmp_path, monkeypatch):
    """
    Integration-style test that mirrors test_ragged_prefill_adapter_substitution.

    It constructs a minimal TraceSet containing a python solution for a
    definition whose name matches the RMSNorm adapter resolver
    (fused_add_rmsnorm_h{hidden}). Then it installs an ApplyRuntime and calls
    flashinfer.norm.fused_add_rmsnorm(...) to ensure the adapter dispatches to
    the python solution and keeps the in-place contract of the FlashInfer API:
    residual += input, input = rmsnorm(residual) * weight, return None.
    """

    import flashinfer  # type: ignore

    B = 2
    H = 8
    dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(0)

    inp = torch.randn((B, H), generator=gen).to(dtype)
    res = torch.randn((B, H), generator=gen).to(dtype)
    w = torch.randn((H,), generator=gen).to(dtype)
    expected_res, expected_out = _reference_fused_add_rmsnorm(inp, res, w)

    runtime = _make_runtime(tmp_path, monkeypatch, H, B)
    with runtime:
        # Call the function in the real flashinfer package; adapter should patch it
        out = flashinfer.norm.fused_add_rmsnorm(inp, res, w)

    assert out is None
    torch.testing.assert_close(res, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(inp, expected_out, rtol=0, atol=0)


def _make_wrapper(calls):
    from flashinfer_bench.integration.flashinfer.adapters.rmsnorm import RMSNormAdapter

    def fused_add_rmsnorm(input, residual, weight, eps=1e-6, enable_pdl=None):
        calls.append(eps)
        new_res, new_out = _reference_fused_add_rmsnorm(input, residual, weight, eps)
        residual.copy_(new_res)
        input.copy_(new_out)

    adapter = RMSNormAdapter()
    return adapter.make_wrapper(adapter.targets()[0], fused_add_rmsnorm)


def test_rmsnorm_adapter_custom_eps_uses_original(tmp_path, monkeypatch):
    """The definitions fix eps at 1e-6, so other eps values must not dispatch."""
    B = 2
    H = 8
    dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(1)
    inp = torch.randn((B, H), generator=gen).to(dtype)
    res = torch.randn((B, H), generator=gen).to(dtype)
    w = torch.randn((H,), generator=gen).to(dtype)
    expected_res, expected_out = _reference_fused_add_rmsnorm(inp, res, w, eps=1e-5)

    calls = []
    wrapper = _make_wrapper(calls)
    runtime = _make_runtime(tmp_path, monkeypatch, H, B)
    with runtime:
        out = wrapper(inp, res, w, eps=1e-5)

    assert out is None
    assert calls == [1e-5]
    torch.testing.assert_close(res, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(inp, expected_out, rtol=0, atol=0)


def test_rmsnorm_adapter_fallback_updates_in_place_once(tmp_path, monkeypatch):
    """On an apply miss the original kernel runs once and its in-place result is kept."""
    B = 2
    H = 8
    dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(2)
    inp = torch.randn((B, H), generator=gen).to(dtype)
    res = torch.randn((B, H), generator=gen).to(dtype)
    w = torch.randn((H,), generator=gen).to(dtype)
    expected_res, expected_out = _reference_fused_add_rmsnorm(inp, res, w)

    calls = []
    wrapper = _make_wrapper(calls)
    # Runtime has a definition for a different hidden size, so this call misses.
    runtime = _make_runtime(tmp_path, monkeypatch, H * 2, B)
    with runtime:
        out = wrapper(inp, res, w)

    assert out is None
    assert calls == [1e-6]
    torch.testing.assert_close(res, expected_res, rtol=0, atol=0)
    torch.testing.assert_close(inp, expected_out, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main(sys.argv)
