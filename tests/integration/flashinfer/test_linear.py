import sys

import pytest
import torch

import flashinfer_bench.integration.flashinfer.adapters.linear as linear_mod
from flashinfer_bench.integration.flashinfer.adapters.linear import LinearAdapter


class _CudaLike(torch.Tensor):
    """CPU tensor that reports is_cuda=True so the adapter's device gate passes."""

    @property
    def is_cuda(self):
        return True


def test_linear_adapter_dispatches_through_apply(monkeypatch):
    calls = []

    def fake_apply(def_name, *, kwargs=None, fallback=None):
        calls.append((def_name, kwargs))
        return kwargs["A"] @ kwargs["B"].t() + 1

    monkeypatch.setattr(linear_mod, "apply", fake_apply)

    orig_calls = []

    def orig(*args, **kwargs):
        orig_calls.append(1)
        return torch.nn.functional.linear(*args, **kwargs)

    spec = LinearAdapter().targets()[0]
    wrapper = LinearAdapter().make_wrapper(spec, orig)

    x = torch.randn(2, 3, 8, dtype=torch.float16).as_subclass(_CudaLike)
    w = torch.randn(4, 8, dtype=torch.float16).as_subclass(_CudaLike)

    out = wrapper(x, w)

    assert orig_calls == []
    assert len(calls) == 1
    def_name, rk = calls[0]
    assert def_name == "gemm_n4_k8"
    assert set(rk) == {"A", "B"}
    assert tuple(rk["A"].shape) == (6, 8)
    assert rk["B"] is w
    assert tuple(out.shape) == (2, 3, 4)


def test_linear_adapter_dtype_mismatch_falls_back(tmp_path, monkeypatch):
    """bf16 activations must not reach a solution built for an fp16 GEMM definition."""
    from flashinfer_bench.apply import ApplyConfig, ApplyConfigRegistry, ApplyRuntime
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

    monkeypatch.setenv("FIB_CACHE_PATH", str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()

    definition = Definition(
        name="gemm_n4_k8",
        op_type="gemm",
        axes={"M": AxisVar(), "N": AxisConst(value=4), "K": AxisConst(value=8)},
        inputs={
            "A": TensorSpec(shape=["M", "K"], dtype="float16"),
            "B": TensorSpec(shape=["N", "K"], dtype="float16"),
        },
        outputs={"C": TensorSpec(shape=["M", "N"], dtype="float16")},
        reference="import torch\n\ndef run(A, B):\n    return torch.matmul(A, B.T)\n",
    )
    solution = Solution(
        name="gemm_n4_k8_sol",
        definition="gemm_n4_k8",
        author="t",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="def run(A, B):\n    return (A @ B.T) + 1\n")],
    )
    evaluation = Evaluation(
        status=EvaluationStatus.PASSED,
        log="log",
        environment=Environment(hardware="cpu"),
        timestamp="t",
        correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
        performance=Performance(latency_ms=0.5, reference_latency_ms=1.0, speedup_factor=2.0),
    )
    workload = Workload(axes={"M": 6}, inputs={"A": RandomInput(), "B": RandomInput()}, uuid="w6")
    trace_set = TraceSet(
        root=None,
        definitions={"gemm_n4_k8": definition},
        solutions={"gemm_n4_k8": [solution]},
        traces={
            "gemm_n4_k8": [
                Trace(
                    definition="gemm_n4_k8",
                    workload=workload,
                    solution="gemm_n4_k8_sol",
                    evaluation=evaluation,
                )
            ]
        },
    )

    monkeypatch.setattr(ApplyRuntime, "_stack", [])
    monkeypatch.setattr(ApplyRuntime, "_env_initialized", True)
    runtime = ApplyRuntime(trace_set, ApplyConfigRegistry(default=ApplyConfig(aot_ratio=1.0)))

    orig_calls = []

    def orig(*args, **kwargs):
        orig_calls.append(args[0].dtype)
        return torch.nn.functional.linear(*args, **kwargs)

    spec = LinearAdapter().targets()[0]
    wrapper = LinearAdapter().make_wrapper(spec, orig)

    w16 = torch.randn(4, 8, dtype=torch.float16)
    x16 = torch.randn(2, 3, 8, dtype=torch.float16)

    with runtime:
        out_bf16 = wrapper(
            x16.to(torch.bfloat16).as_subclass(_CudaLike),
            w16.to(torch.bfloat16).as_subclass(_CudaLike),
        )
        out_fp16 = wrapper(x16.as_subclass(_CudaLike), w16.as_subclass(_CudaLike))

    # bf16 call went to the original op and kept its dtype
    assert orig_calls == [torch.bfloat16]
    assert out_bf16.dtype == torch.bfloat16
    # fp16 call matched the definition and ran the solution
    assert out_fp16.dtype == torch.float16
    expected = (x16.reshape(-1, 8) @ w16.T + 1).reshape(2, 3, 4)
    assert torch.equal(out_fp16.as_subclass(torch.Tensor), expected)


if __name__ == "__main__":
    pytest.main(sys.argv)
