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


if __name__ == "__main__":
    pytest.main(sys.argv)
