from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from flashinfer_bench.apply import apply
from flashinfer_bench.integration.patch_manager import PatchSpec
from flashinfer_bench.integration.utils import ArgBinder

# The fused_add_rmsnorm_h* definitions fix epsilon at 1e-6.
_DEFINITION_EPS = 1e-6


def _def_name_resolver(weight):
    return f"fused_add_rmsnorm_h{weight.shape[0]}"


class RMSNormAdapter:
    """Adapter for flashinfer.norm.fused_add_rmsnorm.

    ``flashinfer.norm.fused_add_rmsnorm`` works in place and returns None: it adds
    ``input`` into ``residual`` and writes the normalized result into ``input``. The
    ``fused_add_rmsnorm_h*`` definitions are value-returning instead, so when a solution
    is dispatched the wrapper writes its output back to keep the FlashInfer contract.
    """

    def targets(self) -> List[PatchSpec]:
        return [
            PatchSpec(
                path="flashinfer.norm.fused_add_rmsnorm",
                kind="function",
                name="fused_add_rmsnorm",
                ctx_key="rmsnorm",
            )
        ]

    def make_wrapper(self, spec: PatchSpec, orig: Callable[..., Any]) -> Callable[..., Any]:
        binder = ArgBinder.from_callable(orig)

        def wrapper(*args, **kwargs):
            bound = binder.bind(args, kwargs)
            input_tensor: torch.Tensor = bound["input"]
            residual: torch.Tensor = bound["residual"]
            weight: torch.Tensor = bound["weight"]
            eps = bound.get("eps", _DEFINITION_EPS)

            # Compatibility checks
            if (
                input_tensor.dtype != torch.bfloat16
                or residual.dtype != torch.bfloat16
                or weight.dtype != torch.bfloat16
            ):
                return orig(*args, **kwargs)
            if input_tensor.shape != residual.shape or input_tensor.shape[1] != weight.shape[0]:
                return orig(*args, **kwargs)
            # The definitions hardcode eps, so other values must use the original kernel.
            if abs(float(eps) - _DEFINITION_EPS) > 1e-12:
                return orig(*args, **kwargs)

            def_name = _def_name_resolver(weight)
            rk: Dict[str, Any] = {
                "hidden_states": input_tensor,
                "residual": residual,
                "weight": weight,
            }

            fell_back = False

            def _fallback(**_rk):
                nonlocal fell_back
                fell_back = True
                return orig(*args, **kwargs)

            ret = apply(def_name, kwargs=rk, fallback=_fallback)
            if fell_back:
                # The original kernel already updated input and residual in place.
                return ret

            # A solution returned the normalized output without touching its inputs.
            # Apply the in-place updates that callers of fused_add_rmsnorm rely on.
            residual.add_(input_tensor)
            input_tensor.copy_(ret)
            return None

        return wrapper
