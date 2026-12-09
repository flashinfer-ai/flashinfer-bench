import math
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
    Solution,
    SourceFile,
    SupportedLanguages,
    TensorSpec,
    Trace,
    TraceSet,
    Workload,
)


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="CUDA devices not available")
def test_mla_paged_decode_apply_substitution_ps1(tmp_path, monkeypatch):
    import flashinfer  # type: ignore

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Config constrained by adapter checks
    H = 16
    D_ckv = 512
    D_kpe = 64
    PS = 1

    # Build tiny problem (page_size = 1, two requests)
    B = 2
    kv_len_arr = torch.tensor([3, 2], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
    kv_indices = torch.arange(5, dtype=torch.int32, device=device)

    # Decode case: qo_indptr increments by 1
    qo_indptr_decode = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    q_nope_decode = torch.randn(B, H, D_ckv, dtype=dtype, device=device)
    q_pe_decode = torch.zeros(B, H, D_kpe, dtype=dtype, device=device)
    ckv = torch.randn(kv_indptr[-1], PS, D_ckv, dtype=dtype, device=device)
    kpe = torch.zeros(kv_indptr[-1], PS, D_kpe, dtype=dtype, device=device)
    sm_scale = 1.0 / math.sqrt(float(D_ckv + D_kpe))

    ws = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    mla = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws)
    mla.plan(
        qo_indptr_decode,
        kv_indptr,
        kv_indices,
        kv_len_arr,
        H,
        D_ckv,
        D_kpe,
        PS,
        causal=True,
        sm_scale=sm_scale,
        q_data_type=q_nope_decode.dtype,
        kv_data_type=ckv.dtype,
    )

    # Minimal MLA decode Definition matching canonical JSON
    def_name_decode = "mla_paged_decode_h16_ckv512_kpe64_ps1"
    def_decode = Definition(
        name=def_name_decode,
        op_type="mla",
        axes={
            "batch_size": AxisVar(),
            "num_qo_heads": AxisConst(value=H),
            "head_dim_ckv": AxisConst(value=D_ckv),
            "head_dim_kpe": AxisConst(value=D_kpe),
            "page_size": AxisConst(value=PS),
            "num_pages": AxisVar(),
            "len_indptr": AxisVar(),
            "num_kv_indices": AxisVar(),
        },
        inputs={
            "q_nope": TensorSpec(
                shape=["batch_size", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            ),
            "q_pe": TensorSpec(
                shape=["batch_size", "num_qo_heads", "head_dim_kpe"], dtype="bfloat16"
            ),
            "ckv_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_ckv"], dtype="bfloat16"
            ),
            "kpe_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_kpe"], dtype="bfloat16"
            ),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(
                shape=["batch_size", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            )
        },
        reference=(
            "def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):\n    return q_nope\n"
        ),
    )
    sol_decode = Solution(
        name=f"{def_name_decode}__python_direct_call",
        definition=def_name_decode,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["gpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[
            SourceFile(
                path="main.py",
                content=(
                    "import torch\n"
                    "import flashinfer\n"
                    "def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):\n"
                    "    return '__SUB__mla_decode__'\n"
                ),
            )
        ],
        description="Tests",
    )

    # Enable apply runtime with only decode definition registered
    wl_dec = Workload(
        axes={
            "batch_size": B,
            "num_pages": int(kv_indptr[-1].item()),
            "len_indptr": B + 1,
            "num_kv_indices": int(kv_indptr[-1].item()),
        },
        inputs={},
        uuid="wd",
    )
    trace_set = TraceSet(
        root=tmp_path,
        definitions={def_name_decode: def_decode},
        solutions={def_name_decode: [sol_decode]},
        traces={
            def_name_decode: [
                Trace(
                    definition=def_name_decode,
                    workload=wl_dec,
                    solution=sol_decode.name,
                    evaluation=Evaluation(
                        status=EvaluationStatus.PASSED,
                        log="/dev/null",
                        environment=Environment(hardware="gpu", libs={}),
                        timestamp="now",
                        correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
                        performance=Performance(
                            latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0
                        ),
                    ),
                )
            ]
        },
    )

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(trace_set, ApplyConfig())

    with runtime:
        # Decode through adapter
        mla_d = flashinfer.mla.BatchMLAPagedAttentionWrapper(torch.zeros_like(ws))
        mla_d.plan(
            qo_indptr_decode,
            kv_indptr,
            kv_indices,
            kv_len_arr,
            H,
            D_ckv,
            D_kpe,
            PS,
            causal=True,
            sm_scale=sm_scale,
            q_data_type=q_nope_decode.dtype,
            kv_data_type=ckv.dtype,
        )
        out_decode_apply = mla_d.run(q_nope_decode, q_pe_decode, ckv, kpe)
        assert out_decode_apply == "__SUB__mla_decode__"


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="CUDA devices not available")
def test_mla_paged_prefill_apply_substitution(tmp_path, monkeypatch):
    import flashinfer  # type: ignore

    device = torch.device("cuda")
    dtype = torch.bfloat16

    H, D_ckv, D_kpe, PS = 16, 512, 64, 1
    B = 2
    kv_len_arr = torch.tensor([3, 2], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
    kv_indices = torch.arange(5, dtype=torch.int32, device=device)
    qo_indptr_prefill = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    q_nope_prefill = torch.randn(qo_indptr_prefill[-1], H, D_ckv, dtype=dtype, device=device)
    q_pe_prefill = torch.zeros(qo_indptr_prefill[-1], H, D_kpe, dtype=dtype, device=device)
    ckv = torch.randn(kv_indptr[-1], PS, D_ckv, dtype=dtype, device=device)
    kpe = torch.zeros(kv_indptr[-1], PS, D_kpe, dtype=dtype, device=device)
    sm_scale = 1.0 / math.sqrt(float(D_ckv + D_kpe))

    ws = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    mla_p = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws)
    mla_p.plan(
        qo_indptr_prefill,
        kv_indptr,
        kv_indices,
        kv_len_arr,
        H,
        D_ckv,
        D_kpe,
        PS,
        causal=True,
        sm_scale=sm_scale,
        q_data_type=q_nope_prefill.dtype,
        kv_data_type=ckv.dtype,
    )

    def_name_prefill = "mla_paged_prefill_causal_h16_ckv512_kpe64_ps1"
    def_prefill = Definition(
        name=def_name_prefill,
        op_type="mla",
        axes={
            "num_qo_heads": AxisConst(value=H),
            "head_dim_ckv": AxisConst(value=D_ckv),
            "head_dim_kpe": AxisConst(value=D_kpe),
            "page_size": AxisConst(value=PS),
            "len_indptr": AxisVar(),
            "total_q": AxisVar(),
            "num_kv_indices": AxisVar(),
            "num_pages": AxisVar(),
        },
        inputs={
            "q_nope": TensorSpec(
                shape=["total_q", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            ),
            "q_pe": TensorSpec(shape=["total_q", "num_qo_heads", "head_dim_kpe"], dtype="bfloat16"),
            "ckv_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_ckv"], dtype="bfloat16"
            ),
            "kpe_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_kpe"], dtype="bfloat16"
            ),
            "qo_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(
                shape=["total_q", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            )
        },
        reference=(
            "def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):\n    return q_nope\n"
        ),
    )
    sol_prefill = Solution(
        name=f"{def_name_prefill}__python_direct_call",
        definition=def_name_prefill,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["gpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[
            SourceFile(
                path="main.py",
                content=(
                    "import torch\n"
                    "import flashinfer\n"
                    "def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):\n"
                    "    return '__SUB__mla_prefill__'\n"
                ),
            )
        ],
        description="Tests",
    )

    wl_pre = Workload(
        axes={
            "len_indptr": B + 1,
            "total_q": int(qo_indptr_prefill[-1].item()),
            "num_kv_indices": int(kv_indptr[-1].item()),
            "num_pages": int(kv_indptr[-1].item()),
        },
        inputs={},
        uuid="wp",
    )
    trace_set = TraceSet(
        root=tmp_path,
        definitions={def_name_prefill: def_prefill},
        solutions={def_name_prefill: [sol_prefill]},
        traces={
            def_name_prefill: [
                Trace(
                    definition=def_name_prefill,
                    workload=wl_pre,
                    solution=sol_prefill.name,
                    evaluation=Evaluation(
                        status=EvaluationStatus.PASSED,
                        log="/dev/null",
                        environment=Environment(hardware="gpu", libs={}),
                        timestamp="now",
                        correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
                        performance=Performance(
                            latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0
                        ),
                    ),
                )
            ]
        },
    )

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(trace_set, ApplyConfig())

    with runtime:
        out_prefill_apply = mla_p.run(q_nope_prefill, q_pe_prefill, ckv, kpe)
        assert out_prefill_apply == "__SUB__mla_prefill__"


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="CUDA devices not available")
def test_mla_paged_decode_apply_substitution_ps64(tmp_path, monkeypatch):
    import flashinfer  # type: ignore

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Config constrained by adapter checks
    H = 16
    D_ckv = 512
    D_kpe = 64
    PS = 64

    # Build problem (page_size = 64, two requests)
    # Seq0: 128 kv tokens (2 pages), Seq1: 192 kv tokens (3 pages) => total 5 pages
    B = 2
    num_pages = 5
    kv_len_arr = torch.tensor([128, 192], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    kv_indices = torch.arange(num_pages, dtype=torch.int32, device=device)

    # Decode case: qo_indptr increments by 1
    qo_indptr_decode = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    q_nope_decode = torch.randn(B, H, D_ckv, dtype=dtype, device=device)
    q_pe_decode = torch.zeros(B, H, D_kpe, dtype=dtype, device=device)
    ckv = torch.randn(num_pages, PS, D_ckv, dtype=dtype, device=device)
    kpe = torch.zeros(num_pages, PS, D_kpe, dtype=dtype, device=device)
    sm_scale = 1.0 / math.sqrt(float(D_ckv + D_kpe))

    ws = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    mla = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws)
    mla.plan(
        qo_indptr_decode,
        kv_indptr,
        kv_indices,
        kv_len_arr,
        H,
        D_ckv,
        D_kpe,
        PS,
        causal=True,
        sm_scale=sm_scale,
        q_data_type=q_nope_decode.dtype,
        kv_data_type=ckv.dtype,
    )

    # Minimal MLA decode Definition matching canonical JSON
    def_name_decode = "mla_paged_decode_h16_ckv512_kpe64_ps64"
    def_decode = Definition(
        name=def_name_decode,
        op_type="mla",
        axes={
            "batch_size": AxisVar(),
            "num_qo_heads": AxisConst(value=H),
            "head_dim_ckv": AxisConst(value=D_ckv),
            "head_dim_kpe": AxisConst(value=D_kpe),
            "page_size": AxisConst(value=PS),
            "num_pages": AxisVar(),
            "len_indptr": AxisVar(),
            "num_kv_indices": AxisVar(),
        },
        inputs={
            "q_nope": TensorSpec(
                shape=["batch_size", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            ),
            "q_pe": TensorSpec(
                shape=["batch_size", "num_qo_heads", "head_dim_kpe"], dtype="bfloat16"
            ),
            "ckv_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_ckv"], dtype="bfloat16"
            ),
            "kpe_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_kpe"], dtype="bfloat16"
            ),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(
                shape=["batch_size", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            )
        },
        reference=(
            "def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):\n    return q_nope\n"
        ),
    )
    sol_decode = Solution(
        name=f"{def_name_decode}__python_direct_call",
        definition=def_name_decode,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["gpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[
            SourceFile(
                path="main.py",
                content=(
                    "import torch\n"
                    "import flashinfer\n"
                    "def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):\n"
                    "    return '__SUB__mla_decode__'\n"
                ),
            )
        ],
        description="Tests",
    )

    # Enable apply runtime with only decode definition registered
    wl_dec = Workload(
        axes={
            "batch_size": B,
            "num_pages": num_pages,
            "len_indptr": B + 1,
            "num_kv_indices": num_pages,
        },
        inputs={},
        uuid="wd",
    )
    trace_set = TraceSet(
        root=tmp_path,
        definitions={def_name_decode: def_decode},
        solutions={def_name_decode: [sol_decode]},
        traces={
            def_name_decode: [
                Trace(
                    definition=def_name_decode,
                    workload=wl_dec,
                    solution=sol_decode.name,
                    evaluation=Evaluation(
                        status=EvaluationStatus.PASSED,
                        log="/dev/null",
                        environment=Environment(hardware="gpu", libs={}),
                        timestamp="now",
                        correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
                        performance=Performance(
                            latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0
                        ),
                    ),
                )
            ]
        },
    )

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(trace_set, ApplyConfig())

    with runtime:
        # Decode through adapter
        mla_d = flashinfer.mla.BatchMLAPagedAttentionWrapper(torch.zeros_like(ws))
        mla_d.plan(
            qo_indptr_decode,
            kv_indptr,
            kv_indices,
            kv_len_arr,
            H,
            D_ckv,
            D_kpe,
            PS,
            causal=True,
            sm_scale=sm_scale,
            q_data_type=q_nope_decode.dtype,
            kv_data_type=ckv.dtype,
        )
        out_decode_apply = mla_d.run(q_nope_decode, q_pe_decode, ckv, kpe)
        assert out_decode_apply == "__SUB__mla_decode__"


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="CUDA devices not available")
def test_mla_paged_prefill_apply_substitution_ps64(tmp_path, monkeypatch):
    import flashinfer  # type: ignore

    device = torch.device("cuda")
    dtype = torch.bfloat16

    H, D_ckv, D_kpe, PS = 16, 512, 64, 64
    B = 2
    # Seq0: 128 kv tokens (2 pages), Seq1: 192 kv tokens (3 pages) => total 5 pages
    num_pages = 5
    kv_len_arr = torch.tensor([128, 192], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    kv_indices = torch.arange(num_pages, dtype=torch.int32, device=device)
    # Prefill: multiple query tokens per sequence
    qo_indptr_prefill = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    q_nope_prefill = torch.randn(qo_indptr_prefill[-1], H, D_ckv, dtype=dtype, device=device)
    q_pe_prefill = torch.zeros(qo_indptr_prefill[-1], H, D_kpe, dtype=dtype, device=device)
    ckv = torch.randn(num_pages, PS, D_ckv, dtype=dtype, device=device)
    kpe = torch.zeros(num_pages, PS, D_kpe, dtype=dtype, device=device)
    sm_scale = 1.0 / math.sqrt(float(D_ckv + D_kpe))

    ws = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    mla_p = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws)
    mla_p.plan(
        qo_indptr_prefill,
        kv_indptr,
        kv_indices,
        kv_len_arr,
        H,
        D_ckv,
        D_kpe,
        PS,
        causal=True,
        sm_scale=sm_scale,
        q_data_type=q_nope_prefill.dtype,
        kv_data_type=ckv.dtype,
    )

    def_name_prefill = "mla_paged_prefill_causal_h16_ckv512_kpe64_ps64"
    def_prefill = Definition(
        name=def_name_prefill,
        op_type="mla",
        axes={
            "num_qo_heads": AxisConst(value=H),
            "head_dim_ckv": AxisConst(value=D_ckv),
            "head_dim_kpe": AxisConst(value=D_kpe),
            "page_size": AxisConst(value=PS),
            "len_indptr": AxisVar(),
            "total_q": AxisVar(),
            "num_kv_indices": AxisVar(),
            "num_pages": AxisVar(),
        },
        inputs={
            "q_nope": TensorSpec(
                shape=["total_q", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            ),
            "q_pe": TensorSpec(shape=["total_q", "num_qo_heads", "head_dim_kpe"], dtype="bfloat16"),
            "ckv_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_ckv"], dtype="bfloat16"
            ),
            "kpe_cache": TensorSpec(
                shape=["num_pages", "page_size", "head_dim_kpe"], dtype="bfloat16"
            ),
            "qo_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(
                shape=["total_q", "num_qo_heads", "head_dim_ckv"], dtype="bfloat16"
            )
        },
        reference=(
            "def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):\n    return q_nope\n"
        ),
    )
    sol_prefill = Solution(
        name=f"{def_name_prefill}__python_direct_call",
        definition=def_name_prefill,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["gpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[
            SourceFile(
                path="main.py",
                content=(
                    "import torch\n"
                    "import flashinfer\n"
                    "def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):\n"
                    "    return '__SUB__mla_prefill__'\n"
                ),
            )
        ],
        description="Tests",
    )

    wl_pre = Workload(
        axes={
            "len_indptr": B + 1,
            "total_q": int(qo_indptr_prefill[-1].item()),
            "num_kv_indices": num_pages,
            "num_pages": num_pages,
        },
        inputs={},
        uuid="wp",
    )
    trace_set = TraceSet(
        root=tmp_path,
        definitions={def_name_prefill: def_prefill},
        solutions={def_name_prefill: [sol_prefill]},
        traces={
            def_name_prefill: [
                Trace(
                    definition=def_name_prefill,
                    workload=wl_pre,
                    solution=sol_prefill.name,
                    evaluation=Evaluation(
                        status=EvaluationStatus.PASSED,
                        log="/dev/null",
                        environment=Environment(hardware="gpu", libs={}),
                        timestamp="now",
                        correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
                        performance=Performance(
                            latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0
                        ),
                    ),
                )
            ]
        },
    )

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(trace_set, ApplyConfig())

    with runtime:
        out_prefill_apply = mla_p.run(q_nope_prefill, q_pe_prefill, ckv, kpe)
        assert out_prefill_apply == "__SUB__mla_prefill__"


if __name__ == "__main__":
    pytest.main(sys.argv)


class _FakeMLAWrapper:
    def __init__(self):
        self.run_calls = []
        self.sentinel = torch.empty(0)

    def plan(
        self,
        qo_indptr=None,
        kv_indptr=None,
        kv_indices=None,
        kv_len_arr=None,
        num_heads=None,
        head_dim_ckv=None,
        head_dim_kpe=None,
        page_size=None,
        causal=None,
        sm_scale=None,
        q_data_type=None,
        kv_data_type=None,
    ):
        return None

    def run(
        self,
        q_nope=None,
        q_pe=None,
        ckv_cache=None,
        kpe_cache=None,
        out=None,
        lse=None,
        return_lse=False,
    ):
        self.run_calls.append((q_nope, q_pe, ckv_cache, kpe_cache))
        return self.sentinel


@pytest.mark.parametrize("is_decode", [True, False])
def test_mla_paged_fallback_forwards_original_call_args(is_decode):
    from flashinfer_bench.integration.flashinfer.adapters.mla_paged import MLAPagedAdapter

    adapter = MLAPagedAdapter()
    plan_spec, run_spec = adapter.targets()
    plan = adapter.make_wrapper(plan_spec, _FakeMLAWrapper.plan)
    run = adapter.make_wrapper(run_spec, _FakeMLAWrapper.run)

    H, D_ckv, D_kpe = 16, 512, 64
    batch = 2
    num_q = batch if is_decode else 5
    qo_indptr = torch.tensor([0, 1, 2] if is_decode else [0, 3, 5], dtype=torch.int32)
    kv_indptr = torch.tensor([0, 3, 5], dtype=torch.int32)
    kv_indices = torch.arange(5, dtype=torch.int32)
    kv_len_arr = torch.tensor([3, 2], dtype=torch.int32)

    q_nope = torch.zeros(num_q, H, D_ckv, dtype=torch.bfloat16)
    q_pe = torch.zeros(num_q, H, D_kpe, dtype=torch.bfloat16)
    ckv = torch.zeros(5, 1, D_ckv, dtype=torch.bfloat16)
    kpe = torch.zeros(5, 1, D_kpe, dtype=torch.bfloat16)

    inst = _FakeMLAWrapper()
    plan(inst, qo_indptr, kv_indptr, kv_indices, kv_len_arr, H, D_ckv, D_kpe, 1, causal=True)

    # No apply/tracing runtime is active, so apply() goes straight to the fallback,
    # which must replay the caller's original positional and keyword arguments.
    ret = run(inst, q_nope, q_pe, ckv_cache=ckv, kpe_cache=kpe)

    assert ret is inst.sentinel
    assert len(inst.run_calls) == 1
    called_q_nope, called_q_pe, called_ckv, called_kpe = inst.run_calls[0]
    assert called_q_nope is q_nope
    assert called_q_pe is q_pe
    assert called_ckv is ckv
    assert called_kpe is kpe
