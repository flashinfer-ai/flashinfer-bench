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


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="CUDA devices not available")
def test_gqa_paged_decode_adapter_substitution_ps1(tmp_path, monkeypatch):
    import flashinfer  # type: ignore

    device = torch.device("cuda")

    # Shapes following canonical definition constants (GQA decode h32 kv4 d128 ps1)
    B = 2
    H_q = 32
    H_kv = 4
    D = 128
    PS = 1
    dtype = torch.bfloat16

    # Page table for page_size=1
    # 0..2..5 => total pages = 5
    indptr = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    indices = torch.arange(indptr[-1].item(), dtype=torch.int32, device=device)
    last_page_len = torch.ones(B, dtype=torch.int32, device=device)

    q = torch.randn(B, H_q, D, dtype=dtype, device=device)
    k_cache = torch.randn(indptr[-1], PS, H_kv, D, dtype=dtype, device=device)
    v_cache = torch.randn(indptr[-1], PS, H_kv, D, dtype=dtype, device=device)

    # Minimal Definition matching canonical JSON
    def_name = "gqa_paged_decode_h32_kv4_d128_ps1"
    definition = Definition(
        name=def_name,
        op_type="gqa",
        axes={
            "batch_size": AxisVar(),
            "num_qo_heads": AxisConst(value=H_q),
            "num_kv_heads": AxisConst(value=H_kv),
            "head_dim": AxisConst(value=D),
            "num_pages": AxisVar(),
            "page_size": AxisConst(value=PS),
            "len_indptr": AxisVar(),
            "num_kv_indices": AxisVar(),
        },
        inputs={
            "q": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype="bfloat16"),
            "k_cache": TensorSpec(
                shape=["num_pages", "page_size", "num_kv_heads", "head_dim"], dtype="bfloat16"
            ),
            "v_cache": TensorSpec(
                shape=["num_pages", "page_size", "num_kv_heads", "head_dim"], dtype="bfloat16"
            ),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype="bfloat16")
        },
        reference=(
            "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n    return q\n"
        ),
    )

    sol_src = SourceFile(
        path="main.py",
        content=(
            "import torch\n"
            "import flashinfer\n"
            "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n"
            "    return '__SUB__gqa_decode__'\n"
        ),
    )

    solution = Solution(
        name=f"{def_name}__python_direct_call",
        definition=def_name,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["gpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[sol_src],
        description="Tests",
    )

    # A single successful trace to select this solution
    workload = Workload(
        axes={
            "batch_size": B,
            "num_pages": int(indptr[-1].item()),
            "len_indptr": B + 1,
            "num_kv_indices": int(indptr[-1].item()),
        },
        inputs={"q": RandomInput(), "k_cache": RandomInput(), "v_cache": RandomInput()},
        uuid="w0",
    )
    trace = Trace(
        definition=def_name,
        workload=workload,
        solution=solution.name,
        evaluation=Evaluation(
            status=EvaluationStatus.PASSED,
            log="/dev/null",
            environment=Environment(hardware="gpu", libs={}),
            timestamp="now",
            correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
            performance=Performance(latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0),
        ),
    )

    trace_set = TraceSet(
        root=tmp_path,
        definitions={def_name: definition},
        solutions={def_name: [solution]},
        traces={def_name: [trace]},
    )

    # Enable apply with our in-memory trace_set
    workspace_buffer = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(trace_set, ApplyConfig())

    with runtime:
        # New wrapper instance to exercise the patched adapter path
        wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            torch.zeros_like(workspace_buffer), kv_layout="NHD"
        )
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            H_q,
            H_kv,
            D,
            PS,
            pos_encoding_mode="NONE",
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        out_apply = wrapper.run(q, (k_cache, v_cache))
        assert out_apply == "__SUB__gqa_decode__"


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="CUDA devices not available")
def test_gqa_paged_decode_adapter_substitution_ps64(tmp_path, monkeypatch):
    import flashinfer  # type: ignore

    device = torch.device("cuda")

    # Shapes following canonical definition constants (GQA decode h32 kv4 d128 ps64)
    B = 2
    H_q = 32
    H_kv = 4
    D = 128
    PS = 64
    dtype = torch.bfloat16

    # Page table for page_size=64
    # Sequence lengths: seq0=64 (1 page), seq1=128 (2 pages) => total pages = 3
    num_pages = 3
    indptr = torch.tensor([0, 1, 3], dtype=torch.int32, device=device)
    indices = torch.arange(num_pages, dtype=torch.int32, device=device)
    last_page_len = torch.tensor([64, 64], dtype=torch.int32, device=device)

    q = torch.randn(B, H_q, D, dtype=dtype, device=device)
    k_cache = torch.randn(num_pages, PS, H_kv, D, dtype=dtype, device=device)
    v_cache = torch.randn(num_pages, PS, H_kv, D, dtype=dtype, device=device)

    # Minimal Definition matching canonical JSON
    def_name = "gqa_paged_decode_h32_kv4_d128_ps64"
    definition = Definition(
        name=def_name,
        op_type="gqa",
        axes={
            "batch_size": AxisVar(),
            "num_qo_heads": AxisConst(value=H_q),
            "num_kv_heads": AxisConst(value=H_kv),
            "head_dim": AxisConst(value=D),
            "num_pages": AxisVar(),
            "page_size": AxisConst(value=PS),
            "len_indptr": AxisVar(),
            "num_kv_indices": AxisVar(),
        },
        inputs={
            "q": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype="bfloat16"),
            "k_cache": TensorSpec(
                shape=["num_pages", "page_size", "num_kv_heads", "head_dim"], dtype="bfloat16"
            ),
            "v_cache": TensorSpec(
                shape=["num_pages", "page_size", "num_kv_heads", "head_dim"], dtype="bfloat16"
            ),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype="bfloat16")
        },
        reference=(
            "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n    return q\n"
        ),
    )

    sol_src = SourceFile(
        path="main.py",
        content=(
            "import torch\n"
            "import flashinfer\n"
            "def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):\n"
            "    return '__SUB__gqa_decode__'\n"
        ),
    )

    solution = Solution(
        name=f"{def_name}__python_direct_call",
        definition=def_name,
        author="ut",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["gpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[sol_src],
        description="Tests",
    )

    # A single successful trace to select this solution
    workload = Workload(
        axes={
            "batch_size": B,
            "num_pages": num_pages,
            "len_indptr": B + 1,
            "num_kv_indices": num_pages,
        },
        inputs={"q": RandomInput(), "k_cache": RandomInput(), "v_cache": RandomInput()},
        uuid="w0",
    )
    trace = Trace(
        definition=def_name,
        workload=workload,
        solution=solution.name,
        evaluation=Evaluation(
            status=EvaluationStatus.PASSED,
            log="/dev/null",
            environment=Environment(hardware="gpu", libs={}),
            timestamp="now",
            correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
            performance=Performance(latency_ms=1.0, reference_latency_ms=2.0, speedup_factor=2.0),
        ),
    )

    trace_set = TraceSet(
        root=tmp_path,
        definitions={def_name: definition},
        solutions={def_name: [solution]},
        traces={def_name: [trace]},
    )

    # Enable apply with our in-memory trace_set
    workspace_buffer = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(trace_set, ApplyConfig())

    with runtime:
        # New wrapper instance to exercise the patched adapter path
        wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            torch.zeros_like(workspace_buffer), kv_layout="NHD"
        )
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            H_q,
            H_kv,
            D,
            PS,
            pos_encoding_mode="NONE",
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        out_apply = wrapper.run(q, (k_cache, v_cache))
        assert out_apply == "__SUB__gqa_decode__"


class _FakeDecodeWrapper:
    """CPU stand-in with the BatchDecodeWithPagedKVCacheWrapper plan/run signatures."""

    kv_layout = "NHD"

    def __init__(self):
        self.run_calls = 0

    def plan(
        self,
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pos_encoding_mode="NONE",
        sm_scale=None,
        q_data_type=None,
        kv_data_type=None,
    ):
        return None

    def run(self, q, paged_kv_cache, out=None, lse=None, return_lse=False):
        self.run_calls += 1
        return "__ORIG__"


def _ps64_decode_trace_set(tmp_path, H_q, H_kv, D, PS):
    def_name = f"gqa_paged_decode_h{H_q}_kv{H_kv}_d{D}_ps{PS}"
    signature = "q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale"
    # Inputs follow the published page_size=64 definitions, which take kv_last_page_len.
    definition = Definition(
        name=def_name,
        op_type="gqa_paged",
        axes={
            "batch_size": AxisVar(),
            "num_qo_heads": AxisConst(value=H_q),
            "num_kv_heads": AxisConst(value=H_kv),
            "head_dim": AxisConst(value=D),
            "num_pages": AxisVar(),
            "page_size": AxisConst(value=PS),
            "len_indptr": AxisVar(),
            "num_kv_indices": AxisVar(),
        },
        inputs={
            "q": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype="bfloat16"),
            "k_cache": TensorSpec(
                shape=["num_pages", "page_size", "num_kv_heads", "head_dim"], dtype="bfloat16"
            ),
            "v_cache": TensorSpec(
                shape=["num_pages", "page_size", "num_kv_heads", "head_dim"], dtype="bfloat16"
            ),
            "kv_indptr": TensorSpec(shape=["len_indptr"], dtype="int32"),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype="int32"),
            "kv_last_page_len": TensorSpec(shape=["batch_size"], dtype="int32"),
            "sm_scale": TensorSpec(shape=None, dtype="float32"),
        },
        outputs={
            "output": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype="bfloat16")
        },
        reference=f"def run({signature}):\n    return q\n",
    )
    solution = Solution(
        name=f"{def_name}__python_direct_call",
        definition=def_name,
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
                    f"def run({signature}):\n"
                    "    return '__SUB__' + str(kv_last_page_len.tolist())\n"
                ),
            )
        ],
        description="Tests",
    )
    trace = Trace(
        definition=def_name,
        workload=Workload(
            axes={"batch_size": 2, "num_pages": 3, "len_indptr": 3, "num_kv_indices": 3},
            inputs={"q": RandomInput(), "k_cache": RandomInput(), "v_cache": RandomInput()},
            uuid="w0",
        ),
        solution=solution.name,
        evaluation=Evaluation(
            status=EvaluationStatus.PASSED,
            log="/dev/null",
            environment=Environment(hardware="gpu", libs={}),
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


def test_gqa_paged_decode_adapter_passes_kv_last_page_len_ps64(tmp_path, monkeypatch):
    from flashinfer_bench.integration.flashinfer.adapters.gqa_paged_decode import (
        GQAPagedDecodeAdapter,
    )

    B, H_q, H_kv, D, PS = 2, 32, 8, 128, 64
    num_pages = 3
    indptr = torch.tensor([0, 1, 3], dtype=torch.int32)
    indices = torch.arange(num_pages, dtype=torch.int32)
    last_page_len = torch.tensor([17, 40], dtype=torch.int32)
    q = torch.zeros(B, H_q, D, dtype=torch.bfloat16)
    k_cache = torch.zeros(num_pages, PS, H_kv, D, dtype=torch.bfloat16)
    v_cache = torch.zeros(num_pages, PS, H_kv, D, dtype=torch.bfloat16)

    adapter = GQAPagedDecodeAdapter()
    plan_spec, run_spec = adapter.targets()
    plan = adapter.make_wrapper(plan_spec, _FakeDecodeWrapper.plan)
    run = adapter.make_wrapper(run_spec, _FakeDecodeWrapper.run)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))
    runtime = ApplyRuntime(_ps64_decode_trace_set(tmp_path, H_q, H_kv, D, PS), ApplyConfig())

    with runtime:
        inst = _FakeDecodeWrapper()
        plan(inst, indptr, indices, last_page_len, H_q, H_kv, D, PS)
        out = run(inst, q, (k_cache, v_cache))

    assert out == "__SUB__[17, 40]"
    assert inst.run_calls == 0


if __name__ == "__main__":
    pytest.main(sys.argv)
