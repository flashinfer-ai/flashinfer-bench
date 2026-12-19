from __future__ import annotations

import json
import sys

import pytest

from flashinfer_bench.apply import ApplyConfig, ApplyConfigRegistry
from flashinfer_bench.apply.key import ApplyKeyFactory
from flashinfer_bench.apply.table import ApplyTable, _apply_table_dir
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


class FakeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)


def make_minimal_def() -> Definition:
    return Definition(
        name="add",
        op_type="op",
        axes={"M": AxisVar(), "N": AxisConst(value=2)},
        inputs={
            "X": TensorSpec(shape=["M", "N"], dtype="float32"),
            "Y": TensorSpec(shape=["M", "N"], dtype="float32"),
        },
        outputs={"Z": TensorSpec(shape=["M", "N"], dtype="float32")},
        reference="def run(X, Y):\n    return X\n",
    )


def make_python_solution(name: str, body: str = "def run(X, Y):\n    return X\n") -> Solution:
    return Solution(
        name=name,
        definition="add",
        author="tester",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content=body)],
    )


def make_eval(speedup: float) -> Evaluation:
    return Evaluation(
        status=EvaluationStatus.PASSED,
        log="log",
        environment=Environment(hardware="cpu"),
        timestamp="t",
        correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
        performance=Performance(
            latency_ms=1.0 / max(speedup, 1e-6), reference_latency_ms=1.0, speedup_factor=speedup
        ),
    )


def make_traces() -> tuple[Definition, list[Solution], list[Trace]]:
    definition = make_minimal_def()
    solution1 = make_python_solution("add_fast")
    solution2 = make_python_solution("add_slow")

    # Two keys: M=2 best solution1, M=3 best solution2
    workload2 = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w2")
    workload3 = Workload(axes={"M": 3}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w3")

    trace21 = Trace(
        definition="add", workload=workload2, solution="add_fast", evaluation=make_eval(3.0)
    )
    trace22 = Trace(
        definition="add", workload=workload2, solution="add_slow", evaluation=make_eval(1.2)
    )
    trace31 = Trace(
        definition="add", workload=workload3, solution="add_fast", evaluation=make_eval(0.9)
    )
    trace32 = Trace(
        definition="add", workload=workload3, solution="add_slow", evaluation=make_eval(2.5)
    )

    return definition, [solution1, solution2], [trace21, trace22, trace31, trace32]


def test_apply_table_build_and_match(tmp_path, monkeypatch):
    # Route caches (apply table + python builder) to test tmp dir
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))

    definition, solutions, traces = make_traces()
    trace_set = TraceSet(
        root=tmp_path,
        definitions={"add": definition},
        solutions={"add": solutions},
        traces={"add": traces},
    )

    config_registry = ApplyConfigRegistry(default=ApplyConfig(aot_ratio=1.0))
    table = ApplyTable.load_or_build(trace_set, config_registry)

    # Build keys for lookup
    builder = ApplyKeyFactory.specialize(definition)
    key2 = builder.build_from_args((FakeTensor((2, 2)), FakeTensor((2, 2))))
    key3 = builder.build_from_args((FakeTensor((3, 2)), FakeTensor((3, 2))))

    assert table.match_solution("add", key2) == "add_fast"
    assert table.match_solution("add", key3) == "add_slow"

    # Ensure digest is a stable hex string
    assert isinstance(table.digest, str) and len(table.digest) >= 16


def test_apply_table_persistent_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))

    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Create a single-def dataset on disk
    (dataset_dir / "definitions").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "solutions").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "traces").mkdir(parents=True, exist_ok=True)

    definition = Definition(
        name="add",
        op_type="op",
        axes={"M": AxisVar(), "N": AxisConst(value=2)},
        inputs={
            "X": TensorSpec(shape=["M", "N"], dtype="float32"),
            "Y": TensorSpec(shape=["M", "N"], dtype="float32"),
        },
        outputs={"Z": TensorSpec(shape=["M", "N"], dtype="float32")},
        reference="def run(X, Y):\n    return X\n",
    )
    from flashinfer_bench.data import save_json_file, save_jsonl_file

    save_json_file(definition, dataset_dir / "definitions" / "add.json")

    from flashinfer_bench.data import BuildSpec, Solution, SourceFile, SupportedLanguages

    solution_fast = Solution(
        name="add_fast",
        definition="add",
        author="tester",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="def run(X, Y):\n    return 'fast'\n")],
    )
    solution_slow = Solution(
        name="add_slow",
        definition="add",
        author="tester",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="def run(X, Y):\n    return 'slow'\n")],
    )
    save_json_file(solution_fast, dataset_dir / "solutions" / "add_fast.json")
    save_json_file(solution_slow, dataset_dir / "solutions" / "add_slow.json")

    env = Environment(hardware="cpu")

    def make_evaluation(speedup: float) -> Evaluation:
        return Evaluation(
            status=EvaluationStatus.PASSED,
            log="log",
            environment=env,
            timestamp="t",
            correctness=Correctness(max_relative_error=0.0, max_absolute_error=0.0),
            performance=Performance(
                latency_ms=1.0 / max(speedup, 1e-6),
                reference_latency_ms=1.0,
                speedup_factor=speedup,
            ),
        )

    workload2 = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w2")
    workload3 = Workload(axes={"M": 3}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w3")
    traces = [
        Trace(
            definition="add",
            workload=workload2,
            solution="add_fast",
            evaluation=make_evaluation(3.0),
        ),
        Trace(
            definition="add",
            workload=workload2,
            solution="add_slow",
            evaluation=make_evaluation(1.0),
        ),
        Trace(
            definition="add",
            workload=workload3,
            solution="add_fast",
            evaluation=make_evaluation(0.9),
        ),
        Trace(
            definition="add",
            workload=workload3,
            solution="add_slow",
            evaluation=make_evaluation(2.0),
        ),
    ]
    save_jsonl_file(traces, dataset_dir / "traces" / "add.jsonl")

    config_registry = ApplyConfigRegistry(
        default=ApplyConfig(aot_ratio=0.0, on_miss_policy="use_def_best")
    )
    trace_set = TraceSet.from_path(str(dataset_dir))
    table1 = ApplyTable.load_or_build(trace_set, config_registry)

    # Check persisted index file
    apply_dir = _apply_table_dir()
    digest = table1.digest
    index_path = apply_dir / f"{digest}.json"
    assert index_path.exists()

    raw = json.loads(index_path.read_text())
    assert raw.get("digest") == digest
    # Ensure we have mapping for two keys and both solutions appear as winners
    idx = raw.get("index", {}).get("add", {})
    assert isinstance(idx, dict) and len(idx) == 2
    assert set(idx.values()) == {"add_fast", "add_slow"}
    # def_best recorded
    assert raw.get("def_best", {}).get("add") in {"add_fast", "add_slow"}

    # Ensure second call uses persisted file rather than _build
    def fail_build(*args, **kwargs):
        raise AssertionError("_build should not be called on cache hit")

    orig_build = ApplyTable._build
    try:
        ApplyTable._build = fail_build  # type: ignore[assignment]
        table2 = ApplyTable.load_or_build(trace_set, config_registry)
    finally:
        ApplyTable._build = orig_build  # type: ignore[assignment]

    assert table2.digest == table1.digest


def make_multi_def_traces() -> (
    tuple[dict[str, Definition], dict[str, list[Solution]], dict[str, list[Trace]]]
):
    """Create multiple definitions with different solutions and traces."""
    # Definition 1: "add"
    def_add = Definition(
        name="add",
        op_type="op",
        axes={"M": AxisVar(), "N": AxisConst(value=2)},
        inputs={
            "X": TensorSpec(shape=["M", "N"], dtype="float32"),
            "Y": TensorSpec(shape=["M", "N"], dtype="float32"),
        },
        outputs={"Z": TensorSpec(shape=["M", "N"], dtype="float32")},
        reference="def run(X, Y):\n    return X\n",
    )
    sol_add_fast = make_python_solution("add_fast")
    sol_add_slow = Solution(
        name="add_slow",
        definition="add",
        author="tester",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="def run(X, Y):\n    return 'slow'\n")],
    )

    # Definition 2: "mul"
    def_mul = Definition(
        name="mul",
        op_type="op",
        axes={"M": AxisVar(), "N": AxisConst(value=2)},
        inputs={
            "X": TensorSpec(shape=["M", "N"], dtype="float32"),
            "Y": TensorSpec(shape=["M", "N"], dtype="float32"),
        },
        outputs={"Z": TensorSpec(shape=["M", "N"], dtype="float32")},
        reference="def run(X, Y):\n    return X * Y\n",
    )
    sol_mul_v1 = Solution(
        name="mul_v1",
        definition="mul",
        author="tester",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="def run(X, Y):\n    return 'v1'\n")],
    )
    sol_mul_v2 = Solution(
        name="mul_v2",
        definition="mul",
        author="tester",
        spec=BuildSpec(
            language=SupportedLanguages.PYTHON,
            target_hardware=["cpu"],
            entry_point="main.py::run",
            destination_passing_style=False,
        ),
        sources=[SourceFile(path="main.py", content="def run(X, Y):\n    return 'v2'\n")],
    )

    # Traces
    wl_add = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="add_w")
    wl_mul = Workload(axes={"M": 4}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="mul_w")

    traces_add = [
        Trace(definition="add", workload=wl_add, solution="add_fast", evaluation=make_eval(2.0)),
        Trace(definition="add", workload=wl_add, solution="add_slow", evaluation=make_eval(1.0)),
    ]
    traces_mul = [
        Trace(definition="mul", workload=wl_mul, solution="mul_v1", evaluation=make_eval(1.5)),
        Trace(definition="mul", workload=wl_mul, solution="mul_v2", evaluation=make_eval(3.0)),
    ]

    definitions = {"add": def_add, "mul": def_mul}
    solutions = {"add": [sol_add_fast, sol_add_slow], "mul": [sol_mul_v1, sol_mul_v2]}
    traces = {"add": traces_add, "mul": traces_mul}
    return definitions, solutions, traces


def test_per_definition_config_different_tolerances(tmp_path, monkeypatch):
    """Test that different definitions can have different atol/rtol tolerances."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))

    definitions, solutions, traces = make_multi_def_traces()
    trace_set = TraceSet(root=tmp_path, definitions=definitions, solutions=solutions, traces=traces)

    # Set different tolerances for different definitions
    registry = ApplyConfigRegistry(default=ApplyConfig(max_atol=1e-2))
    registry.register("mul", ApplyConfig(max_atol=1e-4, max_rtol=1e-6))

    table = ApplyTable.load_or_build(trace_set, registry)

    # Verify both definitions have correct best solutions
    key_add = ApplyKeyFactory.specialize(definitions["add"]).build_from_args(
        (FakeTensor((2, 2)), FakeTensor((2, 2)))
    )
    key_mul = ApplyKeyFactory.specialize(definitions["mul"]).build_from_args(
        (FakeTensor((4, 2)), FakeTensor((4, 2)))
    )

    assert table.match_solution("add", key_add) == "add_fast"
    assert table.match_solution("mul", key_mul) == "mul_v2"


def test_per_definition_config_changes_digest(tmp_path, monkeypatch):
    """Test that changing per-definition config changes the table digest."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))

    definitions, solutions, traces = make_multi_def_traces()
    trace_set = TraceSet(root=tmp_path, definitions=definitions, solutions=solutions, traces=traces)

    # Build with default config
    registry1 = ApplyConfigRegistry()
    table1 = ApplyTable.load_or_build(trace_set, registry1)

    # Build with per-definition config
    registry2 = ApplyConfigRegistry()
    registry2.register("mul", ApplyConfig(max_atol=1e-5))
    table2 = ApplyTable.load_or_build(trace_set, registry2)

    # Digests should be different
    assert table1.digest != table2.digest


if __name__ == "__main__":
    pytest.main(sys.argv)


def test_apply_table_disjunction_hardware_pin_and_partial_pass(tmp_path, monkeypatch):
    """Issue #433: default ApplyConfig keeps near-zero PASSED traces, pins HW, and rejects partial-pass def_best."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FIB_CACHE_PATH", str(cache_dir))

    definition = make_minimal_def()
    sol_a100_clean = make_python_solution("a100_clean")
    sol_a100_partial = make_python_solution("a100_partial")
    sol_b200 = make_python_solution("b200_only")

    w1 = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w1")
    w2 = Workload(axes={"M": 3}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w2")
    w3 = Workload(axes={"M": 4}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w3")

    def _ev(hw: str, status: EvaluationStatus, abs_err: float, rel_err: float, speedup: float):
        return Evaluation(
            status=status,
            log="log",
            environment=Environment(hardware=hw),
            timestamp="t",
            correctness=(
                Correctness(max_absolute_error=abs_err, max_relative_error=rel_err)
                if status in (EvaluationStatus.PASSED, EvaluationStatus.INCORRECT_NUMERICAL)
                else None
            ),
            performance=(
                Performance(
                    latency_ms=1.0 / speedup, reference_latency_ms=1.0, speedup_factor=speedup
                )
                if status == EvaluationStatus.PASSED
                else None
            ),
        )

    traces = [
        # B200-only winner: faster on every workload, but incompatible with A100
        Trace(
            definition="add",
            workload=w1,
            solution="b200_only",
            evaluation=_ev("NVIDIA B200", EvaluationStatus.PASSED, 1e-4, 1e-6, 10.0),
        ),
        Trace(
            definition="add",
            workload=w2,
            solution="b200_only",
            evaluation=_ev("NVIDIA B200", EvaluationStatus.PASSED, 1e-4, 1e-6, 10.0),
        ),
        # A100 partial-pass solution: wins w1 & w2 (near-zero rel_err=0.2, abs_err=5e-3) but FAILS w3
        Trace(
            definition="add",
            workload=w1,
            solution="a100_partial",
            evaluation=_ev("NVIDIA A100-SXM4-40GB", EvaluationStatus.PASSED, 5e-3, 0.2, 5.0),
        ),
        Trace(
            definition="add",
            workload=w2,
            solution="a100_partial",
            evaluation=_ev("NVIDIA A100-SXM4-40GB", EvaluationStatus.PASSED, 5e-3, 0.2, 5.0),
        ),
        Trace(
            definition="add",
            workload=w3,
            solution="a100_partial",
            evaluation=_ev(
                "NVIDIA A100-SXM4-40GB", EvaluationStatus.INCORRECT_NUMERICAL, 0.0, 0.0, 0.0
            ),
        ),
        # A100 clean solution: passes all 3 workloads (including near-zero attention errors)
        Trace(
            definition="add",
            workload=w1,
            solution="a100_clean",
            evaluation=_ev("NVIDIA A100-SXM4-40GB", EvaluationStatus.PASSED, 5e-3, 0.3, 2.0),
        ),
        Trace(
            definition="add",
            workload=w2,
            solution="a100_clean",
            evaluation=_ev("NVIDIA A100-SXM4-40GB", EvaluationStatus.PASSED, 5e-3, 0.3, 2.0),
        ),
        Trace(
            definition="add",
            workload=w3,
            solution="a100_clean",
            evaluation=_ev("NVIDIA A100-SXM4-40GB", EvaluationStatus.PASSED, 5e-3, 0.3, 2.0),
        ),
    ]

    trace_set = TraceSet(
        root=tmp_path,
        definitions={"add": definition},
        solutions={"add": [sol_a100_clean, sol_a100_partial, sol_b200]},
        traces={"add": traces},
    )

    builder = ApplyKeyFactory.specialize(definition)
    key1 = builder.build_from_args((FakeTensor((2, 2)), FakeTensor((2, 2))))
    key3 = builder.build_from_args((FakeTensor((4, 2)), FakeTensor((4, 2))))

    # Pin to A100: B200 trace is excluded, near-zero A100 traces survive, and def_best excludes a100_partial
    reg_a100 = ApplyConfigRegistry(
        default=ApplyConfig(aot_ratio=0.0, target_hardware="NVIDIA A100-SXM4-40GB")
    )
    table_a100 = ApplyTable.load_or_build(trace_set, reg_a100)
    assert table_a100.match_solution("add", key1) == "a100_partial"
    assert table_a100.match_solution("add", key3) == "a100_clean"
    assert table_a100.def_best["add"] == "a100_clean"

    # Opt-in allow_partial_pass=True promotes a100_partial (2 wins > 1 win)
    reg_partial = ApplyConfigRegistry(
        default=ApplyConfig(
            aot_ratio=0.0, target_hardware="NVIDIA A100-SXM4-40GB", allow_partial_pass=True
        )
    )
    table_partial = ApplyTable.load_or_build(trace_set, reg_partial)
    assert table_partial.def_best["add"] == "a100_partial"
    assert table_partial.digest != table_a100.digest

    # Opt-in allow_cross_hardware=True allows B200 winner and produces a distinct digest
    reg_cross = ApplyConfigRegistry(default=ApplyConfig(aot_ratio=0.0, allow_cross_hardware=True))
    table_cross = ApplyTable.load_or_build(trace_set, reg_cross)
    assert table_cross.match_solution("add", key1) == "b200_only"
    assert table_cross.def_best["add"] == "b200_only"
    assert table_cross.digest != table_a100.digest


def test_apply_table_def_best_selects_clean_solution_when_partial_wins_all_keys(
    tmp_path, tmp_cache_dir
):
    """Clean solution becomes def_best even if a partial-pass winner takes every key."""
    from flashinfer_bench.data import (
        Correctness,
        Environment,
        Evaluation,
        EvaluationStatus,
        Performance,
        RandomInput,
        Trace,
        Workload,
    )

    definition = make_minimal_def()
    sol_clean = make_python_solution("clean_slower")
    sol_partial = make_python_solution("partial_fast")

    w1 = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w1")
    w2 = Workload(axes={"M": 3}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w2")
    w3 = Workload(axes={"M": 4}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w3")

    def _ev(status: EvaluationStatus, abs_err: float, rel_err: float, speedup: float):
        return Evaluation(
            status=status,
            log="log",
            environment=Environment(hardware="NVIDIA A100-SXM4-40GB"),
            timestamp="t",
            correctness=Correctness(max_absolute_error=abs_err, max_relative_error=rel_err),
            performance=(
                Performance(
                    latency_ms=1.0 / speedup, reference_latency_ms=1.0, speedup_factor=speedup
                )
                if status == EvaluationStatus.PASSED
                else None
            ),
        )

    traces = [
        # partial_fast wins every passing key (w1, w2) but fails w3
        Trace(
            definition="add",
            workload=w1,
            solution="partial_fast",
            evaluation=_ev(EvaluationStatus.PASSED, 1e-4, 1e-6, 5.0),
        ),
        Trace(
            definition="add",
            workload=w2,
            solution="partial_fast",
            evaluation=_ev(EvaluationStatus.PASSED, 1e-4, 1e-6, 5.0),
        ),
        Trace(
            definition="add",
            workload=w3,
            solution="partial_fast",
            evaluation=_ev(EvaluationStatus.INCORRECT_NUMERICAL, 1.0, 1.0, 0.0),
        ),
        # clean_slower passes w1 and w2 with lower speedup than partial_fast
        Trace(
            definition="add",
            workload=w1,
            solution="clean_slower",
            evaluation=_ev(EvaluationStatus.PASSED, 1e-4, 1e-6, 2.0),
        ),
        Trace(
            definition="add",
            workload=w2,
            solution="clean_slower",
            evaluation=_ev(EvaluationStatus.PASSED, 1e-4, 1e-6, 2.0),
        ),
    ]

    trace_set = TraceSet(
        root=tmp_path,
        definitions={"add": definition},
        solutions={"add": [sol_clean, sol_partial]},
        traces={"add": traces},
    )

    builder = ApplyKeyFactory.specialize(definition)
    key1 = builder.build_from_args((FakeTensor((2, 2)), FakeTensor((2, 2))))
    key2 = builder.build_from_args((FakeTensor((3, 2)), FakeTensor((3, 2))))

    reg = ApplyConfigRegistry(
        default=ApplyConfig(aot_ratio=0.0, target_hardware="NVIDIA A100-SXM4-40GB")
    )
    table = ApplyTable.load_or_build(trace_set, reg)
    assert table.match_solution("add", key1) == "partial_fast"
    assert table.match_solution("add", key2) == "partial_fast"
    assert table.def_best["add"] == "clean_slower"


def test_apply_table_cpu_only_matches_host_cpu_model_and_portable_cpu(
    tmp_path, tmp_cache_dir, monkeypatch
):
    """On CPU-only hosts, default filter accepts host CPU model and portable 'cpu' traces."""
    import importlib

    table_mod = importlib.import_module("flashinfer_bench.apply.table")
    from flashinfer_bench.data import (
        Correctness,
        Environment,
        Evaluation,
        EvaluationStatus,
        Performance,
        RandomInput,
        Trace,
        Workload,
    )

    host_cpu = "Intel(R) Xeon(R) Gold 5318Y"
    monkeypatch.setattr(table_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(table_mod, "hardware_from_device", lambda dev: host_cpu)

    definition = make_minimal_def()
    sol_host = make_python_solution("sol_host_cpu")
    sol_portable = make_python_solution("sol_portable_cpu")
    sol_b200 = make_python_solution("sol_b200")

    w1 = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w1")
    w2 = Workload(axes={"M": 3}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w2")

    def _ev(hw: str, speedup: float):
        return Evaluation(
            status=EvaluationStatus.PASSED,
            log="log",
            environment=Environment(hardware=hw),
            timestamp="t",
            correctness=Correctness(max_absolute_error=1e-4, max_relative_error=1e-6),
            performance=Performance(
                latency_ms=1.0 / speedup, reference_latency_ms=1.0, speedup_factor=speedup
            ),
        )

    traces = [
        Trace(
            definition="add", workload=w1, solution="sol_host_cpu", evaluation=_ev(host_cpu, 2.0)
        ),
        Trace(
            definition="add", workload=w2, solution="sol_portable_cpu", evaluation=_ev("cpu", 2.0)
        ),
        Trace(
            definition="add", workload=w1, solution="sol_b200", evaluation=_ev("NVIDIA B200", 10.0)
        ),
        Trace(
            definition="add", workload=w2, solution="sol_b200", evaluation=_ev("NVIDIA B200", 10.0)
        ),
    ]

    trace_set = TraceSet(
        root=tmp_path,
        definitions={"add": definition},
        solutions={"add": [sol_host, sol_portable, sol_b200]},
        traces={"add": traces},
    )

    builder = ApplyKeyFactory.specialize(definition)
    key1 = builder.build_from_args((FakeTensor((2, 2)), FakeTensor((2, 2))))
    key2 = builder.build_from_args((FakeTensor((3, 2)), FakeTensor((3, 2))))

    reg = ApplyConfigRegistry(default=ApplyConfig(aot_ratio=0.0))
    table = ApplyTable.load_or_build(trace_set, reg)
    assert table.match_solution("add", key1) == "sol_host_cpu"
    assert table.match_solution("add", key2) == "sol_portable_cpu"
    assert table.def_best["add"] != "sol_b200"


def test_apply_table_matches_published_short_hardware_label(tmp_path, tmp_cache_dir, monkeypatch):
    """Default CUDA hardware pinning accepts published short labels like NVIDIA_H100."""
    import importlib

    table_mod = importlib.import_module("flashinfer_bench.apply.table")
    monkeypatch.setattr(table_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(table_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(table_mod, "hardware_from_device", lambda dev: "NVIDIA H100 80GB HBM3")

    definition = make_minimal_def()
    sol_h100 = make_python_solution("sol_h100")
    sol_b200 = make_python_solution("sol_b200")
    w1 = Workload(axes={"M": 2}, inputs={"X": RandomInput(), "Y": RandomInput()}, uuid="w1")

    def _ev(hw: str, speedup: float) -> Evaluation:
        return Evaluation(
            status=EvaluationStatus.PASSED,
            log="log",
            environment=Environment(hardware=hw),
            timestamp="t",
            correctness=Correctness(max_absolute_error=1e-4, max_relative_error=1e-6),
            performance=Performance(
                latency_ms=1.0 / speedup, reference_latency_ms=1.0, speedup_factor=speedup
            ),
        )

    trace_set = TraceSet(
        root=tmp_path,
        definitions={"add": definition},
        solutions={"add": [sol_h100, sol_b200]},
        traces={
            "add": [
                Trace(
                    definition="add",
                    workload=w1,
                    solution="sol_h100",
                    evaluation=_ev("NVIDIA_H100", 2.0),
                ),
                Trace(
                    definition="add",
                    workload=w1,
                    solution="sol_b200",
                    evaluation=_ev("NVIDIA_B200", 10.0),
                ),
            ]
        },
    )

    builder = ApplyKeyFactory.specialize(definition)
    key1 = builder.build_from_args((FakeTensor((2, 2)), FakeTensor((2, 2))))

    reg = ApplyConfigRegistry(default=ApplyConfig(aot_ratio=0.0))
    table = ApplyTable.load_or_build(trace_set, reg)
    assert table.match_solution("add", key1) == "sol_h100"
    assert table.def_best["add"] == "sol_h100"
