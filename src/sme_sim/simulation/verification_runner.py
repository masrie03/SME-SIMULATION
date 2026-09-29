"""Guarded Phase 4D correctness and performance certification runner."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from typing import Iterable, Sequence

import pandas as pd

from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.benchmark_subsets import build_nested_benchmark_subsets
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import TraceLevel, load_simulation_engine_config
from sme_sim.simulation.engine_runner import _synthetic_smoke_population
from sme_sim.simulation.handoff import load_and_validate_handoff
from sme_sim.simulation.invariant_audit import audit_simulation_result
from sme_sim.simulation.microtrace_verification import approved_microtrace_catalog, certify_microtrace_catalog
from sme_sim.simulation.performance_verification import (
    BenchmarkMeasurement, BenchmarkRequest, BenchmarkStatus, describe_scaling,
    monitor_benchmark_process, summarize_repetitions,
)
from sme_sim.simulation.replay_verification import compare_replays
from sme_sim.simulation.stress_verification import (
    approved_failure_cases, approved_load_cases, certify_approved_mechanisms,
    run_stress_case,
)
from sme_sim.simulation.verification_config import (
    CertificationGate, CertificationStatus, PerformanceStatus,
    Phase4DVerificationConfig, load_phase4d_verification_config,
)


class VerificationCampaignError(RuntimeError):
    pass


@dataclass(frozen=True)
class CertificationGateRecord:
    gate: CertificationGate
    status: str
    detail: str


@dataclass(frozen=True)
class Phase4DCampaignResult:
    gates: tuple[CertificationGateRecord, ...]
    performance_status: PerformanceStatus
    certification_status: CertificationStatus
    measurements: tuple[BenchmarkMeasurement, ...]
    protected_before: tuple[tuple[str, str], ...]
    protected_after: tuple[tuple[str, str], ...]
    limitations: tuple[str, ...]


def decide_certification(
    gates: tuple[CertificationGateRecord, ...],
    performance: PerformanceStatus,
) -> CertificationStatus:
    correctness = {record.gate: record.status for record in gates if record.gate is not CertificationGate.G6_PERFORMANCE_STATUS}
    if any(correctness.get(gate) != "PASS" for gate in tuple(CertificationGate)[:5]):
        return CertificationStatus.FAIL
    if performance is PerformanceStatus.TARGET_MET:
        return CertificationStatus.PASS
    return CertificationStatus.PASS_WITH_PERFORMANCE_LIMITATION


def require_correctness_gates(gates: tuple[CertificationGateRecord, ...]) -> None:
    by_gate = {record.gate: record.status for record in gates}
    if any(by_gate.get(gate) != "PASS" for gate in tuple(CertificationGate)[:5]):
        raise VerificationCampaignError("G1-G5 must all pass before performance benchmarking")


def assess_full_cohort_safety(
    *,
    source_agent_count: int,
    source_median_seconds: float,
    source_peak_working_set_bytes: int,
    config: Phase4DVerificationConfig,
) -> tuple[bool, str]:
    """Project the next cohort conservatively from the largest measured cohort."""
    if source_agent_count <= 0:
        raise VerificationCampaignError("safety projection source agent count must be positive")
    scale = config.full_cohort.agents / source_agent_count
    projected_seconds = source_median_seconds * scale
    projected_working_set = source_peak_working_set_bytes * scale
    safe = (
        projected_seconds <= config.full_cohort.wall_clock_ceiling_seconds
        and projected_working_set <= config.full_cohort.working_set_ceiling_bytes
    )
    diagnostic = (
        f"empirical projection from {source_agent_count} agents to "
        f"{config.full_cohort.agents}: projected wall-clock {projected_seconds:.3f}s "
        f"against 900s ceiling; projected working set {projected_working_set:.0f} bytes "
        f"against {config.full_cohort.working_set_ceiling_bytes} byte ceiling"
    )
    return safe, diagnostic


def verify_protected_inputs(config: Phase4DVerificationConfig, root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, spec in config.protected_inputs.items():
        path = _resolve(root, spec.path)
        if not path.is_file():
            raise VerificationCampaignError(f"protected input missing: {name}")
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != spec.sha256:
            raise VerificationCampaignError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def validate_campaign_outputs(config: Phase4DVerificationConfig, root: Path) -> None:
    protected = tuple(_resolve(root, spec.path).resolve() for spec in config.protected_inputs.values())
    for configured in config.outputs.values():
        output = _resolve(root, configured).resolve()
        for source in protected:
            same = output == source
            if not same and output.exists() and source.exists():
                try: same = os.path.samefile(output, source)
                except OSError: same = False
            if same:
                raise VerificationCampaignError(f"output aliases protected input: {output}")


def run_correctness_campaign(root: Path, config: Phase4DVerificationConfig) -> Phase4DCampaignResult:
    validate_campaign_outputs(config, root)
    before = verify_protected_inputs(config, root)
    micro = certify_microtrace_catalog(approved_microtrace_catalog())
    _write_microtrace(config, root, micro.results)

    engine_config = load_simulation_engine_config(root / "configs/simulation_engine.yaml")
    handoff = load_and_validate_handoff(engine_config, root, "periodic_c7_i30")
    delivery = pd.read_csv(_resolve(root, engine_config.protected_inputs["delivery_reference"].path))
    smoke_handoff, smoke_population = _synthetic_smoke_population(handoff)
    scenario = ScenarioInputs(0.0, smoke_handoff.price_sensitivity,
                              smoke_handoff.delivery_sensitivity, 0.0)
    prepared = prepare_simulation_run(
        config=engine_config, handoff=smoke_handoff, initialization=smoke_population,
        delivery_reference=delivery, scenario=scenario, master_seed=44001,
        emit_final_states=True, trace_level=TraceLevel.FULL,
    )
    first = run_simulation(prepared); second = run_simulation(prepared)
    invariant = audit_simulation_result(
        first,
        initial_agent_ids={state.agent_id for state in prepared.initial_states},
        expected_final_states=True,
    )
    _write_invariants(config, root, invariant.records)
    replay = compare_replays(first, second)
    _write_replay(config, root, replay)

    stress = tuple(run_stress_case(case) for case in (*approved_failure_cases(), *approved_load_cases()))
    _write_stress(config, root, stress)
    mechanisms = certify_approved_mechanisms(
        config_path=root / "configs/simulation_engine.yaml", repository_root=root,
        seeds=config.benchmark.seeds, agent_ids=("phase4d-a", "phase4d-b", "phase4d-c"),
        sequence_count=5,
    )
    after = verify_protected_inputs(config, root)
    gates = (
        CertificationGateRecord(CertificationGate.G1_MANUAL_SEMANTIC_CORRECTNESS,
                                "PASS" if micro.passed else "FAIL", f"{len(micro.results)} microtraces"),
        CertificationGateRecord(CertificationGate.G2_INVARIANTS_RECONCILIATION,
                                "PASS" if invariant.passed else "FAIL", f"{len(invariant.failed_checks)} failures"),
        CertificationGateRecord(CertificationGate.G3_DETERMINISTIC_REPRODUCIBILITY,
                                "PASS" if replay.semantic_equal and all(item.passed for item in stress) else "FAIL",
                                f"digest_equal={replay.semantic_equal}; stress={len(stress)}"),
        CertificationGateRecord(CertificationGate.G4_CROSS_PHASE_PARITY,
                                "PASS" if all(item.passed for item in mechanisms) else "FAIL",
                                f"mechanism_records={len(mechanisms)}"),
        CertificationGateRecord(CertificationGate.G5_INTEGRITY,
                                "PASS" if before == after else "FAIL", "protected hashes before/after"),
    )
    result = Phase4DCampaignResult(
        gates, PerformanceStatus.NOT_MEASURED,
        decide_certification(gates, PerformanceStatus.NOT_MEASURED), (),
        tuple(sorted(before.items())), tuple(sorted(after.items())), (),
    )
    _write_certification(config, root, result)
    require_correctness_gates(gates)
    return result


def run_scaling_campaign(root: Path, config: Phase4DVerificationConfig, maximum_size: int) -> Phase4DCampaignResult:
    prior = _load_certification(config, root)
    gates = tuple(CertificationGateRecord(CertificationGate(item["gate"]), item["status"], item["detail"])
                  for item in prior["gates"] if item["gate"] != CertificationGate.G6_PERFORMANCE_STATUS.value)
    require_correctness_gates(gates)
    before = verify_protected_inputs(config, root)
    frame = pd.read_csv(_resolve(root, config.protected_inputs["initialization"].path))
    requested_sizes = tuple(size for size in config.benchmark.sizes if size <= maximum_size)
    subsets = {item.subset_size: item for item in build_nested_benchmark_subsets(
        frame, requested_sizes, config.benchmark.namespace
    )}
    measurements: list[BenchmarkMeasurement] = []

    def execute(size: int, seed: int, *, evidence: bool, label: str) -> BenchmarkMeasurement:
        request = BenchmarkRequest(
            f"{label}-{size}-{seed}", str(root), "configs/simulation_engine.yaml",
            config.benchmark.namespace, size, subsets[size].ordered_identity_sha256, seed,
            "shifted_c7_m30", config.reference_conditions.delivery_sensitivity_provenance,
        )
        row = _execute_isolated_request(root, config, request)
        if evidence: measurements.append(row)
        return row

    if 256 in subsets:
        execute(256, 44001, evidence=False, label="warmup")
        execute(256, 44001, evidence=True, label="measured")
    for size in (1000, 5000):
        if size in subsets: execute(size, 44001, evidence=True, label="measured")
    primary_rows: list[BenchmarkMeasurement] = []
    if 10000 in subsets:
        execute(10000, 44001, evidence=False, label="warmup")
        for seed in config.benchmark.seeds:
            primary_rows.append(execute(10000, seed, evidence=True, label="measured"))
    if 25000 in subsets:
        safe = True
        if primary_rows and all(row.status is BenchmarkStatus.COMPLETE for row in primary_rows):
            summary = summarize_repetitions(tuple(primary_rows))
            projected_seconds = summary.median_seconds * 2.5
            projected_memory = max(row.peak_working_set_bytes for row in primary_rows) * 2.5
            safe = (projected_seconds < config.full_cohort.wall_clock_ceiling_seconds
                    and projected_memory < config.full_cohort.working_set_ceiling_bytes)
        if safe:
            for seed in config.benchmark.seeds[:config.benchmark.size_25000_repetitions]:
                execute(25000, seed, evidence=True, label="measured")
        else:
            measurements.append(_skipped_measurement(25000, 44001, "projected safety ceiling breach"))

    target_met = False
    if len(primary_rows) == config.benchmark.primary_measured_repetitions and all(
        row.status is BenchmarkStatus.COMPLETE for row in primary_rows
    ):
        summary = summarize_repetitions(tuple(primary_rows))
        target_met = (
            summary.median_seconds < config.performance_target.runtime_seconds
            and max(row.peak_working_set_bytes for row in primary_rows)
            < config.performance_target.peak_working_set_bytes
        )
    performance = PerformanceStatus.TARGET_MET if target_met else PerformanceStatus.TARGET_NOT_MET
    after = verify_protected_inputs(config, root)
    if before != after: raise VerificationCampaignError("protected hashes changed during benchmark campaign")
    _write_performance(config, root, tuple(measurements))
    result = Phase4DCampaignResult(
        gates, performance, decide_certification(gates, performance), tuple(measurements),
        tuple(sorted(before.items())), tuple(sorted(after.items())), (),
    )
    _write_certification(config, root, result)
    return result


def run_full_cohort_campaign(root: Path, config: Phase4DVerificationConfig) -> Phase4DCampaignResult:
    prior = _load_certification(config, root)
    gates = tuple(CertificationGateRecord(CertificationGate(item["gate"]), item["status"], item["detail"])
                  for item in prior["gates"] if item["gate"] != CertificationGate.G6_PERFORMANCE_STATUS.value)
    require_correctness_gates(gates)
    before = verify_protected_inputs(config, root)
    frame = pd.read_csv(_resolve(root, config.protected_inputs["initialization"].path))
    if len(frame) != config.full_cohort.agents:
        raise VerificationCampaignError("full cohort count differs from approved 52,230")
    performance_path = _output(config, root, "performance")
    if not performance_path.is_file():
        raise VerificationCampaignError("scaling evidence is required before full-cohort safety assessment")
    performance_frame = pd.read_csv(performance_path)
    completed = performance_frame.loc[performance_frame["status"] == BenchmarkStatus.COMPLETE.value].copy()
    if completed.empty:
        raise VerificationCampaignError("no completed scaling evidence for full-cohort safety assessment")
    source_agent_count = int(completed["agent_count"].max())
    source = completed.loc[completed["agent_count"] == source_agent_count]
    source_seconds = source["end_to_end_nanoseconds"].astype(float) / 1e9
    safe, safety_diagnostic = assess_full_cohort_safety(
        source_agent_count=source_agent_count,
        source_median_seconds=float(source_seconds.median()),
        source_peak_working_set_bytes=int(source["peak_working_set_bytes"].astype(int).max()),
        config=config,
    )
    if not safe:
        measurement = _skipped_measurement(
            config.full_cohort.agents, config.full_cohort.seed, safety_diagnostic
        )
        atomic_write_dataframe_csv(
            _output(config, root, "full_cohort"),
            pd.DataFrame([_measurement_row(measurement)]),
        )
        after = verify_protected_inputs(config, root)
        if before != after:
            raise VerificationCampaignError("protected hashes changed during full-cohort safety assessment")
        performance = PerformanceStatus.FULL_COHORT_LIMITATION
        result = Phase4DCampaignResult(
            gates, performance, decide_certification(gates, performance), (measurement,),
            tuple(sorted(before.items())), tuple(sorted(after.items())), (safety_diagnostic,),
        )
        _write_certification(config, root, result, preserve_measurements=True)
        return result
    subset = build_nested_benchmark_subsets(
        frame, (config.full_cohort.agents,), config.benchmark.namespace
    )[0]
    request = BenchmarkRequest(
        "full-cohort-52230-44005", str(root), "configs/simulation_engine.yaml",
        config.benchmark.namespace, config.full_cohort.agents,
        subset.ordered_identity_sha256, config.full_cohort.seed,
        config.full_cohort.opportunity_registry_id,
        config.reference_conditions.delivery_sensitivity_provenance,
    )
    measurement = _execute_isolated_request(root, config, request)
    atomic_write_dataframe_csv(_output(config, root, "full_cohort"), pd.DataFrame([_measurement_row(measurement)]))
    after = verify_protected_inputs(config, root)
    if before != after: raise VerificationCampaignError("protected hashes changed during full-cohort run")
    performance = PerformanceStatus(prior["performance_status"])
    limitations = () if measurement.status is BenchmarkStatus.COMPLETE else (measurement.diagnostic,)
    if limitations: performance = PerformanceStatus.FULL_COHORT_LIMITATION
    result = Phase4DCampaignResult(
        gates, performance, decide_certification(gates, performance), (measurement,),
        tuple(sorted(before.items())), tuple(sorted(after.items())), limitations,
    )
    _write_certification(config, root, result, preserve_measurements=True)
    return result


def _execute_isolated_request(root: Path, config: Phase4DVerificationConfig,
                              request: BenchmarkRequest) -> BenchmarkMeasurement:
    output_dir = _output(config, root, "performance").parent
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix="phase4d-child-") as directory:
        request_path = Path(directory) / "request.json"; result_path = Path(directory) / "result.json"
        atomic_write_text(request_path, json.dumps(asdict(request), sort_keys=True) + "\n")
        code = ("from pathlib import Path; from sme_sim.simulation.performance_verification "
                "import run_benchmark_child; import sys; run_benchmark_child(Path(sys.argv[1]), Path(sys.argv[2]))")
        process = subprocess.Popen([sys.executable, "-c", code, str(request_path), str(result_path)],
                                   cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=dict(os.environ))
        monitor = monitor_benchmark_process(
            process, maximum_seconds=config.full_cohort.wall_clock_ceiling_seconds,
            maximum_working_set_bytes=config.full_cohort.working_set_ceiling_bytes,
        )
        stdout, stderr = process.communicate(timeout=10)
        if monitor.status is BenchmarkStatus.SAFETY_ABORT:
            return _aborted_measurement(request, monitor.peak_working_set_bytes, monitor.diagnostic)
        if process.returncode != 0 or not result_path.is_file():
            raise VerificationCampaignError(f"benchmark child failed: {stderr[-2000:]}")
        raw = json.loads(result_path.read_text(encoding="utf-8")); raw["status"] = BenchmarkStatus(raw["status"])
        return BenchmarkMeasurement(**raw)


def _write_microtrace(config, root, results):
    rows=[]
    for item in results:
        rows.append({"case_id":item.case_id,"passed":item.passed,"mismatches":"|".join(item.mismatches),
                     "expected_event_order":json.dumps(item.oracle.expected_event_order),
                     "actual_event_order":json.dumps(item.actual_event_order)})
    atomic_write_dataframe_csv(_output(config,root,"microtrace_results"),pd.DataFrame(rows))


def _write_invariants(config, root, records):
    atomic_write_dataframe_csv(_output(config,root,"invariant_audit"),pd.DataFrame([
        {"name":r.name,"available":r.available,"passed":r.passed,"expected_relation":r.expected_relation,
         "observed":json.dumps(r.observed,default=str,sort_keys=True),"diagnostic":r.diagnostic} for r in records]))


def _write_replay(config, root, replay):
    atomic_write_dataframe_csv(_output(config,root,"replay_audit"),pd.DataFrame([{
        "check":"identical_run_replay","byte_equal":replay.byte_equal,
        "numerical_equal":replay.numerical_equal,"semantic_equal":replay.semantic_equal,
        "left_digest":replay.left_digest,"right_digest":replay.right_digest,
        "mismatches":"|".join(replay.mismatches)}]))


def _write_stress(config, root, results):
    atomic_write_dataframe_csv(_output(config,root,"stress_results"),pd.DataFrame([{
        "case_id":r.case_id,"passed":r.passed,"expected_failure":r.expected_failure,
        "observed_exception_type":r.observed_exception_type,"diagnostic":r.diagnostic,
        "observations":json.dumps(dict(r.observations),default=str,sort_keys=True)} for r in results]))


def _write_performance(config, root, rows):
    frame=pd.DataFrame([_measurement_row(row) for row in rows])
    atomic_write_dataframe_csv(_output(config,root,"performance"),frame)
    memory=frame[["request_id","agent_count","seed","status","peak_working_set_bytes",
                  "peak_working_set_source","tracemalloc_peak_bytes"]].copy()
    atomic_write_dataframe_csv(_output(config,root,"memory"),memory)


def _measurement_row(row: BenchmarkMeasurement) -> dict[str, object]:
    raw=asdict(row); raw["status"]=row.status.value; return raw


def _write_certification(config, root, result, preserve_measurements=False):
    path=_output(config,root,"certification")
    prior={}
    if preserve_measurements and path.is_file(): prior=json.loads(path.read_text(encoding="utf-8"))
    payload={
        "gates":[{"gate":r.gate.value,"status":r.status,"detail":r.detail} for r in result.gates],
        "performance_status":result.performance_status.value,
        "certification_status":result.certification_status.value,
        "protected_before":dict(result.protected_before),"protected_after":dict(result.protected_after),
        "limitations":list(result.limitations),
        "measurement_count":len(result.measurements) if result.measurements else prior.get("measurement_count",0),
    }
    atomic_write_text(path,json.dumps(payload,indent=2,sort_keys=True)+"\n")


def _load_certification(config, root):
    path=_output(config,root,"certification")
    if not path.is_file(): raise VerificationCampaignError("correctness certification evidence is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def _skipped_measurement(size, seed, diagnostic):
    return BenchmarkMeasurement(f"safety-skip-{size}",BenchmarkStatus.SKIPPED_FOR_SAFETY,size,seed,
        "shifted_c7_m30","NONE","aggregate_only",0,0,0,0,0,"not_measured",0,0,0,0,0,0,0,0.0,
        "","","",f"Python {sys.version.split()[0]}",diagnostic)


def _aborted_measurement(request, peak, diagnostic):
    return BenchmarkMeasurement(request.request_id,BenchmarkStatus.SAFETY_ABORT,request.subset_size,request.seed,
        request.opportunity_registry_id,request.trace_mode,request.output_mode,0,0,0,0,peak,
        "windows_peak_working_set",0,0,0,0,0,0,0,0.0,"","",request.subset_sha256,
        f"Python {sys.version.split()[0]}",diagnostic)


def _output(config, root, name): return _resolve(root,config.outputs[name])
def _resolve(root, configured):
    path=Path(configured); return path if path.is_absolute() else root/path


def build_parser():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="command",required=True)
    for name in ("certify","benchmark","full-cohort","report"):
        item=sub.add_parser(name); item.add_argument("--repository-root",type=Path,default=Path.cwd()); item.add_argument("--config",type=Path,required=True)
        if name=="benchmark": item.add_argument("--maximum-size",type=int,default=25000)
    return parser


def main(argv: Sequence[str]|None=None)->int:
    args=build_parser().parse_args(argv); root=args.repository_root.resolve(); config_path=args.config if args.config.is_absolute() else root/args.config
    config=load_phase4d_verification_config(config_path)
    if args.command=="certify": run_correctness_campaign(root,config)
    elif args.command=="benchmark": run_scaling_campaign(root,config,args.maximum_size)
    elif args.command=="full-cohort": run_full_cohort_campaign(root,config)
    elif args.command=="report": raise VerificationCampaignError("report rendering is implemented in Task 12")
    return 0


if __name__=="__main__": raise SystemExit(main())

