"""Resumable execution of the frozen Phase 5D 13-scenario primary matrix."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import time
from typing import Mapping

import numpy as np
import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import TraceLevel
from sme_sim.simulation.phase5c_runner import (
    Phase5CConfig, Phase5CExecutionContext, load_phase5c_config,
    prepare_phase5c_execution,
)
from sme_sim.simulation.phase5d_analysis import (
    PRIMARY_SCENARIOS, SEEDS, build_corner_contrast, build_paired_deltas,
    summarize_paired, summarize_scenarios, validate_complete_matrix,
    validate_reuse_row,
)


class IncompletePhase5DArtifact(ValueError):
    """Known pre-schema payload that may be regenerated, never trusted as complete."""


def load_phase5d_config(path: str | Path) -> Mapping[str, object]:
    raw = load_yaml_config(path)
    if raw.get("phase") != "PHASE_5D_PRIMARY_EXPERIMENTS" or raw.get("execution_enabled") is not True:
        raise ValueError("Phase 5D execution is not approved")
    if tuple(raw.get("seeds", ())) != SEEDS or raw.get("trace_level") != "NONE":
        raise ValueError("Phase 5D seeds/trace differ from approval")
    if raw.get("phase_boundaries") != {
        "phase5e_execution": False, "alpha_calibration": False, "behavioural_refit": False,
    }:
        raise ValueError("Phase 5D boundary differs")
    return raw


def _hashes(root: Path, specs: Mapping[str, object]) -> dict[str, str]:
    observed = {}
    for name, value in specs.items():
        path = root / value["path"]
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != value["sha256"]:
            raise ValueError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def _expected_prepared(context: Phase5CExecutionContext, scenario: str, seed: int):
    price, delivery = {name: (p, d) for name, p, d in PRIMARY_SCENARIOS}[scenario]
    return prepare_simulation_run(
        config=context.engine_config, handoff=context.handoff,
        initialization=context.initialization, delivery_reference=context.delivery_reference,
        scenario=ScenarioInputs(price, context.approved_price, context.handoff.delivery_sensitivity, delivery),
        master_seed=seed, emit_final_states=False, trace_level=TraceLevel.NONE,
        approved_price_sensitivity=context.approved_price,
    )


def _reuse_rows(root: Path, config: Mapping[str, object], context: Phase5CExecutionContext):
    rows, manifest, rejected = [], [], []
    source = root / config["reuse"]["source_directory"]
    allowed = tuple(config["reuse"]["allowed_scenarios"])
    for scenario in allowed:
        price, delivery = {name: (p, d) for name, p, d in PRIMARY_SCENARIOS}[scenario]
        for seed in SEEDS:
            path = source / f"{scenario}__{seed}.json"
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                prepared = _expected_prepared(context, scenario, seed)
                expected = {
                    "scenario_id": scenario, "seed": seed,
                    "population_hash": context.validated.provenance.population_hash,
                    "phase5_config_sha256": context.validated.provenance.phase5_config_sha256,
                    "engine_config_sha256": context.validated.provenance.engine_config_sha256,
                    "theta_price_id": "central", "theta_price": -2.5,
                    "price_provenance": "literature_informed_assumption",
                    "delivery_sensitivity_id": "central_refit",
                    "opportunity_registry_id": "shifted_c7_m30",
                    "run_identity": prepared.identities.run_identity,
                    "trajectory_identity": prepared.identities.trajectory_identity,
                    "pairing_identity": prepared.identities.pairing_identity,
                }
                validate_reuse_row(raw, expected)
            except Exception as exc:
                rejected.append({"scenario_id": scenario, "seed": seed, "reason": str(exc)})
                continue
            rows.append(_canonical_row(raw, price, delivery, context, "phase5c_reuse", path))
            manifest.append({
                "source_phase": "5C", "scenario_id": scenario, "seed": seed,
                "source_artifact": str(path.relative_to(root)),
                "source_result_sha256": sha256(path.read_bytes()).hexdigest(),
                "validated_execution_identity": raw["run_identity"], "reuse_decision": "accepted",
            })
    return rows, manifest, rejected


def _canonical_row(raw, price, delivery, context, source, path=None):
    retained = int(raw["retained_customer_count"])
    result = {
        **{key: raw[key] for key in (
            "scenario_id", "seed", "retention_rate_52w", "retained_customer_count",
            "total_repeat_purchases", "purchases_per_customer", "opportunity_conversion_rate",
            "opportunities_per_customer", "runtime_seconds", "run_identity",
            "trajectory_identity", "pairing_identity",
        )},
        "price_change": price, "delivery_shift_days": delivery,
        "theta_price_id": "central", "theta_price_value": -2.5,
        "price_provenance": "literature_informed_assumption",
        "delivery_sensitivity_id": "central_refit",
        "opportunity_regime_id": "shifted_c7_m30",
        "alpha_value": context.handoff.opportunity_regime.alpha,
        "regime_id": context.handoff.opportunity_regime.regime_id,
        "population_id": "phase5_research_population_v1",
        "population_hash": context.validated.provenance.population_hash,
        "engine_config_sha256": context.validated.provenance.engine_config_sha256,
        "execution_source": source, "completion_status": "COMPLETE",
        "mean_repeat_purchases_among_retained_customers": (
            float(raw["total_repeat_purchases"]) / retained if retained else 0.0
        ),
    }
    delivery_fields = (
        "realised_delivery_count", "pending_delivery_count_at_end",
        "delivery_difference_valid_count", "delivery_difference_mean_days",
        "delivery_difference_min_days", "delivery_difference_max_days",
    )
    available = all(field in raw for field in delivery_fields)
    result["delivery_summary_available"] = available
    for field in delivery_fields:
        result[field] = raw.get(field)
    return result


def _execute_one(context, scenario, seed):
    prepared = _expected_prepared(context, scenario, seed)
    started = time.perf_counter(); result = run_simulation(prepared); elapsed = time.perf_counter()-started
    m = result.run_metrics
    raw = {
        "scenario_id": scenario, "seed": seed, "retention_rate_52w": m.retention_rate,
        "retained_customer_count": m.retained_customer_count,
        "total_repeat_purchases": m.repeat_purchase_count,
        "purchases_per_customer": m.purchases_per_customer,
        "opportunity_conversion_rate": m.opportunity_to_purchase_conversion_rate,
        "opportunities_per_customer": m.realised_opportunity_count/m.initial_customer_count,
        "runtime_seconds": elapsed, "run_identity": result.run_identity,
        "trajectory_identity": result.trajectory_identity, "pairing_identity": result.pairing_identity,
        "realised_delivery_count": m.realised_delivery_count,
        "pending_delivery_count_at_end": m.pending_delivery_count_at_end,
        "delivery_difference_valid_count": m.delivery_difference_valid_count,
        "delivery_difference_mean_days": m.delivery_difference_mean_days,
        "delivery_difference_min_days": m.delivery_difference_min_days,
        "delivery_difference_max_days": m.delivery_difference_max_days,
    }
    price, delivery = {name:(p,d) for name,p,d in PRIMARY_SCENARIOS}[scenario]
    row = _canonical_row(raw, price, delivery, context, "phase5d_execution")
    weekly = [asdict(item) for item in result.weekly_metrics]
    return row, weekly


def _validate_completed_payload(payload, scenario: str, seed: int, config_sha256: str) -> None:
    try:
        row = payload["row"]; weekly = payload["weekly"]
        valid = (
            row["scenario_id"] == scenario and row["seed"] == seed
            and row["phase5d_config_sha256"] == config_sha256
            and row["completion_status"] == "COMPLETE"
            and isinstance(weekly, list) and len(weekly) == 52
        )
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise ValueError("completed Phase 5D payload is partial or provenance-mismatched")
    required = {
        "mean_repeat_purchases_among_retained_customers", "delivery_summary_available",
        "realised_delivery_count", "pending_delivery_count_at_end",
        "delivery_difference_valid_count", "delivery_difference_mean_days",
        "delivery_difference_min_days", "delivery_difference_max_days",
    }
    if not required.issubset(row):
        raise IncompletePhase5DArtifact("completed Phase 5D payload lacks delivery summaries")


def run_phase5d(root: Path, config_path: Path) -> dict[str, object]:
    root=root.resolve(); config=load_phase5d_config(config_path); config_digest=sha256(config_path.read_bytes()).hexdigest(); before=_hashes(root, config["protected_inputs"])
    phase5c=load_phase5c_config(root/"configs/phase5c_seed_stability.yaml"); context=prepare_phase5c_execution(root, phase5c)
    output={k:(root/v) for k,v in config["outputs"].items()}; run_dir=output["run_directory"]; run_dir.mkdir(parents=True,exist_ok=True)
    rows,reuse_manifest,rejected=_reuse_rows(root,config,context)
    for row in rows: row["phase5d_config_sha256"] = config_digest
    weekly_rows=[]; new_count=0; failures=[]; campaign_start=time.perf_counter()
    have={(r["scenario_id"],r["seed"]) for r in rows}
    for scenario,_,_ in PRIMARY_SCENARIOS:
        for seed in SEEDS:
            if (scenario,seed) in have: continue
            path=run_dir/f"{scenario}__{seed}.json"
            if path.exists():
                payload=json.loads(path.read_text(encoding="utf-8"))
                try:
                    _validate_completed_payload(payload,scenario,seed,config_digest)
                    row=payload["row"]; weekly=payload["weekly"]
                except IncompletePhase5DArtifact:
                    row,weekly=_execute_one(context,scenario,seed); row["phase5d_config_sha256"] = config_digest
                    atomic_write_text(path,json.dumps({"row":row,"weekly":weekly},sort_keys=True,allow_nan=False,indent=2)+"\n")
                    new_count+=1
            else:
                try: row,weekly=_execute_one(context,scenario,seed)
                except Exception as exc:
                    failure={"scenario_id":scenario,"seed":seed,"error":repr(exc)}; failures.append(failure)
                    atomic_write_text(run_dir/f"{scenario}__{seed}.failure.json",json.dumps(failure,sort_keys=True,indent=2)+"\n"); raise
                row["phase5d_config_sha256"] = config_digest
                atomic_write_text(path,json.dumps({"row":row,"weekly":weekly},sort_keys=True,allow_nan=False,indent=2)+"\n")
                new_count+=1
            rows.append(row)
            weekly_rows.extend({"scenario_id":scenario,"seed":seed,**item} for item in weekly)
    frame=pd.DataFrame(rows); validate_complete_matrix(frame)
    scenario_summary=summarize_scenarios(frame); paired=build_paired_deltas(frame); paired_summary=summarize_paired(paired); corners=build_corner_contrast(frame)
    weekly=pd.DataFrame(weekly_rows)
    weekly_summary=_weekly_summary(weekly)
    atomic_write_dataframe_csv(output["runs"],frame.sort_values(["scenario_id","seed"]))
    atomic_write_dataframe_csv(output["scenario_summary"],scenario_summary); atomic_write_dataframe_csv(output["paired_deltas"],paired)
    atomic_write_dataframe_csv(output["paired_summary"],paired_summary); atomic_write_dataframe_csv(output["weekly_summary"],weekly_summary)
    atomic_write_dataframe_csv(output["joint_contrasts"],corners); atomic_write_dataframe_csv(output["reuse_manifest"],pd.DataFrame(reuse_manifest))
    after=_hashes(root,config["protected_inputs"]); after_context=prepare_phase5c_execution(root,phase5c)
    if before!=after or dict(context.protected_hashes)!=dict(after_context.protected_hashes): raise ValueError("protected hashes changed")
    manifest={"expected_results":390,"valid_results":len(frame),"reused_count":len(reuse_manifest),"new_run_count":new_count,
              "rejected_reuse_count":len(rejected),"rejected_reuse":rejected,"failure_count":len(failures),
              "campaign_wall_clock_seconds":time.perf_counter()-campaign_start,
              "simulator_runtime_seconds":float(frame.loc[frame.execution_source.eq("phase5d_execution"),"runtime_seconds"].sum()),
              "protected_hashes_before":before,"protected_hashes_after":after,"weekly_coverage_scenarios":sorted(weekly.scenario_id.unique())}
    atomic_write_text(output["manifest"],json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    atomic_write_text(output["report"],_report(scenario_summary,paired_summary,manifest))
    return manifest


def _weekly_summary(frame):
    if frame.empty: return frame
    rows=[]
    for (scenario,week),g in frame.groupby(["scenario_id","week_index"],sort=True):
        rows.append({"scenario_id":scenario,"week_index":week,"n_seeds":len(g),
                     "repeat_purchase_count_mean":g.repeat_purchase_count.mean(),
                     "cumulative_retention_rate_mean":g.cumulative_retention_rate.mean()})
    return pd.DataFrame(rows)


def _table(frame):
    cols=list(frame.columns); lines=["| "+" | ".join(cols)+" |","| "+" | ".join("---" for _ in cols)+" |"]
    for row in frame.itertuples(index=False,name=None): lines.append("| "+" | ".join(f"{v:.6f}" if isinstance(v,float) else str(v) for v in row)+" |")
    return "\n".join(lines)


def _report(summary,paired,manifest):
    return f"""# Phase 5D Primary Experiments\n\nOnly the frozen 13 primary scenarios and seeds 51001–51030 were included. Results are scenario-conditioned simulation evidence, not causal effects or Malaysian predictions.\n\n- Valid results: {manifest['valid_results']}\n- Phase 5C reused: {manifest['reused_count']}\n- New simulations: {manifest['new_run_count']}\n- Rejected reuse candidates: {manifest['rejected_reuse_count']}\n\n## Scenario summary\n\n{_table(summary)}\n\n## Paired retention differences versus P0_D0\n\n{_table(paired)}\n\n## Weekly coverage limitation\n\nWeekly series were not retained by Phase 5C. Weekly summaries therefore cover only newly executed scenarios; reused scalar results were not rerun.\n\nNo Phase 5E matrix, alpha calibration, behavioural refit, or parameter change occurred.\n"""


def _main():
    parser=argparse.ArgumentParser(); parser.add_argument("--repository-root",default="."); parser.add_argument("--config",default="configs/phase5d_primary_experiments.yaml"); args=parser.parse_args()
    root=Path(args.repository_root).resolve(); config=Path(args.config); config=config if config.is_absolute() else root/config
    print(json.dumps(run_phase5d(root,config),sort_keys=True)); return 0


if __name__=="__main__": raise SystemExit(_main())
