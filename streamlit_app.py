from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sme_sim.ui_data import (  # noqa: E402
    ArtifactNotFoundError,
    ArtifactSchemaError,
    load_phase5_artifacts,
)
from sme_sim.ui_scenarios import (  # noqa: E402
    ScenarioRegistry,
    build_primary_evidence,
    delivery_label,
    format_percentage,
    format_percentage_points,
    format_relative_change,
    interpret_scenario,
    price_label,
)


st.set_page_config(
    page_title="SME Microsimulation",
    page_icon="◫",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, pd.DataFrame | dict]:
    """Read the validated evidence package once; never run the simulator."""
    return load_phase5_artifacts(PROJECT_ROOT)


def show_dataframe(
    df: pd.DataFrame,
    *,
    height: int | None = None,
) -> None:
    kwargs: dict[str, object] = {
        "data": df,
        "width": "stretch",
        "hide_index": True,
    }
    if height is not None:
        kwargs["height"] = height
    st.dataframe(**kwargs)


def format_count(value: float | int) -> str:
    return f"{float(value):,.1f}"


def metric_value(row: pd.Series, column: str, *, rate: bool = False) -> str:
    if column not in row or pd.isna(row[column]):
        return "Not available"
    value = float(row[column])
    return format_percentage(value) if rate else format_count(value)


def scenario_name(row: pd.Series) -> str:
    return f"{price_label(float(row['price_change']))} · {delivery_label(float(row['delivery_shift_days']))}"


def scenario_options(registry: ScenarioRegistry) -> dict[str, tuple[float, int]]:
    rows = sorted(
        registry,
        key=lambda row: (float(row["price_change"]), float(row["delivery_shift_days"])),
    )
    return {
        scenario_name(row): (
            float(row["price_change"]),
            int(row["delivery_shift_days"]),
        )
        for row in rows
    }


def retention_chart(
    df: pd.DataFrame,
    label_column: str,
    *,
    x_label: str,
) -> None:
    view = df[[label_column, "mean"]].copy()
    view["52-week retention"] = view["mean"] * 100
    view = view.set_index(label_column)[["52-week retention"]]
    st.bar_chart(view, x_label=x_label, y_label="Retention (%)")


try:
    artifacts = load_artifacts()
    primary_evidence = build_primary_evidence(artifacts)
    registry = ScenarioRegistry.from_primary_evidence(primary_evidence)
except (ArtifactNotFoundError, ArtifactSchemaError, ValueError) as exc:
    st.error("The validated Phase 5 evidence package could not be loaded.")
    st.code(str(exc))
    st.stop()


st.title("SME Microsimulation")
st.caption("Exploratory scenario analysis from the validated Phase 5 evidence package")

st.sidebar.header("Explore")
page = st.sidebar.radio(
    "View",
    [
        "Scenario Explorer",
        "Compare Scenarios",
        "Results & Trends",
        "How the Model Works",
        "Robustness Analysis",
        "Monte Carlo Stability",
        "Evidence Boundaries",
        "RQ / RO Traceability",
        "Reproducibility",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Evidence source: completed Phase 5F synthesis")
st.sidebar.caption("The interface reads results; it does not run simulations.")


if page == "Scenario Explorer":
    st.header("Scenario Explorer")
    st.markdown(
        "Explore how different price and delivery assumptions behave within the "
        "validated behavioural microsimulation."
    )

    controls, context = st.columns([1, 1])
    with controls:
        price = st.selectbox(
            "Price assumption",
            registry.available_price_changes(),
            index=2,
            format_func=price_label,
        )
        delivery_choices = registry.available_delivery_shifts(price)
        delivery = st.selectbox(
            "Delivery assumption",
            delivery_choices,
            index=delivery_choices.index(0),
            format_func=delivery_label,
        )
    with context:
        st.markdown("**Reference condition**")
        st.write("No price change · No delivery change")
        st.caption(
            "Only combinations already evaluated in the validated 13-scenario "
            "Phase 5D design are available."
        )

    selected = registry.get(price, delivery)
    comparison = registry.compare_to_baseline(price, delivery)

    st.divider()
    st.subheader("Simulated outcome")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("52-week retention", format_percentage(comparison.selected_retention))
    col2.metric("Reference retention", format_percentage(comparison.baseline_retention))
    col3.metric(
        "Absolute change",
        format_percentage_points(comparison.percentage_point_change),
    )
    col4.metric("Relative change", format_relative_change(comparison.relative_change))

    st.subheader("Secondary outcomes")
    sec1, sec2, sec3 = st.columns(3)
    sec1.metric(
        "Repeat purchases / customer",
        metric_value(selected, "purchases_per_customer_mean"),
    )
    sec2.metric(
        "Opportunity conversion",
        metric_value(selected, "opportunity_conversion_rate_mean", rate=True),
    )
    sec3.metric(
        "Retained customers",
        metric_value(selected, "retained_customer_count_mean"),
    )
    sec4, sec5, sec6 = st.columns(3)
    sec4.metric(
        "Mean repeat purchases",
        metric_value(selected, "total_repeat_purchases_mean"),
    )
    sec5.metric(
        "Opportunities / customer",
        metric_value(selected, "opportunities_per_customer_mean"),
    )
    sec6.metric(
        "Repeat intensity among retained",
        metric_value(
            selected,
            "mean_repeat_purchases_among_retained_customers_mean",
        ),
    )

    st.subheader("What does this scenario show?")
    st.markdown(interpret_scenario(comparison))

    with st.expander("Advanced assumptions"):
        price_uncertainty = artifacts["price_uncertainty"]
        opportunity = artifacts["opportunity_robustness"]
        assert isinstance(price_uncertainty, pd.DataFrame)
        assert isinstance(opportunity, pd.DataFrame)

        st.markdown(
            "**Price sensitivity.** CENTRAL (θ = -2.5) is the primary "
            "literature-informed assumption. It is not known to be the most "
            "accurate representation of Malaysian behaviour."
        )
        assumptions = (
            price_uncertainty[["theta_price_id", "theta_price_value"]]
            .drop_duplicates()
            .sort_values("theta_price_value", ascending=False)
        )
        show_dataframe(assumptions)
        st.markdown(
            "**Opportunity process.** The primary research assumption is "
            "shifted_c7_m30; the remaining tested regimes are robustness "
            "assumptions, not ranked alternatives."
        )
        regimes = sorted(opportunity["opportunity_regime_id"].dropna().unique())
        st.write(", ".join(str(item) for item in regimes))

    with st.expander("Technical details"):
        st.write(f"Scenario ID: {selected['scenario_id']}")
        show_dataframe(pd.DataFrame([selected]))


elif page == "Compare Scenarios":
    st.header("Compare Scenarios")
    st.write("Compare validated conditions without ranking them as better or worse.")
    options = scenario_options(registry)
    labels = list(options)
    left, right = st.columns(2)
    with left:
        label_a = st.selectbox(
            "Scenario A",
            labels,
            index=labels.index("No price change · No delivery change"),
        )
    with right:
        label_b = st.selectbox(
            "Scenario B",
            labels,
            index=labels.index("10% lower · No delivery change"),
        )

    rows: list[dict[str, object]] = []
    for label in (label_a, label_b):
        price, delivery = options[label]
        row = registry.get(price, delivery)
        comparison = registry.compare_to_baseline(price, delivery)
        rows.append(
            {
                "Scenario": label,
                "52-week retention": comparison.selected_retention,
                "Change vs reference (pp)": comparison.percentage_point_change,
                "Purchases / customer": row.get("purchases_per_customer_mean"),
                "Opportunity conversion": row.get("opportunity_conversion_rate_mean"),
                "Scenario ID": row["scenario_id"],
            }
        )
    comparison_df = pd.DataFrame(rows)
    st.bar_chart(
        comparison_df.set_index("Scenario")[["52-week retention"]],
        y_label="Retention proportion",
    )
    display = comparison_df.copy()
    display["52-week retention"] = display["52-week retention"].map(format_percentage)
    display["Change vs reference (pp)"] = display[
        "Change vs reference (pp)"
    ].map(format_percentage_points)
    show_dataframe(display)
    delta = float(comparison_df.iloc[1]["52-week retention"]) - float(
        comparison_df.iloc[0]["52-week retention"]
    )
    relation = "unchanged" if abs(delta) < 1e-15 else ("higher" if delta > 0 else "lower")
    st.caption(
        f"Scenario B retention is {relation} relative to Scenario A. "
        "This is a descriptive, model-conditional comparison."
    )


elif page == "Results & Trends":
    st.header("Results & Trends")
    st.caption("Means across 30 frozen Monte Carlo seeds; no new model runs are performed.")

    price_axis = artifacts["price_axis"].copy()
    delivery_axis = artifacts["delivery_axis"].copy()
    joint = artifacts["joint_conditions"].copy()
    assert isinstance(price_axis, pd.DataFrame)
    assert isinstance(delivery_axis, pd.DataFrame)
    assert isinstance(joint, pd.DataFrame)

    price_axis["Price assumption"] = price_axis["price_change"].map(price_label)
    delivery_axis["Delivery assumption"] = delivery_axis[
        "delivery_shift_days"
    ].map(delivery_label)
    joint["Condition"] = joint.apply(scenario_name, axis=1)

    tab_price, tab_delivery, tab_joint = st.tabs(
        ["Price axis", "Delivery axis", "Selected joint conditions"]
    )
    with tab_price:
        retention_chart(price_axis, "Price assumption", x_label="Price assumption")
        show_dataframe(price_axis)
        st.caption(
            "These outcomes are conditional on θ_price = -2.5, a "
            "literature-informed scenario assumption—not a Malaysian elasticity."
        )
    with tab_delivery:
        retention_chart(
            delivery_axis,
            "Delivery assumption",
            x_label="Delivery assumption",
        )
        show_dataframe(delivery_axis)
        st.caption(
            "The 52-week retention outcome was unchanged across these primary "
            "delivery shifts under the central delivery coefficient."
        )
    with tab_joint:
        retention_chart(joint, "Condition", x_label="Validated joint condition")
        show_dataframe(joint)
        st.caption(
            "These four conditions are selected corners, not a complete "
            "price × delivery response surface."
        )

    st.info(
        "Weekly trajectories are not presented because they are not available "
        "consistently across all validated primary scenario evidence. No missing "
        "trajectory is simulated or fabricated for this interface."
    )


elif page == "How the Model Works":
    st.header("How the Model Works")
    st.write(
        "The engine represents persistent customers and advances them through "
        "continuous event time. Results are then aggregated into 52 weekly "
        "reporting periods."
    )
    st.code(
        """CustomerAgent
    ↓
Eligibility
    ↓
Purchase opportunity
    ↓
Price exposure + lagged delivery state
    ↓
Utility / conditional purchase probability
    ↓
Bernoulli purchase decision
    ↓
If purchased: purchase record + future delivery event
    ↓
Delivery updates lagged customer state
    ↓
Later eligible opportunity"""
    )
    st.markdown(
        """
- Eligibility, opportunity, and purchase are distinct events.
- Lagged delivery experience can affect only later purchase opportunities.
- Missing delivery experience remains distinct from an observed on-time delivery.
- Agents persist over time; there is no customer acquisition in this experiment.
- Aggregate retention emerges from repeated stochastic micro-decisions.
"""
    )
    st.warning(
        "The engine does not model 52 independent weekly purchase decisions. "
        "Weekly periods are reporting bins over continuous-time events."
    )


elif page == "Robustness Analysis":
    st.header("Robustness Analysis")
    tab_price, tab_delivery, tab_opportunity = st.tabs(
        ["Price sensitivity", "Delivery sensitivity", "Opportunity process"]
    )
    with tab_price:
        price_uncertainty = artifacts["price_uncertainty"]
        assert isinstance(price_uncertainty, pd.DataFrame)
        st.markdown(
            "**Finding:** price direction remained stable across LOW, CENTRAL, "
            "and HIGH assumptions, while magnitude changed materially."
        )
        st.caption(
            "LOW/CENTRAL/HIGH are discrete literature-informed assumptions. "
            "They are not probability levels and are not ranked."
        )
        show_dataframe(price_uncertainty)
    with tab_delivery:
        delivery_uncertainty = artifacts["delivery_uncertainty"]
        assert isinstance(delivery_uncertainty, pd.DataFrame)
        st.markdown(
            "**Finding:** The primary 52-week retention outcome remained "
            "unchanged within the tested delivery coefficient/scenario envelope."
        )
        st.caption(
            "Small secondary-outcome differences remain visible below. This "
            "does not mean that delivery does not matter in real customer behaviour."
        )
        show_dataframe(delivery_uncertainty)
    with tab_opportunity:
        opportunity = artifacts["opportunity_robustness"]
        assert isinstance(opportunity, pd.DataFrame)
        st.markdown(
            "**Finding:** tested price-direction contrasts persisted across all "
            "four opportunity regimes, while magnitudes varied modestly."
        )
        st.caption(
            "Each regime has its own calibrated alpha. The regimes are structural "
            "robustness assumptions and are not ranked."
        )
        show_dataframe(opportunity)

    st.divider()
    st.subheader("Canonical finding classifications")
    robustness = artifacts["robustness"]
    assert isinstance(robustness, pd.DataFrame)
    show_dataframe(robustness)


elif page == "Monte Carlo Stability":
    st.header("Monte Carlo Stability")
    stability = artifacts["monte_carlo"]
    assert isinstance(stability, pd.DataFrame)
    final_decision = int(stability["final_seed_decision"].dropna().iloc[0])
    first, second = st.columns(2)
    first.metric("Final seed count", str(final_decision))
    second.metric(
        "Extension to 40",
        "Not required" if not stability["extend_to_40"].astype(bool).any() else "Required",
    )
    st.write(
        "Thirty seeds were selected using the predeclared precision and drift "
        "stopping criteria. The extension to 40 seeds was not required."
    )
    chart = (
        stability[["quantity", "checkpoint_n", "mcse"]]
        .pivot(index="checkpoint_n", columns="quantity", values="mcse")
        .sort_index()
    )
    st.line_chart(chart, x_label="Seed checkpoint", y_label="Monte Carlo standard error")
    show_dataframe(stability)


elif page == "Evidence Boundaries":
    st.header("Evidence Boundaries")
    st.write(
        "The evidence package separates claims supported by the experiments "
        "from claims the study does not establish."
    )
    claims = artifacts["claim_boundaries"]
    assert isinstance(claims, pd.DataFrame)
    support_values = claims["evidence_support"].astype(str).str.upper()
    supported = claims[support_values.str.contains("SUPPORT") & ~support_values.str.contains("NOT")]
    unsupported = claims[~claims.index.isin(supported.index)]
    left, right = st.columns(2)
    with left:
        st.subheader("Supported within the model")
        show_dataframe(supported)
    with right:
        st.subheader("Not established")
        show_dataframe(unsupported)
    st.warning(
        "The results do not predict Malaysian behaviour, establish causal "
        "effects, estimate Malaysian price elasticity, identify an optimal price "
        "or delivery target, or recommend a universal SME strategy."
    )


elif page == "RQ / RO Traceability":
    st.header("RQ / RO Traceability")
    traceability = artifacts["rq_traceability"]
    assert isinstance(traceability, pd.DataFrame)
    st.caption("Authoritative wording and evidence mappings from the Phase 5F package.")
    show_dataframe(traceability, height=600)


elif page == "Reproducibility":
    st.header("Reproducibility")
    manifest = artifacts["reproducibility_manifest"]
    assert isinstance(manifest, dict)

    population = manifest.get("population", {})
    config = manifest.get("phase5_config", {})
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Research population",
        str(population.get("population_id", population.get("id", "Phase 5 population"))),
    )
    col2.metric("Final seed count", str(manifest["final_seed_count"]))
    col3.metric("Reconciliation", str(manifest["reconciliation_status"]))

    details = pd.DataFrame(
        [
            ["Population identity hash", population.get("population_identity_sha256", "Not recorded")],
            ["Population artifact hash", population.get("population_artifact_sha256", "Not recorded")],
            ["Phase 5 config", config.get("sha256", "Not recorded")],
            ["Engine config hash", manifest.get("engine_config_sha256", "Available in manifest")],
            ["Phase 5D manifest", str(manifest.get("phase5d_manifest", ""))],
            ["Phase 5E manifest", str(manifest.get("phase5e_manifest", ""))],
            ["Protected hashes", str(manifest.get("protected_hash_verification", ""))],
        ],
        columns=["Item", "Evidence"],
    )
    show_dataframe(details)
    with st.expander("Raw reproducibility manifest"):
        st.json(manifest)


st.divider()
st.caption(
    "Exploratory research prototype. Olist provides Brazilian proxy evidence; "
    "the interface does not forecast Malaysian customer behaviour or recommend "
    "a business strategy."
)
