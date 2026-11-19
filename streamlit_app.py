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
    comparison_relation_phrase,
    delivery_label,
    format_percentage,
    format_percentage_points,
    format_relative_change,
    format_secondary_metric,
    price_label,
    scenario_outcome_explanation,
    scenario_outcome_headline,
    scenario_title,
    technical_detail_rows,
)


st.set_page_config(
    page_title="SME Microsimulation",
    page_icon="◫",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, pd.DataFrame | dict]:
    """Read validated evidence once; never run the simulator."""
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


def metric_value(row: pd.Series, column: str, *, rate: bool = False) -> str:
    if column not in row or pd.isna(row[column]):
        return "Not available"
    value = float(row[column])
    return format_percentage(value) if rate else format_secondary_metric(value)


def scenario_name(row: pd.Series) -> str:
    return scenario_title(
        float(row["price_change"]),
        float(row["delivery_shift_days"]),
    )


def scenario_options(registry: ScenarioRegistry) -> dict[str, tuple[float, int]]:
    rows = sorted(
        registry,
        key=lambda row: (
            float(row["price_change"]),
            float(row["delivery_shift_days"]),
        ),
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
    view["Customer retention"] = view["mean"] * 100
    view = view.set_index(label_column)[["Customer retention"]]
    st.bar_chart(view, x_label=x_label, y_label="Customer retention (%)")


def render_scenario_explorer(
    artifacts: dict[str, pd.DataFrame | dict],
    registry: ScenarioRegistry,
) -> None:
    st.header("Scenario Explorer")
    st.write(
        "Explore how different price and delivery assumptions behave within "
        "the validated simulation."
    )

    controls, current = st.columns([1.2, 1])
    with controls:
        price = st.selectbox(
            "Price",
            registry.available_price_changes(),
            index=2,
            format_func=price_label,
        )
        delivery_choices = registry.available_delivery_shifts(price)
        delivery = st.selectbox(
            "Delivery",
            delivery_choices,
            index=delivery_choices.index(0),
            format_func=delivery_label,
        )
    with current:
        with st.container(border=True):
            st.markdown("**Current conditions**")
            st.write("No price change")
            st.write("No delivery change")
            st.caption(
                "Available choices are limited to conditions already tested "
                "in the research."
            )

    selected = registry.get(price, delivery)
    comparison = registry.compare_to_baseline(price, delivery)

    st.subheader(scenario_name(selected))
    st.markdown(f"### {scenario_outcome_headline(comparison)}")
    st.write(scenario_outcome_explanation(comparison))

    outcome, change, purchases, conversion = st.columns(4)
    outcome.metric(
        "Estimated customer retention",
        format_percentage(comparison.selected_retention),
    )
    change.metric(
        "Compared with current conditions",
        format_percentage_points(comparison.percentage_point_change),
    )
    purchases.metric(
        "Repeat purchases / customer",
        metric_value(selected, "purchases_per_customer_mean"),
    )
    conversion.metric(
        "Purchase opportunity conversion",
        metric_value(selected, "opportunity_conversion_rate_mean", rate=True),
    )

    with st.expander("View more result details"):
        detail1, detail2, detail3 = st.columns(3)
        detail1.metric(
            "Repeat customers",
            metric_value(selected, "retained_customer_count_mean"),
        )
        detail2.metric(
            "Total repeat purchases",
            metric_value(selected, "total_repeat_purchases_mean"),
        )
        detail3.metric(
            "Purchase opportunities / customer",
            metric_value(selected, "opportunities_per_customer_mean"),
        )
        st.metric(
            "Repeat purchases among repeat customers",
            metric_value(
                selected,
                "mean_repeat_purchases_among_retained_customers_mean",
            ),
        )

    manifest = artifacts["reproducibility_manifest"]
    assert isinstance(manifest, dict)
    price_id = str(selected.get("theta_price_id", "central")).upper()
    price_value = selected.get("theta_price_value", -2.5)
    opportunity = str(
        selected.get("opportunity_regime_id", "shifted_c7_m30")
    )
    rows = technical_detail_rows(
        comparison,
        seed_count=int(manifest["final_seed_count"]),
        price_sensitivity=f"{price_id} (theta = {float(price_value):g})",
        opportunity_regime=opportunity,
    )
    with st.expander("View technical details"):
        show_dataframe(
            pd.DataFrame(rows, columns=["Technical item", "Value"])
        )
        st.caption(
            "CENTRAL is the primary literature-informed price assumption. "
            "It is not known to be the most accurate representation of "
            "Malaysian behaviour."
        )
        st.write(
            "The detailed result is conditional on the implemented model, "
            "population, parameters, and opportunity process. It is not a "
            "causal business effect."
        )


def render_compare(registry: ScenarioRegistry) -> None:
    st.header("Compare Scenarios")
    st.write(
        "Place two tested scenarios side by side. The tool describes which "
        "outcome is higher, lower, or unchanged; it does not recommend a choice."
    )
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
            index=labels.index("Price 10% lower · No delivery change"),
        )

    rows: list[dict[str, object]] = []
    for label in (label_a, label_b):
        price, delivery = options[label]
        row = registry.get(price, delivery)
        comparison = registry.compare_to_baseline(price, delivery)
        rows.append(
            {
                "Scenario": label,
                "Customer retention": comparison.selected_retention,
                "Difference from current conditions (pp)": (
                    comparison.percentage_point_change
                ),
                "Repeat purchases / customer": row.get(
                    "purchases_per_customer_mean"
                ),
                "Purchase opportunity conversion": row.get(
                    "opportunity_conversion_rate_mean"
                ),
            }
        )

    comparison_df = pd.DataFrame(rows)
    st.bar_chart(
        comparison_df.set_index("Scenario")[["Customer retention"]],
        y_label="Customer retention",
    )

    display = comparison_df.copy()
    display["Customer retention"] = display[
        "Customer retention"
    ].map(format_percentage)
    display["Difference from current conditions (pp)"] = display[
        "Difference from current conditions (pp)"
    ].map(format_percentage_points)
    show_dataframe(display)

    delta = float(comparison_df.iloc[1]["Customer retention"]) - float(
        comparison_df.iloc[0]["Customer retention"]
    )
    relation = comparison_relation_phrase(delta)
    st.write(
        f"Customer retention in Scenario B was {relation} Scenario A "
        "within the simulation."
    )
    st.caption(
        "Price and delivery changes can have commercial consequences outside "
        "the scope of this retention model."
    )


def render_results(artifacts: dict[str, pd.DataFrame | dict]) -> None:
    st.header("Results & Trends")
    st.write(
        "See how customer retention changed across the tested price, delivery, "
        "and combined conditions."
    )

    price_axis = artifacts["price_axis"].copy()
    delivery_axis = artifacts["delivery_axis"].copy()
    joint = artifacts["joint_conditions"].copy()
    assert isinstance(price_axis, pd.DataFrame)
    assert isinstance(delivery_axis, pd.DataFrame)
    assert isinstance(joint, pd.DataFrame)

    price_axis["Price"] = price_axis["price_change"].map(price_label)
    delivery_axis["Delivery"] = delivery_axis[
        "delivery_shift_days"
    ].map(delivery_label)
    joint["Tested condition"] = joint.apply(scenario_name, axis=1)

    price_tab, delivery_tab, joint_tab = st.tabs(
        ["Price changes", "Delivery changes", "Combined conditions"]
    )
    with price_tab:
        retention_chart(price_axis, "Price", x_label="Price")
        st.write(
            "Lower-price scenarios produced higher simulated retention; "
            "higher-price scenarios produced lower simulated retention."
        )
        st.caption(
            "The size of this pattern depends on the assumed customer price "
            "sensitivity. It is not a Malaysian price elasticity estimate."
        )
        with st.expander("View price evidence table"):
            show_dataframe(price_axis)
    with delivery_tab:
        retention_chart(delivery_axis, "Delivery", x_label="Delivery")
        st.write(
            "Customer retention stayed unchanged across the tested primary "
            "delivery conditions."
        )
        st.caption(
            "This does not mean delivery is unimportant in real customer "
            "behaviour."
        )
        with st.expander("View delivery evidence table"):
            show_dataframe(delivery_axis)
    with joint_tab:
        retention_chart(
            joint,
            "Tested condition",
            x_label="Selected combined condition",
        )
        st.write(
            "These are four selected combined conditions, not every possible "
            "price and delivery combination."
        )
        with st.expander("View combined-condition evidence table"):
            show_dataframe(joint)

    st.info(
        "Weekly trends are not shown because comparable weekly evidence is "
        "not available for every primary scenario. Missing results are not "
        "filled in or re-simulated."
    )


def render_how_it_works() -> None:
    st.header("How It Works")
    st.write(
        "The tool combines many simulated customer journeys to show overall "
        "repeat-purchase and retention patterns."
    )

    steps = [
        (
            "1 · Customer",
            "An existing customer has a purchase history.",
        ),
        (
            "2 · Ready to buy again",
            "The model determines when another purchase opportunity can occur.",
        ),
        (
            "3 · Purchase opportunity",
            "The customer encounters the current price and carries their "
            "previous delivery experience.",
        ),
        (
            "4 · Purchase decision",
            "The model calculates the chance of another purchase.",
        ),
        (
            "5 · Repeat purchase",
            "The customer may purchase again based on a simulated decision.",
        ),
        (
            "6 · Future experience",
            "Delivery outcomes update the customer for later opportunities.",
        ),
    ]
    for start in range(0, len(steps), 3):
        columns = st.columns(3)
        for column, (title, description) in zip(
            columns,
            steps[start : start + 3],
            strict=True,
        ):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.write(description)

    st.markdown(
        "### Thousands of individual customer decisions are combined to show "
        "overall repeat-purchase and retention patterns."
    )

    with st.expander("Technical model details"):
        st.markdown(
            """
- The engine uses continuous event time and reports outcomes over 52 weeks.
- Eligibility, purchase opportunity, and purchase are separate events.
- The purchase decision is a Bernoulli draw from conditional purchase probability.
- Previous delivery experience can affect only future purchase opportunities.
- Keyed random-number domains support deterministic replay and paired comparisons.
"""
        )


def render_about() -> None:
    st.header("About This Tool")
    sections = [
        (
            "What it does",
            "Helps explore how different price and delivery assumptions may "
            "affect repeat-purchase patterns in the simulation.",
        ),
        (
            "What it does not do",
            "It does not predict exactly what your customers will do, identify "
            "an optimal price or delivery target, or recommend a business strategy.",
        ),
        (
            "Data",
            "The research used Brazilian e-commerce transaction data as proxy "
            "evidence to develop and test the framework.",
        ),
        (
            "Target context",
            "The tool is intended as an exploratory decision-support prototype "
            "for Malaysian e-commerce SMEs. It has not been predictively "
            "validated on Malaysian customers.",
        ),
    ]
    for title, text in sections:
        with st.container(border=True):
            st.subheader(title)
            st.write(text)


def render_robustness(artifacts: dict[str, pd.DataFrame | dict]) -> None:
    price, delivery, opportunity = st.tabs(
        ["Price sensitivity", "Delivery sensitivity", "Opportunity process"]
    )
    with price:
        st.subheader("Price result")
        st.markdown("### Direction stayed consistent under the tested assumptions.")
        st.write(
            "How strongly retention changed depended on the assumed customer "
            "price sensitivity."
        )
        st.caption(
            "LOW, CENTRAL, and HIGH are discrete literature-informed assumptions. "
            "They are not probabilities and are not ranked."
        )
        with st.expander("View coefficient evidence"):
            table = artifacts["price_uncertainty"]
            assert isinstance(table, pd.DataFrame)
            show_dataframe(table)
    with delivery:
        st.subheader("Delivery result")
        st.markdown(
            "### No retention change was detected within the tested delivery conditions."
        )
        st.write(
            "This does not mean delivery is unimportant in real customer behaviour. "
            "Small differences in secondary outcomes remain visible in the evidence."
        )
        with st.expander("View coefficient evidence"):
            table = artifacts["delivery_uncertainty"]
            assert isinstance(table, pd.DataFrame)
            show_dataframe(table)
    with opportunity:
        st.subheader("Opportunity timing result")
        st.markdown(
            "### The direction of the price result remained consistent when "
            "purchase-opportunity timing changed."
        )
        st.write(
            "The size of the simulated differences varied modestly. The four "
            "timing assumptions are not ranked."
        )
        with st.expander("View process evidence"):
            table = artifacts["opportunity_robustness"]
            assert isinstance(table, pd.DataFrame)
            show_dataframe(table)

    with st.expander("View canonical research classifications"):
        table = artifacts["robustness"]
        assert isinstance(table, pd.DataFrame)
        show_dataframe(table)


def render_consistency(artifacts: dict[str, pd.DataFrame | dict]) -> None:
    st.subheader("Result consistency across repeated runs")
    stability = artifacts["monte_carlo"]
    assert isinstance(stability, pd.DataFrame)
    final_decision = int(stability["final_seed_decision"].dropna().iloc[0])

    result, extension = st.columns(2)
    result.metric("Repeated simulation runs used", str(final_decision))
    extension.metric(
        "Additional runs to 40",
        "Not required"
        if not stability["extend_to_40"].astype(bool).any()
        else "Required",
    )
    st.write(
        "Thirty repeated simulation runs were sufficient under the study's "
        "predefined stability checks."
    )
    chart = (
        stability[["quantity", "checkpoint_n", "mcse"]]
        .pivot(index="checkpoint_n", columns="quantity", values="mcse")
        .sort_index()
    )
    st.line_chart(
        chart,
        x_label="Number of repeated runs",
        y_label="Monte Carlo standard error",
    )
    with st.expander("View Monte Carlo checkpoint evidence"):
        show_dataframe(stability)


def render_boundaries(artifacts: dict[str, pd.DataFrame | dict]) -> None:
    st.subheader("Evidence Boundaries")
    st.write(
        "The evidence package separates claims supported within the simulation "
        "from claims the study does not establish."
    )
    claims = artifacts["claim_boundaries"]
    assert isinstance(claims, pd.DataFrame)
    support = claims["evidence_support"].astype(str).str.upper()
    supported = claims[support.eq("SUPPORTED")]
    unsupported = claims[support.eq("UNSUPPORTED")]

    supported_tab, unsupported_tab = st.tabs(
        ["Supported within the study", "Not established"]
    )
    with supported_tab:
        show_dataframe(supported)
    with unsupported_tab:
        show_dataframe(unsupported)
    st.warning(
        "The study does not establish Malaysian prediction, causal effects, "
        "Malaysian price elasticity, an optimal strategy, or a universal claim "
        "that delivery does not matter."
    )


def render_traceability(artifacts: dict[str, pd.DataFrame | dict]) -> None:
    st.subheader("RQ / RO Traceability")
    st.caption(
        "Authoritative research-question wording and evidence mappings from "
        "the Phase 5F evidence package."
    )
    table = artifacts["rq_traceability"]
    assert isinstance(table, pd.DataFrame)
    show_dataframe(table, height=600)


def render_reproducibility(
    artifacts: dict[str, pd.DataFrame | dict],
) -> None:
    st.subheader("Reproducibility")
    manifest = artifacts["reproducibility_manifest"]
    assert isinstance(manifest, dict)
    population = manifest.get("population", {})
    config = manifest.get("phase5_config", {})

    first, second, third = st.columns(3)
    first.metric(
        "Research population",
        str(population.get("population_id", "Phase 5 population")),
    )
    second.metric("Repeated runs", str(manifest["final_seed_count"]))
    third.metric("Evidence reconciliation", str(manifest["reconciliation_status"]))

    details = pd.DataFrame(
        [
            [
                "Population identity hash",
                population.get("population_identity_sha256", "Not recorded"),
            ],
            [
                "Population artifact hash",
                population.get("population_artifact_sha256", "Not recorded"),
            ],
            ["Phase 5 configuration", config.get("sha256", "Not recorded")],
            [
                "Engine configuration hash",
                manifest.get("engine_config_sha256", "Not recorded"),
            ],
            ["Phase 5D manifest", str(manifest.get("phase5d_manifest", ""))],
            ["Phase 5E manifest", str(manifest.get("phase5e_manifest", ""))],
            [
                "Protected hash verification",
                str(manifest.get("protected_hash_verification", "")),
            ],
        ],
        columns=["Item", "Evidence"],
    )
    show_dataframe(details)
    with st.expander("View raw reproducibility manifest"):
        st.json(manifest)


def render_research(
    artifacts: dict[str, pd.DataFrame | dict],
) -> None:
    st.header("Research & Validation")
    st.write(
        "Technical evidence for lecturers, examiners, collaborators, and "
        "readers who want to inspect how the results were checked."
    )
    topic = st.selectbox(
        "Research topic",
        [
            "Robustness",
            "Result Consistency",
            "Evidence Boundaries",
            "RQ / RO Traceability",
            "Reproducibility",
        ],
    )
    st.divider()
    if topic == "Robustness":
        render_robustness(artifacts)
    elif topic == "Result Consistency":
        render_consistency(artifacts)
    elif topic == "Evidence Boundaries":
        render_boundaries(artifacts)
    elif topic == "RQ / RO Traceability":
        render_traceability(artifacts)
    else:
        render_reproducibility(artifacts)


try:
    artifacts = load_artifacts()
    primary_evidence = build_primary_evidence(artifacts)
    registry = ScenarioRegistry.from_primary_evidence(primary_evidence)
except (ArtifactNotFoundError, ArtifactSchemaError, ValueError) as exc:
    st.error("The validated Phase 5 evidence package could not be loaded.")
    st.code(str(exc))
    st.stop()


st.title("SME Microsimulation")
st.caption("Explore tested price and delivery scenarios for repeat customers")

st.sidebar.header("Explore")
page = st.sidebar.radio(
    "View",
    [
        "Scenario Explorer",
        "Compare Scenarios",
        "Results & Trends",
        "How It Works",
        "About This Tool",
        "Research & Validation",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Evidence source: completed Phase 5F research package")
st.sidebar.caption("The interface reads results; it never runs the simulator.")

if page == "Scenario Explorer":
    render_scenario_explorer(artifacts, registry)
elif page == "Compare Scenarios":
    render_compare(registry)
elif page == "Results & Trends":
    render_results(artifacts)
elif page == "How It Works":
    render_how_it_works()
elif page == "About This Tool":
    render_about()
else:
    render_research(artifacts)

st.divider()
st.caption(
    "These results show simulated outcomes under tested assumptions. "
    "They are not predictions or guaranteed business outcomes."
)
