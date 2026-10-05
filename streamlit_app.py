# streamlit_app.py

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Project setup
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from sme_sim.ui_data import (  # noqa: E402
    ArtifactNotFoundError,
    baseline_retention,
    find_column,
    load_phase5_artifacts,
    paired_delta_column,
    retention_column,
    scenario_column,
)


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="SME Behavioural Microsimulation",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_artifacts():
    return load_phase5_artifacts(PROJECT_ROOT)


def percentage(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    return f"{value * 100:.3f}%"


def signed_percentage_points(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    return f"{value * 100:+.3f} pp"


def show_dataframe(
    df: pd.DataFrame,
    *,
    height: int | None = None,
):
    kwargs = {
        "data": df,
        "use_container_width": True,
        "hide_index": True,
    }

    if height is not None:
        kwargs["height"] = height

    st.dataframe(**kwargs)


def render_retention_chart(
    df: pd.DataFrame,
    title: str,
):
    scenario = scenario_column(df)
    retention = retention_column(df)

    if scenario is None or retention is None:
        st.info(
            "This artifact does not expose recognised "
            "scenario/retention columns for charting."
        )
        return

    chart = (
        df[[scenario, retention]]
        .dropna()
        .copy()
        .set_index(scenario)
    )

    st.subheader(title)
    st.bar_chart(chart)


# ---------------------------------------------------------
# Load evidence
# ---------------------------------------------------------

try:
    artifacts = load_artifacts()

except ArtifactNotFoundError as exc:
    st.error(
        "The validated Phase 5 evidence package could not be loaded."
    )
    st.code(str(exc))
    st.stop()


canonical = artifacts["canonical_results"]
robustness = artifacts["robustness"]
claims = artifacts["claim_boundaries"]

baseline = baseline_retention(canonical)


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.title(
    "Lightweight Agent-Based Behavioural Microsimulation"
)

st.caption(
    "Repeat-purchase and retention scenario analysis "
    "for Malaysian e-commerce SME decision support"
)

st.warning(
    "This prototype presents exploratory simulation evidence. "
    "It does not predict Malaysian customer behaviour, establish "
    "causal effects, estimate Malaysian price elasticity, or "
    "recommend an optimal business strategy."
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.header("Evidence Explorer")

page = st.sidebar.radio(
    "View",
    [
        "Overview",
        "Primary Scenarios",
        "Price Robustness",
        "Delivery Robustness",
        "Opportunity Robustness",
        "Monte Carlo Stability",
        "Research Boundaries",
        "RQ / RO Traceability",
        "Reproducibility",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Evidence source: validated Phase 5F synthesis package"
)

st.sidebar.caption(
    "Final Monte Carlo seed count: 30"
)


# ---------------------------------------------------------
# Overview
# ---------------------------------------------------------

if page == "Overview":

    st.header("Research Evidence Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Baseline 52-week retention",
        percentage(baseline),
    )

    col2.metric(
        "Research population",
        "10,000",
    )

    col3.metric(
        "Monte Carlo seeds",
        "30",
    )

    col4.metric(
        "Primary scenarios",
        "13",
    )

    st.divider()

    st.subheader("Canonical Findings")

    show_dataframe(robustness)

    st.info(
        "Price direction was robust within the tested assumptions, "
        "while the magnitude of the price response remained "
        "parameter-sensitive."
    )

    st.info(
        "Delivery shifts produced no change in the primary 52-week "
        "retention outcome across the approved delivery coefficient "
        "set. This is a model-conditional null result, not evidence "
        "that delivery is irrelevant in real e-commerce behaviour."
    )

    st.subheader("Canonical Results")

    show_dataframe(canonical)


# ---------------------------------------------------------
# Primary scenario explorer
# ---------------------------------------------------------

elif page == "Primary Scenarios":

    st.header("Primary Phase 5D Scenarios")

    tab1, tab2, tab3 = st.tabs(
        [
            "Price",
            "Delivery",
            "Selected Joint Conditions",
        ]
    )

    with tab1:
        price = artifacts.get("price_axis")

        if isinstance(price, pd.DataFrame):
            render_retention_chart(
                price,
                "Mean 52-week retention by price scenario",
            )

            show_dataframe(price)

        else:
            st.info("Price-axis artifact is unavailable.")

    with tab2:
        delivery = artifacts.get("delivery_axis")

        if isinstance(delivery, pd.DataFrame):
            render_retention_chart(
                delivery,
                "Mean 52-week retention by delivery scenario",
            )

            show_dataframe(delivery)

            st.caption(
                "The primary delivery-axis scenarios produced "
                "identical mean retention under the central "
                "delivery coefficient."
            )

        else:
            st.info("Delivery-axis artifact is unavailable.")

    with tab3:
        joint = artifacts.get("joint_conditions")

        if isinstance(joint, pd.DataFrame):
            render_retention_chart(
                joint,
                "Selected joint price/delivery conditions",
            )

            show_dataframe(joint)

        else:
            st.info(
                "Selected joint-condition artifact is unavailable."
            )


# ---------------------------------------------------------
# Price uncertainty
# ---------------------------------------------------------

elif page == "Price Robustness":

    st.header("Price-Sensitivity Robustness")

    price_uncertainty = artifacts.get("price_uncertainty")

    if not isinstance(price_uncertainty, pd.DataFrame):
        st.info(
            "Price-uncertainty artifact is unavailable."
        )
        st.stop()

    st.markdown(
        """
The LOW, CENTRAL and HIGH price coefficients are **scenario
assumptions**, not probability-weighted estimates of Malaysian
consumer behaviour.

The purpose of this analysis is to determine whether the qualitative
scenario pattern depends on the assumed price sensitivity.
"""
    )

    theta_col = find_column(
        price_uncertainty,
        [
            "theta_price",
            "theta_price_value",
            "price_sensitivity",
        ],
        required=False,
    )

    scenario = scenario_column(price_uncertainty)
    retention = retention_column(price_uncertainty)

    if theta_col is not None:
        values = list(
            price_uncertainty[theta_col]
            .dropna()
            .unique()
        )

        selected = st.selectbox(
            "Price sensitivity assumption",
            values,
        )

        view = price_uncertainty[
            price_uncertainty[theta_col] == selected
        ]

    else:
        view = price_uncertainty

    if scenario is not None and retention is not None:
        chart = (
            view[[scenario, retention]]
            .dropna()
            .set_index(scenario)
        )

        st.bar_chart(chart)

    show_dataframe(view)

    st.success(
        "Within the tested parameter set, lower-price scenarios "
        "consistently increased simulated retention and higher-price "
        "scenarios consistently decreased it. The magnitude changed "
        "substantially with the assumed coefficient."
    )


# ---------------------------------------------------------
# Delivery uncertainty
# ---------------------------------------------------------

elif page == "Delivery Robustness":

    st.header("Delivery-Sensitivity Robustness")

    delivery_uncertainty = artifacts.get(
        "delivery_uncertainty"
    )

    if not isinstance(delivery_uncertainty, pd.DataFrame):
        st.info(
            "Delivery-uncertainty artifact is unavailable."
        )
        st.stop()

    st.markdown(
        """
Phase 5E evaluated all approved delivery-coefficient assumptions.

The primary 52-week retention outcome remained unchanged for the
tested ±5-day delivery scenarios. Small secondary purchase and
conversion effects may still be present in the evidence table.
"""
    )

    coefficient = find_column(
        delivery_uncertainty,
        [
            "theta_delivery",
            "delivery_coefficient",
            "delivery_sensitivity_value",
            "coefficient_value",
        ],
        required=False,
    )

    if coefficient is not None:
        values = list(
            delivery_uncertainty[coefficient]
            .dropna()
            .unique()
        )

        selected = st.selectbox(
            "Delivery coefficient",
            values,
        )

        view = delivery_uncertainty[
            delivery_uncertainty[coefficient] == selected
        ]

    else:
        view = delivery_uncertainty

    show_dataframe(view)

    st.warning(
        "Interpretation boundary: this result means that the "
        "implemented delivery mechanism did not materially change "
        "52-week retention within the tested parameter/scenario "
        "envelope. It does not establish that delivery performance "
        "does not affect real customers."
    )


# ---------------------------------------------------------
# Opportunity robustness
# ---------------------------------------------------------

elif page == "Opportunity Robustness":

    st.header("Opportunity-Process Robustness")

    opportunity = artifacts.get(
        "opportunity_robustness"
    )

    if not isinstance(opportunity, pd.DataFrame):
        st.info(
            "Opportunity-robustness artifact is unavailable."
        )
        st.stop()

    regime = find_column(
        opportunity,
        [
            "opportunity_regime",
            "opportunity_regime_id",
            "regime",
        ],
        required=False,
    )

    if regime is not None:
        selected = st.selectbox(
            "Opportunity regime",
            list(
                opportunity[regime]
                .dropna()
                .unique()
            ),
        )

        view = opportunity[
            opportunity[regime] == selected
        ]

    else:
        view = opportunity

    show_dataframe(view)

    st.info(
        "The tested opportunity processes changed effect magnitude "
        "modestly but did not reverse the tested price-scenario "
        "direction. The regimes are not ranked."
    )


# ---------------------------------------------------------
# Monte Carlo stability
# ---------------------------------------------------------

elif page == "Monte Carlo Stability":

    st.header("Monte Carlo Stability")

    stability = artifacts.get("monte_carlo")

    if not isinstance(stability, pd.DataFrame):
        st.info(
            "Phase 5C stability artifact is unavailable."
        )
        st.stop()

    show_dataframe(stability)

    checkpoint = find_column(
        stability,
        [
            "checkpoint",
            "seed_count",
            "n",
        ],
        required=False,
    )

    if checkpoint is not None:
        numeric = stability.select_dtypes(
            include="number"
        ).copy()

        if checkpoint in numeric.columns:
            numeric = numeric.set_index(checkpoint)

        if not numeric.empty:
            st.line_chart(numeric)

    st.success(
        "The predeclared Phase 5C precision and drift criteria "
        "were satisfied at 30 seeds, so the extension to 40 seeds "
        "was not executed."
    )


# ---------------------------------------------------------
# Claim boundaries
# ---------------------------------------------------------

elif page == "Research Boundaries":

    st.header("Evidence and Claim Boundaries")

    st.markdown(
        """
The dashboard intentionally separates **what the experiments
demonstrate** from claims that the study does **not** establish.
"""
    )

    show_dataframe(claims)

    st.subheader("Important interpretation limits")

    st.markdown(
        """
- Results are conditional on the implemented simulation structure.
- Olist is Brazilian proxy data, not a Malaysian behavioural sample.
- Price-sensitivity values used in Phase 5 are scenario assumptions,
  not Malaysian elasticity estimates.
- Scenario differences are not causal treatment effects.
- The framework does not identify an optimal business strategy.
- The delivery null should not be generalized to real-world customer
  behaviour outside the tested model envelope.
"""
    )


# ---------------------------------------------------------
# RQ / RO
# ---------------------------------------------------------

elif page == "RQ / RO Traceability":

    st.header("Research Question / Objective Traceability")

    traceability = artifacts.get(
        "rq_traceability"
    )

    if isinstance(traceability, pd.DataFrame):
        show_dataframe(
            traceability,
            height=600,
        )

    else:
        st.info(
            "RQ/RO traceability artifact is unavailable."
        )


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

elif page == "Reproducibility":

    st.header("Reproducibility Evidence")

    manifest = artifacts.get(
        "reproducibility_manifest"
    )

    if isinstance(manifest, dict):

        st.json(manifest)

    else:
        st.info(
            "Reproducibility manifest is unavailable."
        )

    st.subheader("Research implementation status")

    status = pd.DataFrame(
        [
            ["Phase 5C", "Monte Carlo stability", "Complete"],
            ["Phase 5D", "Primary experiments", "Complete"],
            ["Phase 5E", "Robustness / uncertainty", "Complete"],
            ["Phase 5F", "Canonical synthesis", "Complete"],
            [
                "Phase 4D",
                "Performance certification",
                "PASS_WITH_PERFORMANCE_LIMITATION",
            ],
        ],
        columns=[
            "Phase",
            "Purpose",
            "Status",
        ],
    )

    show_dataframe(status)


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "Master in Artificial Intelligence research prototype. "
    "Dashboard values are loaded from the validated Phase 5F "
    "evidence package rather than recomputed interactively."
)
