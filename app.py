"""
app.py
======

Module 5 - The Streamlit Decision Dashboard
-------------------------------------------

Phase 5 - Part 2

The public face of the whole tool. It stitches the four prior modules into one
interactive web app for a welding / manufacturing engineer:

    physics_engine.py  (Phase 2 / 2.1)  - metallurgical physics + AWS D1.1 gate
    ml_pipeline.py     (Phase 2 / 2.2)  - trained defect-probability model
    optimizer.py       (Phase 3 & 4)    - COQ economics + Pareto front
    robustness.py      (Phase 5 / 1)    - Monte Carlo fragility simulation

Layout
------
    Sidebar : dynamic financial adjusters (the economics engine re-prices live).
    Tab 1   : Pareto Decision Engine   - the speed/cost trade-off curve + picker.
    Tab 2   : Robustness & Risk        - Monte Carlo histogram of the chosen point.
    Tab 3   : Draft WPS & AWS Compliance - formatted procedure sheet + code check.

How to run
----------
    pip install streamlit plotly        # (matplotlib is used automatically if
                                        #  plotly is not installed)
    streamlit run app.py

The trained model artifact ``gmaw_quality_model.joblib`` must exist first; if it
does not, run ``py ml_pipeline.py`` once to train and persist it.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import joblib
import streamlit as st

# --- Prior-phase modules (the app is pure glue over these) --------------------
from physics_engine import (
    CONFIG,
    calculate_heat_input,
    calculate_t85,
    validate_aws_boundaries,
)
from optimizer import (
    ECON,
    EconomicConfig,
    apply_economics,
    evaluate_search_space,
    pareto_mask,
    calculate_expected_coq,
)
from robustness import (
    run_monte_carlo_simulation,
    summarize_monte_carlo,
    predict_defect_probability,
    DEFAULT_SIGMA_V,
    DEFAULT_SIGMA_I,
    DEFAULT_SIGMA_V_SPEED,
)

# --- Plotting backend: prefer interactive Plotly, fall back to Matplotlib -----
# The brief allows "plotly OR matplotlib/seaborn". Plotly gives a nicer hover /
# zoom experience, but is an optional dependency — so we degrade gracefully to
# Matplotlib (which the project already depends on) if it is not installed.
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:  # pragma: no cover - depends on the user's environment
    HAS_PLOTLY = False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "gmaw_quality_model.joblib")


# =============================================================================
# 0. PAGE CONFIG + SMALL FORMATTING HELPERS
# =============================================================================

st.set_page_config(
    page_title="GMAW Robust Weld Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def money(x: float) -> str:
    """Format a number as USD with thousands separators."""
    return f"${x:,.2f}"


# =============================================================================
# 1. CACHED DATA LAYER
# =============================================================================
# The heavy step is scoring the 6,851-point V/I/v grid through the ML model. That
# depends ONLY on the model, not on the financial sliders, so we cache it once.
# The economics (cheap arithmetic) is re-applied whenever the sliders move. This
# separation is what makes the sidebar feel instant.
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_model_bundle(path: str):
    """Load and cache the trained Phase-2 model bundle (a heavy, shared resource).

    ``ml_pipeline`` persists a dict ``{"model", "model_name", "features"}``; older
    or hand-rolled artifacts may be a bare estimator. Both are handled downstream.
    """
    return joblib.load(path)


def _estimator_of(bundle):
    """Return the raw estimator from a bundle dict (or a bare estimator)."""
    return bundle["model"] if isinstance(bundle, dict) else bundle


@st.cache_data(show_spinner="Scoring the AWS process window with the ML model…")
def scored_grid(path: str) -> pd.DataFrame:
    """Score the full V/I/v grid ONCE: attach ``Defect_Probability``.

    Financial-independent, so it is cached for the whole session and never re-run
    when the user drags a cost slider.
    """
    model = _estimator_of(load_model_bundle(path))
    # evaluate_search_space also prices with the DEFAULT econ, but we discard those
    # cost columns and keep only the (financial-independent) probability + inputs.
    priced = evaluate_search_space(model)
    return priced[["Voltage_V", "Current_A", "Travel_Speed_v", "Defect_Probability"]]


@st.cache_data(show_spinner=False)
def price_and_optimise(path: str, op: float, app_: float, if_m: float,
                       if_dt: float, ef: float, cr: float):
    """Re-price the scored grid with the user's financials and extract the front.

    Returns ``(priced_cloud, pareto_front)``. Cheap (vectorised arithmetic +
    an O(n log n) skyline scan), so it re-runs happily on every slider change.
    """
    econ = EconomicConfig(
        OPERATING_COST_PER_HR=op,
        APPRAISAL_COST_PER_HR=app_,
        INTERNAL_FAILURE_COST_PER_M=if_m,
        INTERNAL_FAILURE_DOWNTIME_PER_HR=if_dt,
        EXTERNAL_FAILURE_COST_PER_DEFECT=ef,
        NDT_CATCH_RATE=cr,
    )
    priced = apply_economics(scored_grid(path).copy(), config=econ)
    mask = pareto_mask(priced["Total_Expected_Cost_per_m"], priced["Travel_Speed_v"])
    front = (priced[mask]
             .sort_values(["Total_Expected_Cost_per_m", "Travel_Speed_v"])
             .reset_index(drop=True))
    return priced, front


@st.cache_data(show_spinner=False)
def cached_monte_carlo(path: str, V_opt: float, I_opt: float, v_opt: float,
                       op: float, app_: float, if_m: float, if_dt: float,
                       ef: float, cr: float, seed: int, n: int,
                       s_v: float, s_i: float, s_spd: float) -> pd.DataFrame:
    """Run (and cache) a Monte Carlo fragility simulation for one operating point.

    Keyed on the point, the financials, the noise levels and the seed, so the
    histogram is stable across reruns yet updates the instant any input changes.
    """
    econ = EconomicConfig(
        OPERATING_COST_PER_HR=op, APPRAISAL_COST_PER_HR=app_,
        INTERNAL_FAILURE_COST_PER_M=if_m, INTERNAL_FAILURE_DOWNTIME_PER_HR=if_dt,
        EXTERNAL_FAILURE_COST_PER_DEFECT=ef, NDT_CATCH_RATE=cr,
    )
    model = _estimator_of(load_model_bundle(path))
    return run_monte_carlo_simulation(
        V_opt, I_opt, v_opt, model,
        num_simulations=n, sigma_V=s_v, sigma_I=s_i, sigma_v=s_spd,
        config=econ, random_state=seed,
    )


# =============================================================================
# 2. ANALYTICS HELPERS
# =============================================================================

def knee_index(front: pd.DataFrame) -> int:
    """Index of the Pareto "knee" — the point closest to the ideal (min cost,
    max speed) corner after min-max normalising both objectives.

    This is the classic best-compromise heuristic and makes a sensible default
    selection so the user lands on a balanced setting rather than an extreme.
    """
    c = front["Total_Expected_Cost_per_m"].to_numpy(float)
    s = front["Travel_Speed_v"].to_numpy(float)
    c_rng = np.ptp(c) or 1.0
    s_rng = np.ptp(s) or 1.0
    c_n = (c - c.min()) / c_rng                 # 0 == cheapest
    s_n = (s - s.min()) / s_rng                 # 1 == fastest
    dist = np.sqrt(c_n ** 2 + (1.0 - s_n) ** 2)  # distance to ideal corner
    return int(np.argmin(dist))


# =============================================================================
# 3. CHART RENDERERS  (each self-contained; Plotly if available, else Matplotlib)
# =============================================================================

def render_pareto_chart(front: pd.DataFrame, cloud: pd.DataFrame,
                        sel_idx: int, show_cloud: bool) -> None:
    """Scatter of the Pareto front (X: travel speed, Y: total expected cost)."""
    fx = front["Travel_Speed_v"]
    fy = front["Total_Expected_Cost_per_m"]
    sx = float(front["Travel_Speed_v"].iloc[sel_idx])
    sy = float(front["Total_Expected_Cost_per_m"].iloc[sel_idx])

    # Sub-sample the (large) feasible cloud purely for rendering speed.
    cl = cloud
    if show_cloud and len(cloud) > 2500:
        cl = cloud.sample(2500, random_state=0)

    if HAS_PLOTLY:
        fig = go.Figure()
        if show_cloud:
            fig.add_trace(go.Scattergl(
                x=cl["Travel_Speed_v"], y=cl["Total_Expected_Cost_per_m"],
                mode="markers", name="Feasible settings",
                marker=dict(size=3, color="#d1d5db", opacity=0.35),
                hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=fx, y=fy, mode="lines+markers", name="Pareto front",
            line=dict(color="#1d4ed8", width=2),
            marker=dict(size=7, color=front["Defect_Probability"],
                        colorscale="YlOrRd", cmin=0, cmax=1,
                        colorbar=dict(title="P(defect)"), showscale=True),
            customdata=np.stack([front["Voltage_V"], front["Current_A"],
                                 front["Defect_Probability"]], axis=-1),
            hovertemplate=("v=%{x:.0f} mm/min<br>Cost=$%{y:,.2f}/m<br>"
                           "V=%{customdata[0]:.1f} V, I=%{customdata[1]:.0f} A<br>"
                           "P(defect)=%{customdata[2]:.1%}<extra></extra>"),
        ))
        fig.add_trace(go.Scatter(
            x=[sx], y=[sy], mode="markers", name="Selected",
            marker=dict(size=18, color="#16a34a", symbol="star",
                        line=dict(color="black", width=1)),
        ))
        fig.update_layout(
            xaxis_title="Travel Speed  v  (mm/min)  →  faster / more throughput",
            yaxis_title="Total Expected Cost  ($ / m)  →  cheaper is lower",
            height=520, margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, width="stretch")
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        if show_cloud:
            ax.scatter(cl["Travel_Speed_v"], cl["Total_Expected_Cost_per_m"],
                       s=6, c="#d1d5db", alpha=0.35, label="Feasible settings")
        sc = ax.scatter(fx, fy, c=front["Defect_Probability"], cmap="YlOrRd",
                        vmin=0, vmax=1, s=28, edgecolor="#1d4ed8",
                        zorder=3, label="Pareto front")
        ax.plot(fx, fy, color="#1d4ed8", lw=1.2, zorder=2)
        ax.scatter([sx], [sy], marker="*", s=380, c="#16a34a",
                   edgecolor="black", zorder=4, label="Selected")
        ax.set_xlabel("Travel Speed  v  (mm/min)")
        ax.set_ylabel("Total Expected Cost  ($ / m)")
        fig.colorbar(sc, ax=ax, label="P(defect)")
        ax.legend(loc="upper right")
        fig.tight_layout()
        st.pyplot(fig)


def render_cost_histogram(sim: pd.DataFrame, stats: dict,
                          nominal_cost: float) -> None:
    """Histogram of the Monte Carlo Total Expected Cost with risk reference lines."""
    cost = sim["Total_Expected_Cost_per_m"]

    if HAS_PLOTLY:
        fig = px.histogram(sim, x="Total_Expected_Cost_per_m", nbins=60,
                           opacity=0.8, color_discrete_sequence=["#2563eb"])
        fig.add_vline(x=nominal_cost, line_color="#16a34a", line_dash="dot",
                      annotation_text="Nominal (optimizer)",
                      annotation_position="top left")
        fig.add_vline(x=stats["mean"], line_color="#f59e0b",
                      annotation_text="Mean", annotation_position="top")
        fig.add_vline(x=stats["p95"], line_color="#dc2626",
                      annotation_text="P95 (bad day)",
                      annotation_position="top right")
        fig.update_layout(
            xaxis_title="Total Expected Cost per meter  ($ / m)",
            yaxis_title="Number of simulated welds",
            height=460, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
    else:
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ax.hist(cost, bins=60, color="#2563eb", alpha=0.8)
        ax.axvline(nominal_cost, color="#16a34a", ls=":", lw=2,
                   label="Nominal (optimizer)")
        ax.axvline(stats["mean"], color="#f59e0b", lw=2, label="Mean")
        ax.axvline(stats["p95"], color="#dc2626", lw=2, label="P95 (bad day)")
        ax.set_xlabel("Total Expected Cost per meter  ($ / m)")
        ax.set_ylabel("Number of simulated welds")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)


# =============================================================================
# 4. SIDEBAR — DYNAMIC FINANCIAL ADJUSTERS
# =============================================================================

st.sidebar.title("⚙️ Financial Assumptions")
st.sidebar.caption(
    "Adjust the plant's cost structure. Every tab re-prices **live** — the "
    "Pareto front, the risk profile and the WPS all follow these numbers."
)

op_cost = st.sidebar.slider(
    "Operating cost — robotic cell  ($/hr)",
    min_value=25.0, max_value=300.0, value=float(ECON.OPERATING_COST_PER_HR),
    step=5.0, help="Fully-burdened running rate of the welding cell.")

app_cost = st.sidebar.slider(
    "Appraisal cost — NDT / UT  ($/hr)",
    min_value=25.0, max_value=400.0, value=float(ECON.APPRAISAL_COST_PER_HR),
    step=5.0, help="Phased-array ultrasonic testing rate (100% coverage).")

int_cost = st.sidebar.slider(
    "Internal failure — rework  ($/m)",
    min_value=0.0, max_value=1200.0, value=float(ECON.INTERNAL_FAILURE_COST_PER_M),
    step=10.0, help="Material + labour to cut out and re-weld a caught defect.")

int_down = st.sidebar.slider(
    "Internal failure — downtime  ($/hr)",
    min_value=0.0, max_value=1000.0,
    value=float(ECON.INTERNAL_FAILURE_DOWNTIME_PER_HR),
    step=10.0, help="Lost-opportunity cost while rework is performed.")

ext_cost = st.sidebar.slider(
    "External failure — escaped defect  ($/defect)",
    min_value=0.0, max_value=150000.0,
    value=float(ECON.EXTERNAL_FAILURE_COST_PER_DEFECT),
    step=1000.0, help="OEM line-stop / warranty penalty when a defect reaches "
                      "the customer. This single term usually dominates the risk.")

catch_rate = st.sidebar.slider(
    "NDT catch rate  (fraction)",
    min_value=0.50, max_value=1.00, value=float(ECON.NDT_CATCH_RATE),
    step=0.01, help="Share of defects inspection catches. The remainder escape "
                    "to the customer at the external-failure cost above.")

# Bundle the six financials once — reused as cache keys and to build EconomicConfig.
FIN = (op_cost, app_cost, int_cost, int_down, ext_cost, catch_rate)

st.sidebar.divider()
st.sidebar.caption(
    f"Material of record: **{CONFIG.MATERIAL}**, {CONFIG.PLATE_THICKNESS_MM:.0f} mm "
    f"plate · ER70S-6 wire · arc efficiency η = {CONFIG.ETA:.2f}")


# =============================================================================
# 5. LOAD MODEL + COMPUTE THE PRICED GRID / FRONT (shared by all tabs)
# =============================================================================

st.title("⚡ GMAW Robust Weld-Parameter Optimizer")
st.markdown(
    "Balancing **metallurgical physics**, a **machine-learning** defect model, "
    "and **cost-of-quality economics** to choose a weld setting that is not just "
    "cheap on paper, but *robust* on the shop floor.")

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Trained model not found at `{MODEL_PATH}`.\n\n"
        "Run **`py ml_pipeline.py`** once to train and persist "
        "`gmaw_quality_model.joblib`, then reload this page.")
    st.stop()

try:
    bundle = load_model_bundle(MODEL_PATH)
    model_name = bundle.get("model_name", "model") if isinstance(bundle, dict) else "model"
    priced_cloud, front = price_and_optimise(MODEL_PATH, *FIN)
except Exception as exc:  # pragma: no cover - surfaced to the user, not crashed
    st.exception(exc)
    st.stop()

if front.empty:
    st.warning("The optimizer returned an empty Pareto front — check the financial "
               "inputs.")
    st.stop()

# --- Persist the user's selected Pareto point across reruns (clamped in range) --
# Reset to the Pareto "knee" whenever the stored selection is missing, the wrong
# type (e.g. stale/corrupt widget state left in the browser), or now out of range
# because the front shrank after a financial-slider change. The isinstance guard
# makes the comparison below crash-proof regardless of what is in session_state.
_SEL_KEY = "pareto_point_idx"
_stored_sel = st.session_state.get(_SEL_KEY)
if (not isinstance(_stored_sel, (int, np.integer))
        or isinstance(_stored_sel, bool)
        or not (0 <= int(_stored_sel) < len(front))):
    st.session_state[_SEL_KEY] = knee_index(front)


# =============================================================================
# 6. TABS
# =============================================================================

tab1, tab2, tab3 = st.tabs([
    "📈 Pareto Decision Engine",
    "🎲 Robustness & Risk Profile",
    "📋 Draft WPS & AWS Compliance",
])


# -----------------------------------------------------------------------------
# TAB 1 — THE PARETO DECISION ENGINE
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("The speed ⟷ cost trade-off")
    st.markdown(
        "Each point is an allowable (V, I, v) setting. The **front** (blue) is the "
        "set of non-dominated choices: you cannot get both faster *and* cheaper "
        "than any point on it. Colour encodes the ML defect probability.")

    c_plot, c_pick = st.columns([3, 2], gap="large")

    with c_pick:
        show_cloud = st.checkbox("Show all feasible settings (cloud)", value=True)

        # Selectbox drives the shared selection (key persists across tabs/reruns).
        def _point_label(i: int) -> str:
            r = front.iloc[i]
            return (f"#{i} · v={r.Travel_Speed_v:.0f} mm/min · "
                    f"{money(r.Total_Expected_Cost_per_m)}/m · "
                    f"P(def)={r.Defect_Probability:.0%}")

        selected_idx = st.selectbox(
            "Select an optimal operating point",
            options=list(range(len(front))),
            format_func=_point_label,
            key=_SEL_KEY,
            help="Defaults to the Pareto 'knee' — the best-compromise setting.")

        # Quick jumps to the extremes of the front. These use on_click callbacks
        # (not inline writes) because a widget-keyed session_state value may only
        # be mutated BEFORE the widget is re-instantiated on the next rerun.
        def _select_point(idx: int) -> None:
            st.session_state[_SEL_KEY] = int(idx)

        b1, b2 = st.columns(2)
        b1.button("⬇︎ Cheapest", width="stretch",
                  on_click=_select_point, args=(0,))
        b2.button("⬆︎ Fastest", width="stretch",
                  on_click=_select_point, args=(int(front["Travel_Speed_v"].idxmax()),))

    sel = front.iloc[selected_idx]

    with c_plot:
        render_pareto_chart(front, priced_cloud, selected_idx, show_cloud)

    # --- KPI strip for the selected point ------------------------------------
    st.markdown(f"#### Selected setting  ·  #{selected_idx}")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Voltage", f"{sel.Voltage_V:.1f} V")
    k2.metric("Current", f"{sel.Current_A:.0f} A")
    k3.metric("Travel speed", f"{sel.Travel_Speed_v:.0f} mm/min")
    k4.metric("P(defect)", f"{sel.Defect_Probability:.1%}")
    k5.metric("Expected cost", f"{money(sel.Total_Expected_Cost_per_m)}/m")

    # --- Cost decomposition (built-in bar chart; no extra plotting dependency) -
    st.markdown("**Where the money goes** — cost-of-quality breakdown ($/m):")
    breakdown = pd.DataFrame({
        "Cost component": ["Operating", "Appraisal (NDT)",
                           "Internal risk", "External risk"],
        "$ / m": [sel.Operating_Cost_per_m, sel.Appraisal_Cost_per_m,
                  sel.Internal_Risk_per_m, sel.External_Risk_per_m],
    }).set_index("Cost component")
    st.bar_chart(breakdown, horizontal=True, height=220)

    st.caption(
        f"Optimizer: **{model_name}**  ·  {len(front)} non-dominated points out of "
        f"{len(priced_cloud):,} feasible settings swept.")


# -----------------------------------------------------------------------------
# TAB 2 — ROBUSTNESS & RISK PROFILE (MONTE CARLO)
# -----------------------------------------------------------------------------
with tab2:
    sel = front.iloc[st.session_state[_SEL_KEY]]
    st.subheader("How fragile is this setting?")
    st.markdown(
        f"We hold the commanded optimum "
        f"**V={sel.Voltage_V:.1f} V · I={sel.Current_A:.0f} A · "
        f"v={sel.Travel_Speed_v:.0f} mm/min** and flood it with realistic machine "
        "variation. A tight distribution = robust; a long tail to the right = a "
        "setting perched next to a metallurgical cliff.")

    ctrl1, ctrl2 = st.columns([3, 1])
    with ctrl2:
        n_sims = st.select_slider("Simulations", options=[1000, 2000, 5000, 10000],
                                  value=5000)
        if st.button("🎲 Resample", width="stretch",
                     help="Draw a fresh random sample."):
            st.session_state["mc_seed"] = st.session_state.get("mc_seed", 0) + 1
    with ctrl1:
        with st.expander("Machine-variation noise (advanced)"):
            s_v = st.slider("σ Voltage (V)", 0.0, 2.0, float(DEFAULT_SIGMA_V), 0.1)
            s_i = st.slider("σ Current (A)", 0.0, 20.0, float(DEFAULT_SIGMA_I), 0.5)
            s_spd = st.slider("σ Travel speed (mm/min)", 0.0, 50.0,
                              float(DEFAULT_SIGMA_V_SPEED), 1.0)

    seed = st.session_state.get("mc_seed", 0)
    sim = cached_monte_carlo(MODEL_PATH, float(sel.Voltage_V), float(sel.Current_A),
                             float(sel.Travel_Speed_v), *FIN, seed, int(n_sims),
                             s_v, s_i, s_spd)
    stats = summarize_monte_carlo(sim)
    nominal = float(sel.Total_Expected_Cost_per_m)

    render_cost_histogram(sim, stats, nominal)

    # --- Risk KPIs -----------------------------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nominal (optimizer)", f"{money(nominal)}/m")
    m2.metric("Mean under variation", f"{money(stats['mean'])}/m",
              delta=f"{money(stats['mean'] - nominal)}", delta_color="inverse")
    m3.metric("P95 — bad day", f"{money(stats['p95'])}/m")
    m4.metric("CVaR-95 (worst 5%)", f"{money(stats['cvar_95'])}/m")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Std. deviation", f"{money(stats['std'])}/m")
    m6.metric("Fragility index (CV)", f"{stats['cv']:.1%}")
    m7.metric("Mean P(defect)", f"{stats['mean_defect_probability']:.1%}")
    m8.metric("Drift outside AWS", f"{stats['prob_non_compliant']:.1%}")

    # --- Automatic verdict ---------------------------------------------------
    tail_ratio = stats["p95"] / stats["mean"] if stats["mean"] else 1.0
    if stats["cv"] < 0.10 and tail_ratio < 1.25:
        st.success(
            "🟢 **Robust.** Costs stay tightly clustered under machine variation — "
            "this setting tolerates normal shop-floor drift.")
    elif stats["cv"] < 0.25 and tail_ratio < 1.75:
        st.warning(
            "🟡 **Moderately sensitive.** There is a noticeable tail; hold the "
            "process parameters tightly and monitor NDT results.")
    else:
        st.error(
            "🔴 **Fragile.** A long, expensive right tail means small drifts can "
            "trigger costly defects. Consider a slightly slower / cheaper-tail "
            "point on the Pareto front even at a higher nominal cost.")


# -----------------------------------------------------------------------------
# TAB 3 — DRAFT WPS & AWS COMPLIANCE
# -----------------------------------------------------------------------------
with tab3:
    sel = front.iloc[st.session_state[_SEL_KEY]]
    st.subheader("Draft Welding Procedure Specification (WPS)")
    st.markdown(
        "Pre-filled with the optimizer's selected set-points. You may **override** "
        "them for a what-if compliance check — push a value outside AWS D1.1 and "
        "the code gate below turns red.")

    # --- Editable final set-points (wider than AWS so violations are reachable) -
    e1, e2, e3 = st.columns(3)
    V = e1.number_input("Voltage  V  (V)", min_value=15.0, max_value=40.0,
                        value=float(round(sel.Voltage_V, 1)), step=0.5)
    I = e2.number_input("Current  I  (A)", min_value=120.0, max_value=340.0,
                        value=float(round(sel.Current_A)), step=5.0)
    v = e3.number_input("Travel speed  v  (mm/min)", min_value=150.0,
                        max_value=750.0, value=float(round(sel.Travel_Speed_v)),
                        step=10.0)

    # --- Derived physics + predicted quality for the (possibly edited) point ---
    Q = float(calculate_heat_input(V, I, v))          # J/mm
    t85 = float(calculate_t85(V, I, v))               # s
    throughput = v * ECON.MM_MIN_TO_M_HR              # m/hr
    econ = EconomicConfig(
        OPERATING_COST_PER_HR=op_cost, APPRAISAL_COST_PER_HR=app_cost,
        INTERNAL_FAILURE_COST_PER_M=int_cost,
        INTERNAL_FAILURE_DOWNTIME_PER_HR=int_down,
        EXTERNAL_FAILURE_COST_PER_DEFECT=ext_cost, NDT_CATCH_RATE=catch_rate)
    p_defect = predict_defect_probability(_estimator_of(bundle), V, I, v)
    exp_cost = float(calculate_expected_coq(v, p_defect, config=econ))
    compliant = bool(validate_aws_boundaries(V, I, v))

    # --- The formatted WPS sheet ---------------------------------------------
    left, right = st.columns(2)
    with left:
        st.markdown("##### Procedure & Materials")
        st.table(pd.DataFrame({
            "Field": ["Base material", "Plate thickness", "Filler wire",
                      "Shielding gas", "Transfer / polarity", "Process"],
            "Specification": [
                CONFIG.MATERIAL,
                f"{CONFIG.PLATE_THICKNESS_MM:.0f} mm",
                "ER70S-6 (solid, 1.2 mm)",
                "Ar-CO₂ (representative)",
                "Spray / DCEP",
                "GMAW (135)",
            ],
        }))
    with right:
        st.markdown("##### Essential Variables")
        st.table(pd.DataFrame({
            "Parameter": ["Arc voltage  (V)", "Welding current  (I)",
                          "Travel speed  (v)", "Net heat input  Q",
                          "t(8/5) cooling", "Throughput"],
            "Value": [f"{V:.1f} V", f"{I:.0f} A", f"{v:.0f} mm/min",
                      f"{Q / 1000.0:.2f} kJ/mm", f"{t85:.1f} s",
                      f"{throughput:.1f} m/hr"],
        }))

    q1, q2, q3 = st.columns(3)
    q1.metric("Predicted P(defect)", f"{p_defect:.1%}")
    q2.metric("Predicted quality", "Defect risk" if p_defect >= 0.5 else "Pass")
    q3.metric("Expected cost", f"{money(exp_cost)}/m")

    # --- AWS D1.1 compliance gate --------------------------------------------
    st.markdown("##### AWS D1.1 Compliance Check")
    if compliant:
        st.success("✅ **COMPLIANT** — all essential variables fall within the "
                   "AWS D1.1 process window. Cleared for a procedure trial.")
    else:
        st.error("🛑 **NON-COMPLIANT** — one or more essential variables violate "
                 "AWS D1.1. This procedure must not be released as written.")

    checks = [
        ("Arc voltage (V)", V, CONFIG.V_MIN, CONFIG.V_MAX, "V"),
        ("Welding current (I)", I, CONFIG.I_MIN, CONFIG.I_MAX, "A"),
        ("Travel speed (v)", v, CONFIG.V_SPEED_MIN, CONFIG.V_SPEED_MAX, "mm/min"),
    ]
    st.table(pd.DataFrame([
        {"Essential variable": name,
         "Value": f"{val:.1f} {u}",
         "AWS D1.1 range": f"{lo:.0f} – {hi:.0f} {u}",
         "Status": "✅ In range" if lo <= val <= hi else "❌ Out of range"}
        for name, val, lo, hi, u in checks
    ]))

    st.caption(
        "Draft only. Representative shielding gas / transfer mode shown for "
        "context; confirm against the governing WPS/PQR before production use.")
