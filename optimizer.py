"""
optimizer.py
============

Module 3 - The Economics Engine (Cost of Quality)
-------------------------------------------------

Phase 3 - Part 1

This module adds the **financial / economic framework** to the GMAW optimizer.
It converts a weld's *process throughput* and its *ML-predicted defect
probability* (from Phase 2's ``predict_weld``) into an **Expected Total Quality
Cost (TQC) per meter of weld**, expressed in US dollars.

It implements the classic **Cost of Quality (COQ)** decomposition:

    Total Expected Cost  =  Control Costs        (always incurred)
                          + Failure Risk Costs   (incurred in expectation)

    Control Costs  = Operating (running the robotic cell) + Appraisal (NDT)
    Failure Costs  = Internal Failure (caught -> rework)  +  External
                     Failure (escaped -> customer line-stop penalty)

The central economic tension this quantifies: welding *faster* (higher travel
speed ``v``) lowers the per-meter operating and appraisal cost, but if speed
pushes the process out of its stable window the ML defect probability rises —
and the failure-risk term (especially a single escaped defect at $54k) can dwarf
any throughput savings. Phase 4 will use this objective to find the Pareto
front; here we only build the math.

Vectorisation
-------------
Every function accepts either plain Python scalars *or* ``pandas.Series`` /
``numpy`` arrays (all arithmetic is element-wise), so the Phase-2 pipeline can
stream whole DataFrame columns through them.

Phase 4 update: this file now ALSO contains the multi-objective decision engine
(Part 2, below) that sweeps a dense V/I/v grid, scores it with the ML model and
this economics engine, and extracts the non-dominated **Pareto front** trading
travel speed against expected quality cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Physics backbone (Task 2.1) — needed to build the ML feature matrix for the
# real Phase-2 estimator during the grid sweep. physics_engine has no heavy
# dependencies (numpy only), so this coupling is cheap.
from physics_engine import calculate_heat_input, calculate_t85


# =============================================================================
# 1. FINANCIAL CONFIGURATION
# =============================================================================
# All monetary constants live in one immutable, self-documenting place.
# Figures are 2024-2026 industry averages for a fully-burdened robotic GMAW cell.
# =============================================================================

@dataclass(frozen=True)
class EconomicConfig:
    """Immutable container for all financial constants (USD)."""

    # --- Control costs (always incurred, priced per HOUR) -------------------
    OPERATING_COST_PER_HR: float = 105.00     # C_op  : fully-burdened cell rate   [$/hr]
    APPRAISAL_COST_PER_HR: float = 165.00     # C_app : Phased-Array UT (NDT) rate [$/hr]

    # --- Internal failure (defect caught by NDT -> rework) ------------------
    #   Two components: a per-METER rework cost, plus a per-HOUR lost-opportunity
    #   downtime cost while the rework is performed.
    INTERNAL_FAILURE_COST_PER_M: float = 393.70    # C_if (material+labour) [$/m]  (=$120/ft)
    INTERNAL_FAILURE_DOWNTIME_PER_HR: float = 200.00  # C_if downtime         [$/hr]

    # --- External failure (defect ESCAPES NDT -> reaches customer) ----------
    EXTERNAL_FAILURE_COST_PER_DEFECT: float = 54000.00  # C_ef : OEM line-stop penalty [$/escape]

    # --- Inspection effectiveness -------------------------------------------
    NDT_CATCH_RATE: float = 0.95   # CR : fraction of defects NDT catches (=> 5% escape) [-]

    # --- Unit conversion ----------------------------------------------------
    #   mm/min -> m/hr :  v [mm/min] * (1 m / 1000 mm) * (60 min / 1 hr) = v * 60/1000
    MM_MIN_TO_M_HR: float = 60.0 / 1000.0     # = 0.06


# Single shared, ready-to-import instance.
#     from optimizer import ECON, calculate_expected_coq, ...
ECON = EconomicConfig()


# =============================================================================
# 2. THROUGHPUT CALCULATOR
# =============================================================================

def calculate_throughput(v_mm_min, config: EconomicConfig = ECON):
    r"""Convert travel speed to weld throughput.

    .. math::

        \text{throughput}\;[\text{m/hr}] = v\;[\text{mm/min}] \times \frac{60}{1000}

    Parameters
    ----------
    v_mm_min : float | array-like
        Travel speed [mm/min].
    config : EconomicConfig, optional
        Financial/unit constants (defaults to ``ECON``).

    Returns
    -------
    float | array-like
        Throughput [meters/hour]. Scalar in -> scalar out; Series in -> Series out.

    Example
    -------
    >>> calculate_throughput(400)   # 400 mm/min
    24.0
    """
    return v_mm_min * config.MM_MIN_TO_M_HR


# =============================================================================
# 3. COST OF QUALITY (COQ) OBJECTIVE FUNCTION
# =============================================================================

def calculate_expected_coq(v_mm_min, defect_probability,
                           config: EconomicConfig = ECON,
                           breakdown: bool = False):
    r"""Expected Total Quality Cost (TQC) per METER of weld, in USD.

    Per-meter cost model
    --------------------
    Let ``T`` = throughput [m/hr] = :func:`calculate_throughput` (v).

    1. **Operating cost**  (deterministic control cost)::

           C_op / T                               [$/m]

    2. **Appraisal cost**  (deterministic control cost, 100% NDT coverage)::

           C_app / T                              [$/m]

    3. **Internal failure risk**  (defect caught by NDT -> rework)::

           p * CR * ( C_if_per_m + C_if_downtime / T )     [$/m]

    4. **External failure risk**  (defect escapes NDT -> customer penalty)::

           p * (1 - CR) * C_ef                    [$/m]

    where ``p`` = ``defect_probability`` in [0, 1] and ``CR`` = NDT catch rate.

    **Total Expected Cost per meter = (1) + (2) + (3) + (4).**

    Parameters
    ----------
    v_mm_min : float | array-like
        Travel speed [mm/min].
    defect_probability : float | array-like
        ML-predicted probability of a defect, in [0, 1] (from Phase 2).
    config : EconomicConfig, optional
        Financial constants (defaults to ``ECON``).
    breakdown : bool, optional
        If ``False`` (default) return only the scalar/array **total** TQC per
        meter. If ``True`` return a ``dict`` of every sub-component (useful for
        :func:`apply_economics` and for cost-driver analysis).

    Returns
    -------
    float | array-like              (when ``breakdown=False``)
        Total expected cost per meter [$/m].
    dict                            (when ``breakdown=True``)
        Keys: ``throughput_m_hr``, ``operating_cost_per_m``,
        ``appraisal_cost_per_m``, ``internal_failure_cost_per_m``,
        ``external_failure_cost_per_m``, ``control_cost_per_m``,
        ``risk_cost_per_m``, ``total_expected_cost_per_m``.
    """
    p = defect_probability
    cr = config.NDT_CATCH_RATE

    # Throughput [m/hr]. (Assumes v > 0; a zero speed yields infinite per-meter
    # cost, which is the physically correct limit — an idle torch welds nothing.)
    throughput = calculate_throughput(v_mm_min, config=config)

    # (1) + (2) Deterministic control costs -> $/m
    operating_cost = config.OPERATING_COST_PER_HR / throughput
    appraisal_cost = config.APPRAISAL_COST_PER_HR / throughput

    # (3) Internal failure risk (caught) -> $/m
    internal_failure_cost = (
        p * cr * (config.INTERNAL_FAILURE_COST_PER_M
                  + config.INTERNAL_FAILURE_DOWNTIME_PER_HR / throughput)
    )

    # (4) External failure risk (escaped) -> $/m
    external_failure_cost = p * (1.0 - cr) * config.EXTERNAL_FAILURE_COST_PER_DEFECT

    # Grouped buckets (Control vs Risk) and the grand total.
    control_cost = operating_cost + appraisal_cost
    risk_cost = internal_failure_cost + external_failure_cost
    total_cost = control_cost + risk_cost

    if not breakdown:
        return total_cost

    return {
        "throughput_m_hr": throughput,
        "operating_cost_per_m": operating_cost,
        "appraisal_cost_per_m": appraisal_cost,
        "internal_failure_cost_per_m": internal_failure_cost,
        "external_failure_cost_per_m": external_failure_cost,
        "control_cost_per_m": control_cost,       # operating + appraisal
        "risk_cost_per_m": risk_cost,             # internal + external failure
        "total_expected_cost_per_m": total_cost,
    }


# =============================================================================
# 4. DATAFRAME INTEGRATION
# =============================================================================

# Expected input column names (as specified by the Phase-3 brief).
SPEED_COLUMN = "Travel_Speed_v"          # travel speed [mm/min]
DEFECT_PROB_COLUMN = "Defect_Probability"  # ML defect probability [0, 1]


def apply_economics(df, config: EconomicConfig = ECON):
    """Apply the COQ model across a DataFrame and append the cost columns.

    The input DataFrame must contain:
        * ``Travel_Speed_v``      - travel speed [mm/min]
        * ``Defect_Probability``  - ML defect probability [0, 1]

    The returned copy gains the throughput plus the full **PAF (Prevention,
    Appraisal, Failure)** cost decomposition as 5 distinct cost columns:
        * ``Throughput_m_hr``            - throughput [m/hr]
        * ``Operating_Cost_per_m``       - operating cost only, C_op / T [$/m]
        * ``Appraisal_Cost_per_m``       - NDT appraisal cost, C_app / T [$/m]
        * ``Internal_Risk_per_m``        - internal failure risk (caught) [$/m]
        * ``External_Risk_per_m``        - external failure risk (escaped) [$/m]
        * ``Total_Expected_Cost_per_m``  - grand total [$/m]

    Invariant
    ---------
    The four cost columns sum exactly to the total::

        Operating_Cost_per_m + Appraisal_Cost_per_m
            + Internal_Risk_per_m + External_Risk_per_m
            == Total_Expected_Cost_per_m

    This fully-transparent PAF split is what the Phase-4 dashboard consumes.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain ``Travel_Speed_v`` and ``Defect_Probability``.
    config : EconomicConfig, optional
        Financial constants (defaults to ``ECON``).

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` with the four cost columns appended.
    """
    required = [SPEED_COLUMN, DEFECT_PROB_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"apply_economics requires columns {required}; missing {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    out = df.copy()

    # Vectorised breakdown over the whole columns (dict of Series).
    coq = calculate_expected_coq(
        out[SPEED_COLUMN], out[DEFECT_PROB_COLUMN],
        config=config, breakdown=True,
    )

    out["Throughput_m_hr"] = coq["throughput_m_hr"]
    out["Operating_Cost_per_m"] = coq["operating_cost_per_m"]         # C_op / T
    out["Appraisal_Cost_per_m"] = coq["appraisal_cost_per_m"]         # C_app / T
    out["Internal_Risk_per_m"] = coq["internal_failure_cost_per_m"]   # p*CR*(...)
    out["External_Risk_per_m"] = coq["external_failure_cost_per_m"]   # p*(1-CR)*C_ef
    out["Total_Expected_Cost_per_m"] = coq["total_expected_cost_per_m"]
    return out


# =============================================================================
# 5. MULTI-OBJECTIVE OPTIMISATION  --  THE PARETO FRONT  (Phase 4, Part 2)
# =============================================================================
# Method: Option B - Dense Parametric Grid Sweep.
#
# The defect probability comes from non-linear tree ensembles (RF / XGBoost),
# so the objective space is non-differentiable -> gradient solvers (SLSQP) are
# inappropriate. A dense grid sweep is derivative-free, exhaustive over the
# (small) 3-D AWS box, and trivially parallel/vectorised, so it robustly finds
# the global Pareto set without getting trapped in local optima.
#
# Two conflicting objectives:
#     * MINIMISE  Total_Expected_Cost_per_m   (from the economics engine)
#     * MAXIMISE  Travel_Speed_v              (throughput)
# =============================================================================

# --- AWS D1.1 decision-variable bounds & default grid resolution -------------
#   (lo, hi, step) ; endpoints inclusive.
VOLTAGE_GRID = (24.0, 30.0, 0.5)     # V : 13 levels
CURRENT_GRID = (200.0, 280.0, 5.0)   # I : 17 levels
SPEED_GRID = (300.0, 600.0, 10.0)    # v : 31 levels  -> 13*17*31 = 6851 combos

# Feature order the Phase-2 model was TRAINED on (== ml_pipeline.FEATURE_COLUMNS).
# Kept explicit here so the grid sweep builds the matrix in the exact same order
# without importing the (heavy) ml_pipeline module.
_ML_FEATURE_ORDER = (
    "Current_A", "Voltage_V", "TravelSpeed_mm_min",
    "Heat_Input_Q", "t_8_5_cooling_time",
)


def _arange_inclusive(lo: float, hi: float, step: float) -> np.ndarray:
    """Like ``np.arange`` but guarantees the endpoint is included and values are
    free of floating-point drift (e.g. 24.0, 24.5, ... , 30.0)."""
    n = int(round((hi - lo) / step)) + 1
    return np.round(lo + step * np.arange(n), 6)


def generate_search_space(voltage_grid=VOLTAGE_GRID,
                          current_grid=CURRENT_GRID,
                          speed_grid=SPEED_GRID) -> pd.DataFrame:
    """Generate every allowable (V, I, v) combination inside the AWS D1.1 box.

    Returns
    -------
    pandas.DataFrame
        Columns ``Voltage_V``, ``Current_A``, ``Travel_Speed_v`` — one row per
        grid point (default 13 x 17 x 31 = 6851 rows).
    """
    V = _arange_inclusive(*voltage_grid)
    I = _arange_inclusive(*current_grid)
    S = _arange_inclusive(*speed_grid)

    # Cartesian product via meshgrid, then flatten.
    gV, gI, gS = np.meshgrid(V, I, S, indexing="ij")
    return pd.DataFrame({
        "Voltage_V": gV.ravel(),
        "Current_A": gI.ravel(),
        "Travel_Speed_v": gS.ravel(),
    })


def _build_feature_matrix(space: pd.DataFrame) -> np.ndarray:
    """Build the ML feature matrix (with physics features) for a real estimator.

    Columns are produced in ``_ML_FEATURE_ORDER`` so they line up with how the
    Phase-2 model was trained.
    """
    V = space["Voltage_V"]
    I = space["Current_A"]
    v = space["Travel_Speed_v"]
    heat_q = np.asarray(calculate_heat_input(V, I, v), dtype=float)
    t85 = np.asarray(calculate_t85(V, I, v), dtype=float)
    return np.column_stack([
        I.to_numpy(dtype=float),   # Current_A
        V.to_numpy(dtype=float),   # Voltage_V
        v.to_numpy(dtype=float),   # TravelSpeed_mm_min
        heat_q,                    # Heat_Input_Q
        t85,                       # t_8_5_cooling_time
    ])


def _evaluate_defect_probability(ml_model, space: pd.DataFrame) -> np.ndarray:
    """Return P(defect) in [0, 1] for every row of ``space``.

    Accepts either:
      * a fitted estimator exposing ``predict_proba`` (the real Phase-2 model) —
        the physics feature matrix is built and scored; or
      * a plain callable ``ml_model(space) -> array`` (mock / custom scorer).
    """
    if hasattr(ml_model, "predict_proba"):
        X = _build_feature_matrix(space)
        proba = np.asarray(ml_model.predict_proba(X), dtype=float)
        classes = list(getattr(ml_model, "classes_", [0, 1]))
        pos = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return proba[:, pos]

    if callable(ml_model):
        return np.asarray(ml_model(space), dtype=float).ravel()

    raise TypeError(
        "ml_model must expose predict_proba (sklearn-style) or be callable "
        f"(space -> probabilities); got {type(ml_model)!r}"
    )


def evaluate_search_space(ml_model, search_space: pd.DataFrame = None,
                          config: EconomicConfig = ECON) -> pd.DataFrame:
    """Score the whole search space: attach ``Defect_Probability`` and the full
    PAF cost breakdown from :func:`apply_economics`.

    Returns the complete (un-filtered) evaluated grid — useful for plotting the
    cloud of feasible points behind the Pareto front.
    """
    space = generate_search_space() if search_space is None else search_space.copy()

    probs = _evaluate_defect_probability(ml_model, space)
    space["Defect_Probability"] = np.clip(probs, 0.0, 1.0)

    return apply_economics(space, config=config)


def pareto_mask(cost, speed) -> np.ndarray:
    """Boolean mask of non-dominated points for (MIN cost, MAX speed).

    A point is Pareto-optimal when no other point is simultaneously *cheaper or
    equal* in cost AND *faster or equal* in speed (with at least one strict).

    Implementation is an O(n log n) **skyline** scan: sort by cost ascending
    (ties broken by speed descending) and keep a point only if its speed
    strictly exceeds the best speed seen so far. This also de-duplicates points
    that share an identical (cost, speed) coordinate.
    """
    cost = np.asarray(cost, dtype=float)
    speed = np.asarray(speed, dtype=float)

    # lexsort uses the LAST key as primary: primary = cost asc, secondary = speed desc.
    order = np.lexsort((-speed, cost))

    mask = np.zeros(len(cost), dtype=bool)
    best_speed = -np.inf
    for idx in order:
        if speed[idx] > best_speed:
            mask[idx] = True
            best_speed = speed[idx]
    return mask


# Column order for the returned Pareto front (decision vars -> objectives -> costs).
_PARETO_COLUMNS = [
    "Voltage_V", "Current_A", "Travel_Speed_v",
    "Defect_Probability", "Throughput_m_hr",
    "Operating_Cost_per_m", "Appraisal_Cost_per_m",
    "Internal_Risk_per_m", "External_Risk_per_m",
    "Total_Expected_Cost_per_m",
]


def find_pareto_front(ml_model, search_space: pd.DataFrame = None,
                      config: EconomicConfig = ECON) -> pd.DataFrame:
    """Find the Pareto-optimal speed/cost trade-off set.

    Steps
    -----
    1. Build (or accept) the dense V/I/v search space.
    2. Score defect probability for every point via ``ml_model``.
    3. Price every point with the Phase-3 economics engine (5 cost columns).
    4. Non-dominated sort on (MIN Total_Expected_Cost_per_m, MAX Travel_Speed_v).
    5. Return the Pareto set sorted from lowest cost to highest speed.

    Parameters
    ----------
    ml_model : estimator with ``predict_proba`` OR callable(space) -> probs
        The trained Phase-2 pipeline, or a mock scorer.
    search_space : DataFrame, optional
        Pre-built grid (defaults to :func:`generate_search_space`).
    config : EconomicConfig, optional
        Financial constants (defaults to ``ECON``).

    Returns
    -------
    pandas.DataFrame
        ``pareto_front_df`` — the non-dominated points, columns in
        ``_PARETO_COLUMNS`` order, sorted by ascending total cost then speed.
    """
    priced = evaluate_search_space(ml_model, search_space, config=config)

    mask = pareto_mask(
        priced["Total_Expected_Cost_per_m"].to_numpy(),
        priced["Travel_Speed_v"].to_numpy(),
    )

    pareto = (priced[mask]
              .sort_values(["Total_Expected_Cost_per_m", "Travel_Speed_v"])
              .reset_index(drop=True))
    return pareto[_PARETO_COLUMNS]


# =============================================================================
# 6. SELF-TEST / DEMO
# =============================================================================
# Runs only on direct execution (``py optimizer.py``); never on import.
# =============================================================================

if __name__ == "__main__":
    print("optimizer.py - Economics Engine self-test")
    print("=" * 64)

    # --- Scalar sanity check -----------------------------------------------
    v_demo, p_demo = 400.0, 0.10
    tput = calculate_throughput(v_demo)
    coq = calculate_expected_coq(v_demo, p_demo, breakdown=True)

    print(f"Inputs            : v = {v_demo} mm/min,  P(defect) = {p_demo:.0%}")
    print(f"Throughput        : {tput:.2f} m/hr")
    print("-" * 64)
    print("Cost of Quality breakdown  [$ per meter of weld]:")
    print(f"  Operating   (C_op/T)               : {coq['operating_cost_per_m']:8.2f}")
    print(f"  Appraisal   (C_app/T)              : {coq['appraisal_cost_per_m']:8.2f}")
    print(f"  Internal failure risk (caught)     : {coq['internal_failure_cost_per_m']:8.2f}")
    print(f"  External failure risk (escaped)    : {coq['external_failure_cost_per_m']:8.2f}")
    print("  " + "-" * 44)
    print(f"  Control cost  (operating+appraisal): {coq['control_cost_per_m']:8.2f}")
    print(f"  Risk cost     (internal+external)  : {coq['risk_cost_per_m']:8.2f}")
    print(f"  TOTAL expected cost per meter      : {coq['total_expected_cost_per_m']:8.2f}")
    print("=" * 64)

    # --- Vectorised DataFrame demo ------------------------------------------
    try:
        demo = pd.DataFrame({
            "Travel_Speed_v":    [150.0, 250.0, 400.0, 500.0],
            "Defect_Probability": [0.02, 0.10, 0.35, 0.60],
        })
        priced = apply_economics(demo)
        print("\nVectorised apply_economics() demo:")
        with pd.option_context("display.width", 120):
            print(priced.to_string(index=False,
                  float_format=lambda x: f"{x:.2f}"))
        print("\nObservation: raising travel speed cuts Operating + Appraisal")
        print("cost, but Internal/External risk climbs with defect probability")
        print("- the core trade-off the Pareto optimiser below resolves.")
    except ImportError:
        print("\n(pandas not available - skipped DataFrame demo)")

    # --- Pareto optimisation demo (Phase 4) ---------------------------------
    print("\n" + "=" * 64)
    print("Pareto front demo (synthetic model: higher speed -> higher risk)")
    print("=" * 64)

    def _demo_mock(space):
        # Synthetic defect probability rising with travel speed.
        return (space["Travel_Speed_v"] - 300.0) / 300.0 * 0.8

    space = generate_search_space()
    pareto = find_pareto_front(_demo_mock, space)
    print(f"Search space   : {len(space):,} (V,I,v) combinations")
    print(f"Pareto-optimal : {len(pareto)} non-dominated points")
    print("\nCheapest 3 and fastest 3 points on the front [$ per meter]:")
    view = ["Voltage_V", "Current_A", "Travel_Speed_v", "Defect_Probability",
            "Throughput_m_hr", "Total_Expected_Cost_per_m"]
    ends = pd.concat([pareto[view].head(3), pareto[view].tail(3)])
    print(ends.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("=" * 64)
