"""
robustness.py
=============

Module 4 - Robust Optimization via Monte Carlo Simulation
---------------------------------------------------------

Phase 5 - Part 1

A single "optimal" welding setting on the Pareto front (Phase 4) is only as good
as our ability to *hold* it on the shop floor. Real robotic cells drift: the wire
feed hunts, the contact-tip-to-work distance wanders, the travel carriage jitters.
The nominal optimum may sit right next to a metallurgical cliff — a tiny, cheap
average cost that hides a long, expensive tail whenever the machine strays.

This module quantifies that **fragility**. It takes a chosen operating point
``(V_opt, I_opt, v_opt)`` and floods it with 5,000 synthetic neighbours drawn from
Gaussian noise that mimics real machine variation, then streams every neighbour
through the exact same physics -> ML -> economics pipeline the optimizer used:

    1. PHYSICS   (physics_engine)  : V,I,v  -> Heat_Input_Q, t(8/5) cooling time
    2. ML        (Phase-2 model)   : features -> P(defect)
    3. ECONOMICS (Phase-3 engine)  : apply_economics -> Total_Expected_Cost_per_m

The returned DataFrame is the raw material for the dashboard's risk histogram: a
tight, symmetric distribution means a *robust* setting; a right-skewed blow-out
means the setting is *fragile* and should be de-rated toward a calmer part of the
process window even at a small nominal-cost premium.

Public API
----------
    run_monte_carlo_simulation(V_opt, I_opt, v_opt, ml_model, num_simulations=5000)
        -> pandas.DataFrame of 5,000 priced, physics-tagged synthetic welds.
    summarize_monte_carlo(sim_df)   -> dict of risk statistics (mean, P95, CVaR...).
    predict_defect_probability(ml_model, V, I, v)  -> single-point P(defect) helper.

Run directly:  ``py robustness.py``  (self-test against the real saved model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Phase-2 physics backbone (Task 2.1).
from physics_engine import (
    calculate_heat_input,
    calculate_t85,
    validate_aws_boundaries,
)

# Phase-3 economics engine. ``apply_economics`` turns (speed, defect prob) into the
# full PAF cost breakdown; ``ECON``/``EconomicConfig`` let the dashboard inject
# user-tuned financial constants without touching this module.
from optimizer import apply_economics, ECON, EconomicConfig  # noqa: F401 (re-exported)


# =============================================================================
# 0. SIMULATION CONFIGURATION
# =============================================================================
# Standard deviations of real-world machine variation, as specified by the
# Phase-5 brief. These are the "jitter" a well-maintained robotic GMAW cell shows
# around its commanded set-points.
# =============================================================================

DEFAULT_NUM_SIMULATIONS = 5000

DEFAULT_SIGMA_V = 0.5      # Voltage      standard deviation [Volts]
DEFAULT_SIGMA_I = 5.0      # Current      standard deviation [Amps]
DEFAULT_SIGMA_V_SPEED = 15.0   # Travel speed standard deviation [mm/min]

# Physical floors. Gaussian noise is unbounded, so a (vanishingly unlikely) draw
# could in principle go non-physical (<= 0) and blow up the 1/v throughput term.
# These floors are ~40 sigma away for any realistic optimum, so they never bias a
# genuine distribution — they are pure numerical safety rails.
_FLOOR_V = 0.1
_FLOOR_I = 1.0
_FLOOR_SPEED = 1.0

# Feature vector order the Phase-2 model was TRAINED on. This mirrors
# ``ml_pipeline.FEATURE_COLUMNS`` and ``optimizer._ML_FEATURE_ORDER`` exactly, but
# is duplicated here (as a positional list of *this module's* column names) so
# robustness.py stays lightweight and never has to import the heavy ml_pipeline.
# The model is positional (trained on a bare numpy matrix), so ORDER is what
# matters — the names below just tell us which sim column feeds each slot.
_ML_FEATURE_ORDER = (
    "Current_A",           # -> TrainedFeature[0]  Current_A
    "Voltage_V",           # -> TrainedFeature[1]  Voltage_V
    "Travel_Speed_v",      # -> TrainedFeature[2]  TravelSpeed_mm_min
    "Heat_Input_Q",        # -> TrainedFeature[3]  Heat_Input_Q
    "t_8_5_cooling_time",  # -> TrainedFeature[4]  t_8_5_cooling_time
)


# =============================================================================
# 1. ML SCORING HELPER  (shared by the batch simulation and single-point WPS)
# =============================================================================

def _unwrap_estimator(ml_model):
    """Accept either a bare estimator/callable or the saved joblib *bundle* dict.

    ``ml_pipeline.save_artifacts`` persists a dict
    ``{"model", "model_name", "features"}`` rather than a bare estimator, so this
    lets callers pass whichever they have on hand without ceremony.
    """
    if isinstance(ml_model, dict) and "model" in ml_model:
        return ml_model["model"]
    return ml_model


def _defect_probabilities(ml_model, sim: pd.DataFrame) -> np.ndarray:
    """Return P(defect) in [0, 1] for every row of ``sim``.

    Mirrors ``optimizer._evaluate_defect_probability`` so the Monte Carlo cloud is
    scored on the *identical* probability path as the Pareto front — otherwise the
    simulation mean could drift away from the optimizer's own cost estimate and
    make the dashboard self-inconsistent.

    Accepts either:
      * a fitted estimator exposing ``predict_proba`` (the real Phase-2 model), or
      * a plain callable ``ml_model(sim) -> probabilities`` (mock / custom scorer).
    """
    estimator = _unwrap_estimator(ml_model)

    if hasattr(estimator, "predict_proba"):
        # Build the feature matrix in the exact trained order (positional).
        X = np.column_stack(
            [sim[col].to_numpy(dtype=float) for col in _ML_FEATURE_ORDER]
        )
        proba = np.asarray(estimator.predict_proba(X), dtype=float)
        # Locate the "defect" (class == 1) column robustly.
        classes = list(getattr(estimator, "classes_", [0, 1]))
        pos = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return proba[:, pos]

    if callable(estimator):
        return np.asarray(estimator(sim), dtype=float).ravel()

    raise TypeError(
        "ml_model must expose predict_proba (sklearn-style), be a callable "
        f"(sim -> probabilities), or be a bundle dict; got {type(ml_model)!r}"
    )


def _attach_physics(df: pd.DataFrame) -> pd.DataFrame:
    """Stream V/I/v through physics_engine and attach Q, t(8/5), AWS compliance.

    Operates in place on a DataFrame that already has ``Voltage_V``,
    ``Current_A`` and ``Travel_Speed_v`` columns; returns it for chaining.
    """
    V, I, v = df["Voltage_V"], df["Current_A"], df["Travel_Speed_v"]
    df["Heat_Input_Q"] = calculate_heat_input(V, I, v)          # J/mm
    df["t_8_5_cooling_time"] = calculate_t85(V, I, v)           # seconds
    df["is_compliant"] = validate_aws_boundaries(V, I, v)       # bool (AWS D1.1)
    return df


# =============================================================================
# 2. THE MONTE CARLO SIMULATION  (the module's headline function)
# =============================================================================

def run_monte_carlo_simulation(V_opt: float, I_opt: float, v_opt: float,
                               ml_model,
                               num_simulations: int = DEFAULT_NUM_SIMULATIONS,
                               sigma_V: float = DEFAULT_SIGMA_V,
                               sigma_I: float = DEFAULT_SIGMA_I,
                               sigma_v: float = DEFAULT_SIGMA_V_SPEED,
                               config: EconomicConfig = ECON,
                               random_state: int | None = None) -> pd.DataFrame:
    r"""Stress-test the fragility of a chosen optimal welding setting.

    Generates ``num_simulations`` synthetic welds around the commanded optimum by
    injecting independent Gaussian machine-variation noise:

    .. math::

        V \sim \mathcal{N}(V_{opt},\, 0.5^2) \quad[\text{Volts}]         \\
        I \sim \mathcal{N}(I_{opt},\, 5.0^2) \quad[\text{Amps}]          \\
        v \sim \mathcal{N}(v_{opt},\, 15.0^2)\quad[\text{mm/min}]

    then prices every neighbour through the full pipeline:

        physics_engine  ->  ml_model.predict_proba  ->  apply_economics

    Parameters
    ----------
    V_opt, I_opt, v_opt : float
        The chosen optimal set-points (typically one row of the Pareto front).
    ml_model : estimator with ``predict_proba`` | callable(sim) -> probs | bundle dict
        The trained Phase-2 pipeline (or a mock scorer for testing).
    num_simulations : int, optional
        Number of synthetic welds to draw (default 5,000, per the brief).
    sigma_V, sigma_I, sigma_v : float, optional
        Standard deviations of the machine variation (defaults 0.5 V / 5 A /
        15 mm-min). Exposed so the dashboard can model tighter or looser cells.
    config : EconomicConfig, optional
        Financial constants for the economics engine (defaults to ``ECON``). The
        dashboard passes a user-tuned instance here.
    random_state : int or None, optional
        Seed for reproducibility. ``None`` (default) => fresh randomness; the
        dashboard passes a fixed seed so the histogram is stable across reruns.

    Returns
    -------
    pandas.DataFrame
        One row per synthetic weld, with the decision variables, the physics
        columns (``Heat_Input_Q``, ``t_8_5_cooling_time``), ``is_compliant``,
        ``Defect_Probability`` and the full PAF cost breakdown ending in
        ``Total_Expected_Cost_per_m``. Ready to be graphed directly.
    """
    if num_simulations <= 0:
        raise ValueError(f"num_simulations must be positive, got {num_simulations}")

    # A local Generator keeps this function reproducible AND thread-safe (it never
    # touches NumPy's global RNG state).
    rng = np.random.default_rng(random_state)

    # --- 1. Inject Gaussian machine-variation noise around the optimum ---------
    V = rng.normal(V_opt, sigma_V, num_simulations)
    I = rng.normal(I_opt, sigma_I, num_simulations)
    v = rng.normal(v_opt, sigma_v, num_simulations)

    # Numerical safety rails only (see _FLOOR_* note above) — deliberately NOT the
    # AWS window: drift *past* the code boundary is exactly the risk we want to see.
    V = np.clip(V, _FLOOR_V, None)
    I = np.clip(I, _FLOOR_I, None)
    v = np.clip(v, _FLOOR_SPEED, None)

    sim = pd.DataFrame({
        "Voltage_V": V,
        "Current_A": I,
        "Travel_Speed_v": v,     # name expected by apply_economics
    })

    # --- 2. PHYSICS: derive Q and t(8/5) via physics_engine --------------------
    _attach_physics(sim)

    # --- 3. ML: defect probability from the Phase-2 model ----------------------
    sim["Defect_Probability"] = np.clip(_defect_probabilities(ml_model, sim), 0.0, 1.0)

    # --- 4. ECONOMICS: Phase-3 apply_economics -> Total_Expected_Cost_per_m ----
    priced = apply_economics(sim, config=config)

    return priced


# =============================================================================
# 3. SINGLE-POINT SCORER  (used by the dashboard's WPS tab)
# =============================================================================

def predict_defect_probability(ml_model, V: float, I: float, v: float) -> float:
    """Score P(defect) for one exact (V, I, v) set-point through the real model.

    A convenience wrapper so the WPS / compliance tab can report the predicted
    quality of the *precise* commanded values (not a noisy neighbour) using the
    identical feature pipeline as the batch simulation.
    """
    one = pd.DataFrame({"Voltage_V": [float(V)],
                        "Current_A": [float(I)],
                        "Travel_Speed_v": [float(v)]})
    _attach_physics(one)
    return float(np.clip(_defect_probabilities(ml_model, one)[0], 0.0, 1.0))


# =============================================================================
# 4. RISK SUMMARY  (turns the raw cloud into decision-ready statistics)
# =============================================================================

def summarize_monte_carlo(sim: pd.DataFrame,
                          cost_column: str = "Total_Expected_Cost_per_m") -> dict:
    """Condense a simulation DataFrame into a dictionary of risk statistics.

    Beyond the mean, the *tail* metrics are what expose fragility:

    * ``p95`` / ``p99``  - "bad day" costs a plant will actually hit.
    * ``cvar_95``        - Conditional Value-at-Risk: the *average* cost across the
                           worst 5 % of outcomes (a.k.a. expected shortfall). This
                           is the number a risk-averse operations manager cares
                           about most, because it prices the tail, not just its edge.
    * ``cv``             - coefficient of variation (std / mean): a scale-free
                           **fragility index**. Low => robust; high => fragile.
    * ``prob_non_compliant`` - share of draws that drifted outside AWS D1.1.
    """
    cost = sim[cost_column].to_numpy(dtype=float)

    p05, p50, p90, p95, p99 = np.percentile(cost, [5, 50, 90, 95, 99])
    mean = float(cost.mean())
    std = float(cost.std(ddof=1)) if cost.size > 1 else 0.0

    # Conditional Value-at-Risk (expected shortfall) at the 95 % level.
    tail = cost[cost >= p95]
    cvar_95 = float(tail.mean()) if tail.size else float(p95)

    summary = {
        "n": int(cost.size),
        "mean": mean,
        "std": std,
        "cv": (std / mean) if mean else float("nan"),
        "min": float(cost.min()),
        "p05": float(p05),
        "median": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(cost.max()),
        "cvar_95": cvar_95,
        "mean_defect_probability": float(sim["Defect_Probability"].mean())
        if "Defect_Probability" in sim else float("nan"),
        "prob_non_compliant": float((~sim["is_compliant"].to_numpy(dtype=bool)).mean())
        if "is_compliant" in sim else float("nan"),
    }
    return summary


# =============================================================================
# 5. SELF-TEST / DEMO
# =============================================================================
# Runs only on direct execution (``py robustness.py``); never on import. Loads the
# REAL saved Phase-2 model if present so this doubles as an end-to-end integration
# check of the physics -> ML -> economics chain; otherwise falls back to a mock.
# =============================================================================

if __name__ == "__main__":
    import os
    import joblib

    _HERE = os.path.dirname(os.path.abspath(__file__))
    _MODEL_PATH = os.path.join(_HERE, "gmaw_quality_model.joblib")

    print("robustness.py - Monte Carlo fragility self-test")
    print("=" * 68)

    # --- Load the real model, or fall back to a synthetic scorer ---------------
    try:
        bundle = joblib.load(_MODEL_PATH)
        model = bundle["model"] if isinstance(bundle, dict) else bundle
        model_label = (f"real Phase-2 model "
                       f"({bundle.get('model_name', '?')})"
                       if isinstance(bundle, dict) else "real Phase-2 model")
    except Exception as exc:  # pragma: no cover - demo convenience only
        print(f"(could not load {_MODEL_PATH}: {exc})")
        print("Falling back to a synthetic scorer (higher speed -> higher risk).")

        def model(space):  # noqa: E306 - inline mock
            return (space["Travel_Speed_v"] - 300.0) / 300.0 * 0.8

        model_label = "synthetic mock"

    # --- A representative mid-front operating point ----------------------------
    V_opt, I_opt, v_opt = 27.0, 250.0, 420.0
    print(f"Scorer            : {model_label}")
    print(f"Optimum tested    : V={V_opt} V, I={I_opt} A, v={v_opt} mm/min")
    print(f"Machine variation : sigma_V={DEFAULT_SIGMA_V}, "
          f"sigma_I={DEFAULT_SIGMA_I}, sigma_v={DEFAULT_SIGMA_V_SPEED}")

    sim = run_monte_carlo_simulation(
        V_opt, I_opt, v_opt, model,
        num_simulations=DEFAULT_NUM_SIMULATIONS, random_state=42,
    )
    stats = summarize_monte_carlo(sim)

    print("-" * 68)
    print(f"Simulated welds   : {stats['n']:,}")
    print(f"Cost per meter [$] -> mean  {stats['mean']:8.2f}   "
          f"std {stats['std']:7.2f}   (CV {stats['cv']:.2%})")
    print(f"                     median{stats['median']:8.2f}   "
          f"min {stats['min']:7.2f}   max {stats['max']:8.2f}")
    print(f"Tail risk          -> P95 {stats['p95']:8.2f}   "
          f"P99 {stats['p99']:8.2f}   CVaR95 {stats['cvar_95']:8.2f}")
    print(f"Mean P(defect)     : {stats['mean_defect_probability']:.3f}")
    print(f"Drifted outside AWS: {stats['prob_non_compliant']:.1%} of runs")
    print("=" * 68)
    print("Columns returned  :", ", ".join(sim.columns))
    print("Interpretation    : a right-skewed spread (mean << P95) flags a")
    print("                    FRAGILE setting sitting near a metallurgical cliff.")
