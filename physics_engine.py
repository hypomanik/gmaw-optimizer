"""
physics_engine.py
=================

Metallurgical Physics Backbone for the GMAW Optimization Tool
-------------------------------------------------------------

Phase 2 - Task 2.1

This module is the *mathematical backbone* of the project. It encodes the
first-principles thermal physics of Gas Metal Arc Welding (GMAW) so that a
later, separate module (``ml_pipeline.py``) can read the empirical dataset
(``gmaw_weld_data.csv``) and stream its columns through these functions.

Design goals
------------
1. **Physics first.** Every function implements a recognised analytical model
   (net heat input and the Rosenthal/Rykalin 3-D thick-plate cooling law).
2. **Vectorisation.** Every function accepts either plain Python scalars *or*
   ``pandas.Series`` / ``numpy.ndarray`` inputs. Because all arithmetic is
   written with element-wise operators, a Series in yields a Series out with no
   special-casing required. This lets the ML pipeline do, e.g.::

       df["Q_linear"] = calculate_heat_input(df["V"], df["I"], df["v"])

3. **Unit hygiene.** The single most common source of bugs in welding-physics
   code is silent unit mismatch (mm/min vs mm/sec, kJ vs J, W vs J/s). Units
   are documented on *every* term and converted explicitly and visibly.

Author: Lead Python Developer / Metallurgical Data Scientist
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

# ``pandas`` is not imported directly here — the functions are written to be
# duck-typed against any array-like (numpy arrays, pandas Series). This keeps
# the physics engine free of a hard pandas dependency while remaining fully
# compatible with the DataFrame columns the ML pipeline will hand it.


# =============================================================================
# 1. PROJECT CONFIGURATION
# =============================================================================
# All physical constants and process assumptions live in one immutable place.
# A frozen dataclass is used instead of loose module globals so that:
#   * the values are grouped, self-documenting, and type-checked,
#   * they cannot be accidentally mutated at runtime (``frozen=True``),
#   * the ML pipeline can import a single object (``CONFIG``) and read from it.
# =============================================================================

@dataclass(frozen=True)
class WeldConfig:
    """Immutable container for all GMAW process constants.

    Material of record: ASTM A36 Carbon Steel, 10 mm plate, GMAW solid wire
    (ER70S-6 class) in the short-circuit / spray transfer regimes.
    """

    # --- Process ------------------------------------------------------------
    ETA: float = 0.80          # Arc/process efficiency [-] (GMAW solid wire)

    # --- Material: ASTM A36 Carbon Steel ------------------------------------
    MATERIAL: str = "ASTM A36 Carbon Steel"
    PLATE_THICKNESS_MM: float = 10.0        # h  : plate thickness            [mm]
    THERMAL_CONDUCTIVITY: float = 0.05      # k  : thermal conductivity  [W/(mm*K)]
    SPECIFIC_HEAT: float = 480.0            # Cp : specific heat capacity  [J/(kg*K)]
    DENSITY: float = 7.85e-6                # rho: density               [kg/mm^3]

    # --- Environment --------------------------------------------------------
    AMBIENT_TEMPERATURE_C: float = 20.0     # T0 : ambient/preheat temp       [degC]

    # --- t8/5 reference temperatures ----------------------------------------
    T_UPPER_C: float = 800.0                # Upper bound of cooling window   [degC]
    T_LOWER_C: float = 500.0                # Lower bound of cooling window   [degC]

    # --- AWS D1.1 process window (1.2 mm wire) ------------------------------
    # These are the "known-good" operating limits. Empirical rows that violate
    # them are NOT rejected (the dataset deliberately contains defects) — they
    # are merely flagged as non-compliant.
    V_MIN: float = 24.0        # Voltage lower bound         [V]
    V_MAX: float = 30.0        # Voltage upper bound         [V]
    I_MIN: float = 200.0       # Amperage lower bound        [A]
    I_MAX: float = 280.0       # Amperage upper bound        [A]
    V_SPEED_MIN: float = 300.0  # Travel speed lower bound   [mm/min]
    V_SPEED_MAX: float = 600.0  # Travel speed upper bound   [mm/min]

    # --- Conversion helpers -------------------------------------------------
    SECONDS_PER_MINUTE: float = 60.0


# Single shared, ready-to-import instance. Import this in ml_pipeline.py:
#     from physics_engine import CONFIG, calculate_heat_input, ...
CONFIG = WeldConfig()


# =============================================================================
# 2. HEAT INPUT CALCULATION
# =============================================================================

def calculate_heat_input(V, I, v_mm_min, config: WeldConfig = CONFIG):
    r"""Compute the **net linear heat input** :math:`Q_{linear}`.

    Physical model
    --------------
    .. math::

        Q_{linear} = \frac{\eta \cdot V \cdot I}{v_{mm/sec}}

    where the arc power :math:`V \cdot I` (in watts, i.e. joules/second) is
    scaled by the process efficiency :math:`\eta` and divided by the travel
    speed to give energy deposited per unit length of weld.

    Unit analysis
    -------------
    ``V`` [Volts] * ``I`` [Amps]            -> [W] = [J/s]   (arc power)
    ``eta`` [-]                             -> dimensionless
    divided by ``v`` [mm/s]                 -> [J/s] / [mm/s] = [J/mm]

    **Result is returned in Joules / millimetre (J/mm).**

    Note
    ----
    The travel speed is supplied in **mm/min** (matching the dataset column)
    and is converted to **mm/sec** *inside* this function so that callers never
    have to remember the conversion.

    Parameters
    ----------
    V : float | array-like
        Arc voltage [Volts].
    I : float | array-like
        Welding current [Amps].
    v_mm_min : float | array-like
        Travel speed [mm/min].
    config : WeldConfig, optional
        Process constants (defaults to the module-level ``CONFIG``).

    Returns
    -------
    float | array-like
        Net linear heat input :math:`Q_{linear}` [J/mm]. Same shape/type as
        the array-like inputs (scalar in -> scalar out).
    """
    # Convert travel speed mm/min -> mm/sec (explicit, visible unit conversion).
    v_mm_sec = v_mm_min / config.SECONDS_PER_MINUTE

    # Q = eta * (arc power) / (travel speed).  Element-wise: vectorises cleanly.
    q_linear_j_per_mm = (config.ETA * V * I) / v_mm_sec

    return q_linear_j_per_mm


# =============================================================================
# 3. COOLING TIME  t(8/5)  CALCULATION
# =============================================================================

def calculate_t85(V, I, v_mm_min, config: WeldConfig = CONFIG):
    r"""Compute the cooling time :math:`t_{8/5}` (800 degC -> 500 degC).

    The :math:`t_{8/5}` window is the metallurgically critical interval that
    governs the phase transformation (and therefore the hardness/toughness) of
    the heat-affected zone in carbon steels. This uses the standard analytical
    **3-D Rosenthal / Rykalin** solution valid for *thick* plates, i.e. where
    heat flows in three dimensions away from a moving point source.

    Physical model
    --------------
    .. math::

        t_{8/5} = \frac{Q_{linear}}{2\pi k}
                  \left( \frac{1}{500 - T_0} - \frac{1}{800 - T_0} \right)

    Unit analysis
    -------------
    ``Q_linear``            -> [J/mm]
    ``k``                   -> [W/(mm*K)] = [J/(s*mm*K)]
    ``Q_linear / (2*pi*k)`` -> [J/mm] / [J/(s*mm*K)] = [s*K]
    ``(1/dT_low - 1/dT_up)``-> [1/K]
    product                 -> [s*K] * [1/K] = [s]

    **Result is returned in seconds (s).**

    Parameters
    ----------
    V, I, v_mm_min : float | array-like
        Voltage [V], current [A] and travel speed [mm/min].
    config : WeldConfig, optional
        Process constants (defaults to ``CONFIG``).

    Returns
    -------
    float | array-like
        Cooling time :math:`t_{8/5}` [seconds]. Scalar in -> scalar out;
        Series in -> Series out.
    """
    # Reuse the validated heat-input model so the two functions can never drift
    # out of sync (single source of truth for Q_linear).
    q_linear_j_per_mm = calculate_heat_input(V, I, v_mm_min, config=config)

    # 2 * pi * k  ->  [J/(s*mm*K)]
    denominator = 2.0 * np.pi * config.THERMAL_CONDUCTIVITY

    # Temperature-difference term  (1/(T_low - T0) - 1/(T_upper - T0))  -> [1/K]
    delta_lower = config.T_LOWER_C - config.AMBIENT_TEMPERATURE_C   # 500 - T0
    delta_upper = config.T_UPPER_C - config.AMBIENT_TEMPERATURE_C   # 800 - T0
    temperature_term = (1.0 / delta_lower) - (1.0 / delta_upper)

    # t8/5 = Q/(2*pi*k) * temperature_term  ->  [s]
    t85_seconds = (q_linear_j_per_mm / denominator) * temperature_term

    return t85_seconds


# =============================================================================
# 4. AWS D1.1 CODE-CONSTRAINT VALIDATION
# =============================================================================

def validate_aws_boundaries(V, I, v_mm_min, config: WeldConfig = CONFIG,
                            warn: bool = False):
    r"""Flag whether inputs fall inside the AWS D1.1 process window (1.2 mm wire).

    Constraints checked (inclusive bounds):

    ==================  ===============  ===============
    Parameter           Lower            Upper
    ==================  ===============  ===============
    Voltage      (V)    24 V             30 V
    Amperage     (I)    200 A            280 A
    Travel speed (v)    300 mm/min       600 mm/min
    ==================  ===============  ===============

    Important
    ---------
    This is a **non-blocking** check. Because the training dataset intentionally
    contains out-of-window parameters (to teach the model what defects look
    like), violating a limit does **not** raise an error or stop execution — the
    row is simply flagged ``False`` in the returned boolean.

    The comparison chain uses bitwise ``&`` (with parentheses) rather than the
    Python keyword ``and`` specifically so it vectorises correctly over
    ``pandas.Series`` / ``numpy`` arrays as well as scalars.

    Parameters
    ----------
    V, I, v_mm_min : float | array-like
        Voltage [V], current [A], travel speed [mm/min].
    config : WeldConfig, optional
        Process constants / limits (defaults to ``CONFIG``).
    warn : bool, optional
        If ``True`` and a **scalar** non-compliant input is supplied, emit a
        ``UserWarning`` describing the violation. Suppressed for array inputs to
        avoid flooding the console when validating a whole DataFrame column.

    Returns
    -------
    bool | array-like of bool
        ``is_compliant`` — ``True`` when *all* three parameters are within
        their AWS bounds. Suitable for direct assignment to a DataFrame column::

            df["is_compliant"] = validate_aws_boundaries(df["V"], df["I"], df["v"])
    """
    # Per-parameter, element-wise range checks.
    v_ok = (V >= config.V_MIN) & (V <= config.V_MAX)
    i_ok = (I >= config.I_MIN) & (I <= config.I_MAX)
    speed_ok = (v_mm_min >= config.V_SPEED_MIN) & (v_mm_min <= config.V_SPEED_MAX)

    is_compliant = v_ok & i_ok & speed_ok

    # Optional human-friendly warning, only meaningful for a single scalar row.
    if warn and np.isscalar(V) and np.isscalar(I) and np.isscalar(v_mm_min):
        if not bool(is_compliant):
            reasons = []
            if not bool(v_ok):
                reasons.append(f"V={V}V outside [{config.V_MIN}, {config.V_MAX}]V")
            if not bool(i_ok):
                reasons.append(f"I={I}A outside [{config.I_MIN}, {config.I_MAX}]A")
            if not bool(speed_ok):
                reasons.append(
                    f"v={v_mm_min}mm/min outside "
                    f"[{config.V_SPEED_MIN}, {config.V_SPEED_MAX}]mm/min"
                )
            warnings.warn(
                "AWS D1.1 non-compliant parameters: " + "; ".join(reasons),
                UserWarning,
                stacklevel=2,
            )

    # Cast scalar numpy bool -> native Python bool for a clean scalar return.
    if np.isscalar(V) and np.isscalar(I) and np.isscalar(v_mm_min):
        return bool(is_compliant)
    return is_compliant


# =============================================================================
# 5. SELF-TEST / SANITY DEMO
# =============================================================================
# This runs ONLY when the file is executed directly (``python physics_engine.py``)
# and never on import. It is a lightweight physics sanity check — NOT the ML
# pipeline, which lives in a separate file per the project plan.
# =============================================================================

if __name__ == "__main__":
    # A representative "Pass" row from the empirical dataset (Run ID 7):
    #   I = 185 A, V = 21.5 V, v = 85 mm/min  ->  Q ~ 2.81 kJ/mm in the CSV.
    demo_V, demo_I, demo_v = 21.5, 185.0, 85.0

    q = calculate_heat_input(demo_V, demo_I, demo_v)
    t85 = calculate_t85(demo_V, demo_I, demo_v)
    compliant = validate_aws_boundaries(demo_V, demo_I, demo_v, warn=True)

    print("physics_engine.py self-test")
    print("-" * 40)
    print(f"Material         : {CONFIG.MATERIAL} ({CONFIG.PLATE_THICKNESS_MM} mm)")
    print(f"Inputs           : V={demo_V} V, I={demo_I} A, v={demo_v} mm/min")
    print(f"Q_linear         : {q:,.1f} J/mm  ({q / 1000.0:.2f} kJ/mm)")
    print(f"t(8/5) cooling   : {t85:.2f} s")
    print(f"AWS D1.1 compliant: {compliant}")
