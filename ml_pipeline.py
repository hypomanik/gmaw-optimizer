"""
ml_pipeline.py
==============

Physics-Informed Machine-Learning Pipeline for GMAW Weld-Quality Prediction
---------------------------------------------------------------------------

Phase 2 - Task 2.2

The machine-learning half of the tool. It sits on top of ``physics_engine.py``
(Task 2.1) and implements the project's core thesis: *balance metallurgical
physics with machine learning*.

Because the empirical dataset is tiny (~20 rows), the pipeline uses **Gaussian
data augmentation** to synthesise a physically-plausible training set around
each measured operating point, derives physics features for every row, and then
benchmarks three classifiers (Logistic Regression, Random Forest, XGBoost).

Pipeline stages
---------------
1. **Load**      Read ``gmaw_weld_data.csv`` and normalise the headers.
2. **Label**     Parse the free-text outcome into a binary target (Pass/Defect).
3. **Augment**   ``augment_data`` — inflate the rows with relative Gaussian
                 noise on V/I/v (each synthetic row keeps its parent's label).
4. **Physics**   ``engineer_physics_features`` — add ``Heat_Input_Q`` and
                 ``t_8_5_cooling_time`` (plus AWS compliance) via physics_engine.
5. **Train**     ``train_models`` — fit LogReg / RF / XGBoost and report
                 Accuracy, Precision, Recall, F1.
6. **Persist**   Save the enriched dataset, the best model, and plots.
7. **Serve**     ``predict_weld`` scores new parameter sets (ML + physics).

Public functions used by the Phase-2 validation suite (``test_phase2.py``):
    augment_data(df, ...)              -> larger DataFrame
    engineer_physics_features(df)      -> df + Heat_Input_Q + t_8_5_cooling_time
    train_models(df, ...)              -> {"metrics": {...}, "models": {...}, ...}

Run directly:  ``py ml_pipeline.py``
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
import joblib

# The physics backbone from Task 2.1 — the ONLY coupling between the modules.
from physics_engine import (
    CONFIG,
    calculate_heat_input,
    calculate_t85,
    validate_aws_boundaries,
)


# =============================================================================
# 0. PIPELINE CONFIGURATION
# =============================================================================

_HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(_HERE, "gmaw_weld_data.csv")
ENRICHED_CSV = os.path.join(_HERE, "gmaw_weld_enriched.csv")
MODEL_PATH = os.path.join(_HERE, "gmaw_quality_model.joblib")
PLOTS_DIR = os.path.join(_HERE, "artifacts")

RANDOM_STATE = 42

# Canonical raw process columns (the ones physically perturbed by augmentation).
PROCESS_COLUMNS = ["Voltage_V", "Current_A", "TravelSpeed_mm_min"]

# Physics-derived feature column NAMES (exact names expected downstream & by the
# validation suite).
HEAT_INPUT_COL = "Heat_Input_Q"          # net linear heat input   [J/mm]
COOLING_TIME_COL = "t_8_5_cooling_time"  # t(8/5) cooling time     [s]

# Feature vector handed to every classifier. Fixed order, reused everywhere.
FEATURE_COLUMNS = [
    "Current_A",
    "Voltage_V",
    "TravelSpeed_mm_min",
    HEAT_INPUT_COL,
    COOLING_TIME_COL,
]

TARGET_COLUMN = "is_defect"   # 1 = defective weld, 0 = acceptable ("Pass")

# --- Augmentation defaults ---------------------------------------------------
DEFAULT_TARGET_ROWS = 800     # floor for the augmented training-set size
DEFAULT_NOISE_PCT = 0.03      # relative Gaussian noise (3 % of each value)


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def _find_column(columns, *keywords):
    """Return the first column whose lower-cased name contains all keywords."""
    for col in columns:
        low = col.lower()
        if all(kw in low for kw in keywords):
            return col
    raise KeyError(f"No column matching keywords {keywords} in {list(columns)}")


def load_data(path: str = INPUT_CSV) -> pd.DataFrame:
    """Load the raw empirical CSV and normalise it to clean, typed columns."""
    raw = pd.read_csv(path)

    col_run = _find_column(raw.columns, "run")
    col_i = _find_column(raw.columns, "current")
    col_v = _find_column(raw.columns, "voltage")
    col_speed = _find_column(raw.columns, "travel", "speed")
    col_q = _find_column(raw.columns, "heat", "input")
    col_out = _find_column(raw.columns, "classification")

    df = pd.DataFrame({
        "RunID": raw[col_run].astype(int),
        "Current_A": raw[col_i].astype(float),
        "Voltage_V": raw[col_v].astype(float),
        "TravelSpeed_mm_min": raw[col_speed].astype(float),
        "Q_csv_kJ_per_mm": raw[col_q].astype(float),   # supplied gross Q (ref.)
        "Outcome_text": raw[col_out].astype(str),
    })
    return df


# =============================================================================
# 2. LABEL ENGINEERING  (free text -> supervised target)
# =============================================================================

def engineer_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the free-text outcome into a binary target and defect category.

    * ``is_defect`` = 0 when the text starts with "Pass", else 1.
    * ``quality``   = "Pass" / "Defect".
    * ``defect_type`` = phrase before the first ':' (trailing citation digits
      stripped); "Pass" for acceptable welds.
    """
    out = df.copy()
    text = out["Outcome_text"].astype(str).str.strip()

    is_pass = text.str.lower().str.startswith("pass")
    out["is_defect"] = (~is_pass).astype(int)
    out["quality"] = np.where(is_pass, "Pass", "Defect")

    category = text.str.split(":").str[0].str.strip()
    category = category.str.replace(r"\d+$", "", regex=True).str.strip()
    out["defect_type"] = np.where(is_pass, "Pass", category)
    return out


# =============================================================================
# 3. DATA AUGMENTATION  (Gaussian noise -> synthetic training set)
# =============================================================================

def augment_data(df: pd.DataFrame,
                 target_rows: int = DEFAULT_TARGET_ROWS,
                 noise_pct: float = DEFAULT_NOISE_PCT,
                 random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Inflate a small DataFrame with physically-plausible synthetic rows.

    For every measured operating point we draw ``reps`` neighbours by adding
    **relative Gaussian noise** to the three process parameters
    (V, I, travel speed). The synthetic weld inherits its parent's quality
    label — a small perturbation of a "Pass" (or defect) is assumed to remain
    the same class. This is the standard jitter-augmentation technique for
    scarce tabular/industrial data.

    The original (noise-free) rows are always retained so the real measurements
    remain in the training set.

    Parameters
    ----------
    df : DataFrame
        Must contain the ``PROCESS_COLUMNS``. Any label/text columns are carried
        through unchanged; numeric noise is applied ONLY to the process columns.
    target_rows : int
        Lower bound on the number of rows returned.
    noise_pct : float
        Std-dev of the Gaussian noise as a fraction of each value (e.g. 0.03).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    DataFrame
        >= ``target_rows`` rows, with added ``origin_id`` (parent row index) and
        ``is_synthetic`` (bool) columns.
    """
    missing = [c for c in PROCESS_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"augment_data requires columns {PROCESS_COLUMNS}; "
                       f"missing {missing}")

    rng = np.random.default_rng(random_state)
    n = len(df)
    base = df.reset_index(drop=True)

    # Number of NOISY copies needed on top of the retained originals.
    reps = max(1, int(np.ceil((target_rows - n) / n)))

    # Physical floors so noise can never produce non-physical (<=0) parameters.
    floors = {"Voltage_V": 1.0, "Current_A": 1.0, "TravelSpeed_mm_min": 1.0}

    # Copy 0 = the pristine originals.
    originals = base.copy()
    originals["origin_id"] = originals.index
    originals["is_synthetic"] = False
    frames = [originals]

    # Copies 1..reps = jittered synthetics.
    for _ in range(reps):
        noisy = base.copy()
        for col in PROCESS_COLUMNS:
            vals = base[col].to_numpy(dtype=float)
            noise = rng.normal(0.0, noise_pct * np.abs(vals))
            noisy[col] = np.clip(vals + noise, a_min=floors[col], a_max=None)
        noisy["origin_id"] = base.index
        noisy["is_synthetic"] = True
        frames.append(noisy)

    augmented = pd.concat(frames, ignore_index=True)
    return augmented


# =============================================================================
# 4. PHYSICS FEATURE ENGINEERING  (bridge to physics_engine.py)
# =============================================================================

def engineer_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-derived columns by streaming V/I/v through physics_engine.

    Adds (exact names):
        Heat_Input_Q        : net linear heat input           [J/mm]
        t_8_5_cooling_time  : t(8/5) cooling time             [s]
        Heat_Input_Q_kJ     : same heat input in kJ/mm (readability)
        is_compliant        : AWS D1.1 window flag            [bool]
    """
    out = df.copy()
    V = out["Voltage_V"]
    I = out["Current_A"]
    v = out["TravelSpeed_mm_min"]

    out[HEAT_INPUT_COL] = calculate_heat_input(V, I, v)           # J/mm
    out["Heat_Input_Q_kJ"] = out[HEAT_INPUT_COL] / 1000.0         # kJ/mm
    out[COOLING_TIME_COL] = calculate_t85(V, I, v)                # s
    out["is_compliant"] = validate_aws_boundaries(V, I, v)        # bool
    return out


# =============================================================================
# 5. MODELS
# =============================================================================

def build_models() -> dict:
    """Return the three benchmark classifiers, freshly constructed.

    Logistic Regression is wrapped with a StandardScaler (it is scale-sensitive);
    the tree ensembles are not. All share the fixed random seed.
    """
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ])

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )

    xgb = XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=RANDOM_STATE, verbosity=0, n_jobs=-1,
    )

    return {"Logistic Regression": logreg, "Random Forest": rf, "XGBoost": xgb}


def _split_indices(X, y, groups):
    """Choose a train/test split.

    Preference: a **grouped** split by ``origin_id`` so synthetic siblings never
    straddle the train/test boundary (which would leak and inflate scores). That
    is only safe when every class has >= 2 distinct groups; otherwise we fall
    back to a plain stratified split (guarantees both classes appear in train).
    """
    if groups is not None:
        classes = np.unique(y)
        groups_arr = np.asarray(groups)
        enough = all(
            pd.Series(groups_arr[np.asarray(y) == c]).nunique() >= 2
            for c in classes
        )
        if enough:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25,
                                    random_state=RANDOM_STATE)
            return next(gss.split(X, y, groups_arr)), "grouped (leakage-safe)"

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.25, stratify=y,
                              random_state=RANDOM_STATE)
    return (tr, te), "stratified"


def train_models(df: pd.DataFrame,
                 feature_columns=None,
                 target: str = TARGET_COLUMN) -> dict:
    """Train LogReg, Random Forest and XGBoost; report standard metrics.

    Returns a dict with:
        "metrics"      : {model_name: {accuracy, precision, recall, f1}}
        "models"       : {model_name: fitted estimator}
        "best_model_name", "best_model"
        "split_strategy", "n_train", "n_test", "confusion" (best model)
    """
    feature_columns = feature_columns or FEATURE_COLUMNS

    missing = [c for c in feature_columns + [target] if c not in df.columns]
    if missing:
        raise KeyError(f"train_models missing required columns: {missing}")

    X = df[feature_columns].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=int)
    groups = df["origin_id"].to_numpy() if "origin_id" in df.columns else None

    (train_idx, test_idx), strategy = _split_indices(X, y, groups)
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    # Class balance for XGBoost (it has no ``class_weight``; the equivalent knob
    # is ``scale_pos_weight`` = n_negative / n_positive on the TRAIN fold).
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    metrics, models = {}, {}
    for name, model in build_models().items():
        if name == "XGBoost":
            model.set_params(scale_pos_weight=scale_pos_weight)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_te, y_pred)),
            "precision": float(precision_score(y_te, y_pred, zero_division=0)),
            "recall": float(recall_score(y_te, y_pred, zero_division=0)),
            "f1": float(f1_score(y_te, y_pred, zero_division=0)),
        }
        models[name] = model

    best_name = max(metrics, key=lambda k: metrics[k]["f1"])
    best_model = models[best_name]

    return {
        "metrics": metrics,
        "models": models,
        "best_model_name": best_name,
        "best_model": best_model,
        "split_strategy": strategy,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "feature_columns": feature_columns,
        "confusion": confusion_matrix(y_te, best_model.predict(X_te)),
    }


# =============================================================================
# 6. PERSISTENCE
# =============================================================================

def save_artifacts(enriched: pd.DataFrame, train_result: dict) -> None:
    """Persist enriched dataset, the best model, and diagnostic plots."""
    enriched.to_csv(ENRICHED_CSV, index=False)

    joblib.dump(
        {
            "model": train_result["best_model"],
            "model_name": train_result["best_model_name"],
            "features": train_result["feature_columns"],
        },
        MODEL_PATH,
    )
    _try_save_plots(train_result)


def _try_save_plots(train_result: dict) -> None:
    """Best-effort confusion-matrix + feature-importance plots (never fatal)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"Skipping plots (matplotlib unavailable): {exc}")
        return

    os.makedirs(PLOTS_DIR, exist_ok=True)

    cm = train_result["confusion"]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pass", "Defect"])
    ax.set_yticks([0, 1], labels=["Pass", "Defect"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix ({train_result['best_model_name']})")
    for (r, c), val in np.ndenumerate(cm):
        ax.text(c, r, int(val), ha="center", va="center",
                color="white" if val > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=130)
    plt.close(fig)

    # Feature importance from the Random Forest (always trained).
    rf = train_result["models"].get("Random Forest")
    if rf is not None and hasattr(rf, "feature_importances_"):
        fi = pd.Series(rf.feature_importances_,
                       index=train_result["feature_columns"]).sort_values()
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.barh(fi.index, fi.values, color="#c2410c")
        ax.set_xlabel("Importance")
        ax.set_title("Physics-Informed Feature Importance (RF)")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=130)
        plt.close(fig)


# =============================================================================
# 7. INFERENCE
# =============================================================================

def predict_weld(V: float, I: float, v_mm_min: float, model=None,
                 model_name: str = None) -> dict:
    """Predict weld quality for a single new parameter set (ML + physics)."""
    if model is None:
        bundle = joblib.load(MODEL_PATH)
        model = bundle["model"]
        features = bundle["features"]
        model_name = bundle.get("model_name", "model")
    else:
        features = FEATURE_COLUMNS

    q = float(calculate_heat_input(V, I, v_mm_min))
    t85 = float(calculate_t85(V, I, v_mm_min))
    compliant = bool(validate_aws_boundaries(V, I, v_mm_min))

    row = {
        "Current_A": I,
        "Voltage_V": V,
        "TravelSpeed_mm_min": v_mm_min,
        HEAT_INPUT_COL: q,
        COOLING_TIME_COL: t85,
    }
    X = np.array([[row[f] for f in features]], dtype=float)

    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][list(model.classes_).index(1)])

    return {
        "inputs": {"V": V, "I": I, "v_mm_min": v_mm_min},
        "model": model_name,
        "prediction": "Defect" if pred == 1 else "Pass",
        "defect_probability": proba,
        "is_compliant": compliant,
        "physics": {
            "Heat_Input_Q_J_per_mm": q,
            "Heat_Input_Q_kJ_per_mm": q / 1000.0,
            "t_8_5_cooling_time_s": t85,
        },
    }


# =============================================================================
# 8. ORCHESTRATION
# =============================================================================

def run_pipeline(verbose: bool = True) -> dict:
    """Execute the full pipeline end-to-end and return a results bundle."""
    df = load_data(INPUT_CSV)
    df = engineer_labels(df)

    # Enriched view of the ORIGINAL measurements (for the CSV + console preview).
    enriched_original = engineer_physics_features(df)

    # Training set: augment the labelled originals, then derive physics features.
    augmented = augment_data(df)
    augmented = engineer_physics_features(augmented)

    result = train_models(augmented)
    save_artifacts(enriched_original, result)

    if verbose:
        _print_report(df, augmented, result)

    return {"data": enriched_original, "augmented": augmented, **result}


def _print_report(original: pd.DataFrame, augmented: pd.DataFrame,
                  result: dict) -> None:
    line = "=" * 70
    print(line)
    print("GMAW PHYSICS-INFORMED WELD-QUALITY PIPELINE  (Phase 2 / Task 2.2)")
    print(line)
    print(f"Material          : {CONFIG.MATERIAL}, {CONFIG.PLATE_THICKNESS_MM} mm plate")
    print(f"Empirical rows    : {len(original)}  "
          f"({int((original.is_defect == 0).sum())} Pass / "
          f"{int((original.is_defect == 1).sum())} Defect)")
    print(f"Augmented rows    : {len(augmented)}  "
          f"(Gaussian noise = {DEFAULT_NOISE_PCT:.0%})")
    print(f"Features          : {', '.join(FEATURE_COLUMNS)}")
    print(f"Split strategy    : {result['split_strategy']}  "
          f"(train={result['n_train']}, test={result['n_test']})")
    print()

    print("Model benchmark (held-out test set):")
    header = f"  {'Model':<20}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, m in result["metrics"].items():
        marker = "  <-- best" if name == result["best_model_name"] else ""
        print(f"  {name:<20}{m['accuracy']:>10.2%}{m['precision']:>11.2%}"
              f"{m['recall']:>9.2%}{m['f1']:>8.3f}{marker}")
    print()
    print(f"Best model        : {result['best_model_name']}")
    print(f"Confusion (best)  : rows=actual, cols=pred [Pass, Defect]")
    print("  " + str(result["confusion"]).replace("\n", "\n  "))
    print()
    print("Artifacts written:")
    print(f"  - Enriched dataset : {ENRICHED_CSV}")
    print(f"  - Best model       : {MODEL_PATH}")
    print(f"  - Diagnostic plots : {PLOTS_DIR}\\")
    print(line)


# =============================================================================
# 9. ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    result = run_pipeline(verbose=True)
    best = result["best_model"]

    print("\nLive inference demo (predict_weld, using best model):")
    # Physically-grounded demo points (Q in kJ/mm noted for context):
    #   * (27,250,150) -> Q~2.16 : inside the empirical Pass band -> expect Pass
    #   * (23,200, 70) -> Q~3.15 : matches Run 4 burn-through defect
    #   * (20,170,100) -> Q~1.63 : matches Run 1 lack-of-fusion defect
    demo_params = [
        (27.0, 250.0, 150.0, "inside empirical Pass envelope -> expect Pass"),
        (23.0, 200.0, 70.0, "high heat + slow -> burn-through (cf. Run 4)"),
        (20.0, 170.0, 100.0, "low heat + fast -> lack-of-fusion (cf. Run 1)"),
    ]
    for V, I, v, note in demo_params:
        r = predict_weld(V, I, v, model=best, model_name=result["best_model_name"])
        print(f"  V={V:>5}  I={I:>6}  v={v:>6}  |  {r['prediction']:>6}  "
              f"P(defect)={r['defect_probability']:.2f}  "
              f"Q={r['physics']['Heat_Input_Q_kJ_per_mm']:.2f}kJ/mm  "
              f"t8/5={r['physics']['t_8_5_cooling_time_s']:.1f}s   ({note})")
