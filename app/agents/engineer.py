import gc
import ctypes
import os
import shutil
import pandas as pd
import numpy as np
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from typing import List, Dict, Any
from app.agents.state import AgentState

FLAML_TEMP_DIR = "/tmp/flaml_automl_cache"


def _force_garbage_collection():
    """
    Two-layer memory reclamation — Python layer + C heap layer.

    WHY gc.collect() ALONE IS NOT ENOUGH:
    FLAML uses LightGBM, XGBoost, CatBoost — all C/C++ extensions.
    When gc.collect() runs, Python frees its high-level objects, but
    the C-level heap memory stays allocated to the Python process.
    glibc's malloc holds onto it speculatively for future allocations.

    On an 8GB machine this means Ollama (1.1GB) tries to load while
    FLAML's C heap (~1-2GB) is still occupying RAM → swap → truncation.

    FIX: After gc.collect(), call malloc_trim(0) via ctypes.
    malloc_trim forces glibc to immediately return all free C-heap
    pages back to the OS — instant reclaim, no waiting.
    Linux only — silently skipped on other platforms.
    """
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass  # Non-Linux platform — gc.collect() still ran


# 3-fold CV is the sweet spot for 8GB RAM:
# 5-fold is more accurate but uses more memory
# 2-fold is faster but scores are noisier
CV_FOLDS = 3
N_JOBS   = 2

# =============================================================================
# FLAML-SUPPORTED METRICS (must stay in sync with orchestrator.py)
# =============================================================================
# FIX 1: Centralized metric sets — single source of truth.
# ROOT CAUSE: Score formula in _build_leaderboard applied 1.0 - val_loss
# universally, which is only valid for classification. For regression metrics
# like rmse, val_loss IS the score — subtracting from 1.0 produced -1511.95%.

REGRESSION_METRICS     = {"rmse", "mae", "mse", "r2", "mape"}
CLASSIFICATION_METRICS = {"roc_auc", "accuracy", "f1", "log_loss"}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _clean_temp_dir():
    if os.path.exists(FLAML_TEMP_DIR):
        shutil.rmtree(FLAML_TEMP_DIR)
    os.makedirs(FLAML_TEMP_DIR, exist_ok=True)


def _load_and_prepare_data(
    file_path: str,
    target_column: str,
    excluded_columns: List[str],
) -> tuple:
    df = pd.read_csv(file_path)

    # Drop columns the Auditor flagged — errors="ignore" prevents crash
    # if a column was already absent from a prior loop
    cols_to_drop = [c for c in excluded_columns if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    X = df.drop(columns=[target_column])
    y = df[target_column]
    feature_names = X.columns.tolist()

    # Stratified split for classification (preserves class ratio)
    # Regular split for regression (stratify doesn't apply to continuous y)
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y,
        )
    except ValueError:
        # stratify fails if any class has < 2 samples
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42,
        )

    return X_train, X_val, y_train, y_val, feature_names


def _encode_target_if_needed(y_train, y_val, task_type: str):
    if task_type == "classification" and y_train.dtype == object:
        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)
        y_val_enc   = le.transform(y_val)
        return y_train_enc, y_val_enc, le
    return y_train, y_val, None


def _run_flaml(
    X_train, y_train,
    task_type: str,
    metric: str,
    time_limit: int,
) -> AutoML:
    automl = AutoML()
    automl.fit(
        X_train=X_train,
        y_train=y_train,
        task=task_type,
        metric=metric,
        time_budget=time_limit,
        n_jobs=N_JOBS,
        verbose=0,
        eval_method="cv",
        n_splits=CV_FOLDS,
        seed=42,
        ensemble=False,   # prevents memory spike at end of training
    )
    return automl


# =============================================================================
# LEADERBOARD BUILDER
# =============================================================================
# FIX 2: Score formula is now task_type-aware.
# ROOT CAUSE: The old formula `round(1.0 - val_loss, 4)` was hardcoded
# for classification where val_loss ≈ 0 and score ≈ 1.0. For regression,
# val_loss IS the rmse/mae — subtracting from 1.0 gives nonsense like
# -1511.95% because rmse=16.1195 → 1.0 - 16.1195 = -15.1195.
#
# FIX 3: None guard added before accessing automl.best_result.
# ROOT CAUSE: When every FLAML trial failed (e.g., wrong metric for
# multiclass), best_result was None, causing AttributeError on .get().

MODEL_NAME_MAP = {
    "lgbm":           "LightGBM",
    "xgb_limitdepth": "XGBoost (depth-limited)",
    "xgboost":        "XGBoost",
    "rf":             "RandomForest",
    "extra_tree":     "ExtraTrees",
    "lrl1":           "LogisticRegression (L1)",
    "lrl2":           "LogisticRegression (L2)",
    "kneighbor":      "KNeighbors",
    "catboost":       "CatBoost",
    "svc":            "SVC",
    "sgd":            "SGDClassifier",
    "xgb_reg":        "XGBoost Regressor",
    "rf_reg":         "RandomForest Regressor",
    "extra_tree_reg": "ExtraTrees Regressor",
    "lgbm_reg":       "LightGBM Regressor",
}


def _score_from_val_loss(val_loss: float, metric: str) -> float:
    """
    Convert FLAML's internal val_loss to a human-readable score.

    FLAML always minimizes val_loss internally:
    - For classification: val_loss = 1 - metric_score
      → score = 1.0 - val_loss (e.g., roc_auc=0.87 → val_loss=0.13)
    - For regression: val_loss = raw metric value (rmse, mae, etc.)
      → score = val_loss directly (lower is better, display as-is)
    - Exception: r2 is already a 0-1 score but FLAML stores 1 - r2
      → score = 1.0 - val_loss
    """
    if metric in REGRESSION_METRICS:
        if metric == "r2":
            # r2 is stored as 1 - r2 internally
            return round(1.0 - float(val_loss), 4)
        else:
            # rmse, mae, mse, mape — lower is better, show raw
            return round(float(val_loss), 4)
    else:
        # classification — convert loss → score
        return round(1.0 - float(val_loss), 4)


def _build_leaderboard(
    automl: AutoML,
    metric: str,
) -> List[Dict[str, Any]]:
    """
    Build ranked leaderboard from FLAML trial history.

    Takes metric as parameter to apply correct score formula.
    """
    leaderboard = []

    # FIX 3: Guard against None best_result before any access
    if automl.best_result is None:
        print("[Engineer] WARNING: FLAML best_result is None — "
              "all trials failed. Check metric/task_type compatibility.")
        return [{
            "model":           "TrainingFailed",
            "score_raw":       None,
            "score_display":   "N/A",
            "training_time_s": 0.0,
        }]

    try:
        if hasattr(automl, '_trials') and automl._trials:
            trials_sorted = sorted(
                automl._trials,
                key=lambda t: t.get("val_loss", float("inf"))
            )

            seen_models = set()
            for trial in trials_sorted:
                learner  = trial.get("learner", "unknown")
                if learner in seen_models:
                    continue
                seen_models.add(learner)

                val_loss = trial.get("val_loss", 0.0)

                # FIX 2: Use metric-aware score conversion
                score = _score_from_val_loss(val_loss, metric)

                leaderboard.append({
                    "model":           MODEL_NAME_MAP.get(learner, learner),
                    "score_raw":       round(float(val_loss), 4),
                    "score_display":   score,
                    "training_time_s": round(trial.get("wall_clock_time", 0.0), 1),
                })

                if len(leaderboard) >= 8:
                    break

    except Exception:
        pass

    # Fallback: trial history unavailable — use best result only
    if not leaderboard:
        val_loss = automl.best_result.get("val_loss", 0.0)
        score    = _score_from_val_loss(val_loss, metric)
        leaderboard.append({
            "model":           MODEL_NAME_MAP.get(
                                   str(automl.best_estimator),
                                   str(automl.best_estimator)
                               ),
            "score_raw":       round(float(val_loss), 4),
            "score_display":   score,
            "training_time_s": 0.0,
        })

    return leaderboard


# =============================================================================
# FEATURE IMPORTANCE EXTRACTOR
# =============================================================================

def _extract_feature_importance(
    automl: AutoML,
    feature_names: List[str],
) -> Dict[str, float]:
    importance_dict = {}

    try:
        importances = automl.feature_importances_
        if importances is not None and len(importances) == len(feature_names):
            total = sum(importances) or 1.0
            importance_dict = {
                col: round(float(imp) / total, 4)
                for col, imp in zip(feature_names, importances)
            }
    except (AttributeError, TypeError):
        try:
            model = automl.model.estimator
            if hasattr(model, 'coef_'):
                coefs = np.abs(model.coef_).flatten()
                if len(coefs) == len(feature_names):
                    total = sum(coefs) or 1.0
                    importance_dict = {
                        col: round(float(c) / total, 4)
                        for col, c in zip(feature_names, coefs)
                    }
        except Exception:
            pass

    if not importance_dict:
        weight = round(1.0 / len(feature_names), 4) if feature_names else 0.0
        importance_dict = {col: weight for col in feature_names}

    return importance_dict


# =============================================================================
# BEST SCORE EXTRACTOR
# =============================================================================
# FIX 4: _compute_best_score is now the single place that applies the
# metric-aware formula. Both leaderboard and best_model_score use it.

def _compute_best_score(automl: AutoML, metric: str) -> float:
    """
    Extract the best score from FLAML, applying correct formula per metric.
    Returns 0.0 if best_result is None (guard against training failure).
    """
    # FIX 4: None guard — don't crash if all FLAML trials failed
    if automl.best_result is None:
        return 0.0

    val_loss = automl.best_result.get("val_loss", 0.0)
    return _score_from_val_loss(val_loss, metric)


# =============================================================================
# THE ENGINEER NODE
# =============================================================================
# FIX 5: Memory cleanup added after extracting all needed values from automl.
# ROOT CAUSE: The automl object held all trained models, trial history, and
# preprocessed data in memory. After engineer_node returned, FLAML's memory
# (~1-2GB) wasn't released before the auditor called Ollama (~1.1GB),
# causing RAM contention that truncated LLM responses to 0 chars.
#
# Solution: Explicitly delete automl and call gc.collect() after extracting
# leaderboard, feature_importance, best_score, and best_model_name.
# This frees FLAML's memory before the auditor's LLM call.

def engineer_node(state: AgentState) -> AgentState:
    retry = state.get("retry_count", 0)
    print(f"\n[Engineer] Starting training run #{retry + 1}")
    print(f"[Engineer] Target: {state['target_column']} | "
          f"Metric: {state['metric']} | Time: {state['time_limit']}s")

    excluded = state.get("excluded_columns", [])
    if excluded:
        print(f"[Engineer] Excluding columns flagged by Auditor: {excluded}")

    _clean_temp_dir()

    # --- Load data ---
    try:
        X_train, X_val, y_train, y_val, feature_names = _load_and_prepare_data(
            file_path=state["file_path"],
            target_column=state["target_column"],
            excluded_columns=excluded,
        )
    except Exception as e:
        print(f"[Engineer] ERROR loading data: {e}")
        return {
            **state,
            "leaderboard":       [{"model": "ERROR", "score_display": 0.0,
                                   "score_raw": 0.0, "training_time_s": 0.0}],
            "feature_importance": {},
            "best_model_score":   0.0,
            "best_model_name":    "DataLoadError",
            "approved":           True,   # stop the loop
        }

    print(f"[Engineer] Dataset: {X_train.shape[0]} train rows, "
          f"{X_val.shape[0]} val rows, {len(feature_names)} features")

    task_type = state.get("task_type", "classification")
    metric    = state.get("metric", "accuracy")

    y_train_enc, y_val_enc, label_encoder = _encode_target_if_needed(
        y_train, y_val, task_type
    )

    print(f"[Engineer] FLAML training started... (this will take ~{state['time_limit']}s)")

    # --- Train ---
    try:
        automl = _run_flaml(
            X_train=X_train,
            y_train=y_train_enc,
            task_type=task_type,
            metric=metric,
            time_limit=state["time_limit"],
        )
    except Exception as e:
        print(f"[Engineer] ERROR during FLAML training: {e}")
        return {
            **state,
            "leaderboard":        [{"model": "TrainingError", "score_display": 0.0,
                                    "score_raw": 0.0, "training_time_s": 0.0}],
            "feature_importance": {col: 0.0 for col in feature_names},
            "best_model_score":   0.0,
            "best_model_name":    "TrainingError",
            "approved":           True,   # stop the loop
        }

    best_model_name = str(automl.best_estimator)
    print(f"[Engineer] Training complete. Best model: {best_model_name}")

    # --- Extract everything we need BEFORE deleting automl ---
    leaderboard        = _build_leaderboard(automl, metric)
    feature_importance = _extract_feature_importance(automl, feature_names)
    best_score         = _compute_best_score(automl, metric)

    print(f"[Engineer] Leaderboard built: {len(leaderboard)} models ranked")

    top_3 = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]
    print(f"[Engineer] Top 3 features: {top_3}")
    print(f"[Engineer] Best score ({metric}): {best_score}")

    # =========================================================================
    # FIX 5: EXPLICIT MEMORY CLEANUP
    # =========================================================================
    # Delete the AutoML object and force garbage collection BEFORE returning.
    # This releases FLAML's ~1-2GB of RAM (trained models + trial history)
    # so that Ollama has enough memory for the auditor's LLM call.
    # Without this, RAM goes from ~5.5GB used to ~7GB+ used when the
    # auditor runs, causing Ollama to truncate responses to 0 chars.
    del automl
    _force_garbage_collection()
    print("[Engineer] Memory released (automl deleted, gc + malloc_trim called)")
    # =========================================================================

    return {
        **state,
        "leaderboard":        leaderboard,
        "feature_importance": feature_importance,
        "best_model_score":   best_score,
        "best_model_name":    best_model_name,
    }


# =============================================================================
# STANDALONE TEST
# =============================================================================

if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer
    import tempfile

    print("=" * 60)
    print("Engineer Node — Standalone Test")
    print("=" * 60)

    cancer = load_breast_cancer(as_frame=True)
    df = cancer.frame.copy()
    df["patient_id"]   = range(len(df))
    df["target_proxy"] = df["target"] * 0.99

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='w') as f:
        df.to_csv(f, index=False)
        test_path = f.name

    print(f"Test CSV: {test_path} | Shape: {df.shape}")

    from app.agents.state import create_initial_state
    state = create_initial_state(
        file_path=test_path,
        columns=df.columns.tolist(),
        dtypes=df.dtypes.astype(str).to_dict(),
        task_description="predict cancer diagnosis",
        time_limit=30,
    )
    state["target_column"] = "target"
    state["metric"]        = "roc_auc"
    state["task_type"]     = "classification"

    # --- Run 1: No exclusions ---
    print("\n--- RUN 1: No exclusions ---")
    result1 = engineer_node(state)

    print(f"\nLeaderboard ({len(result1['leaderboard'])} models):")
    for row in result1["leaderboard"]:
        print(f"  {row['model']:<30} "
              f"score_display={row['score_display']}  "
              f"score_raw={row['score_raw']}  "
              f"time={row['training_time_s']}s")

    print(f"\nBest score : {result1['best_model_score']}")
    print(f"Best model : {result1['best_model_name']}")

    assert result1["best_model_score"] is not None, "score should not be None"
    assert result1["leaderboard"][0]["model"] != "TrainingFailed", \
        "training should succeed"

    # --- Verify score formula for roc_auc ---
    score = result1["best_model_score"]
    assert 0.0 <= score <= 1.0, \
        f"roc_auc score should be between 0 and 1, got {score}"
    print(f"✅ Score range valid: {score}")

    # --- Run 2: With exclusions ---
    print("\n--- RUN 2: Excluding patient_id and target_proxy ---")
    state2 = {**state, "excluded_columns": ["patient_id", "target_proxy"]}
    result2 = engineer_node(state2)

    remaining = list(result2["feature_importance"].keys())
    assert "patient_id"   not in remaining, "patient_id should be excluded"
    assert "target_proxy" not in remaining, "target_proxy should be excluded"
    print(f"✅ Excluded columns correctly removed")

    # --- Verify regression score formula ---
    print("\n--- RUN 3: Regression metric score formula test ---")
    # Simulate regression state
    state3 = {**state,
               "metric": "rmse",
               "task_type": "regression",
               "excluded_columns": []}
    # We can't actually run regression on the cancer dataset (binary target)
    # but we can test _score_from_val_loss directly
    from engineer import _score_from_val_loss
    assert _score_from_val_loss(16.1195, "rmse") == 16.1195, \
        "rmse score should be val_loss directly"
    assert _score_from_val_loss(0.13, "roc_auc") == 0.87, \
        "roc_auc score should be 1 - val_loss"
    print(f"✅ Score formula correct for rmse: 16.1195 → 16.1195")
    print(f"✅ Score formula correct for roc_auc: 0.13 → 0.87")

    print("\n" + "=" * 60)
    print("engineer.py — ALL TESTS PASSED")
    print("=" * 60)