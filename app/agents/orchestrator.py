import json
import re
from typing import Optional
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from app.agents.state import AgentState

# =============================================================================
# LLM CONFIGURATION
# =============================================================================
# FIX 1: num_predict raised from 512 → 2048
# ROOT CAUSE: DeepSeek R1's <think> block consumes tokens before JSON output.
# At 512, the thinking block exhausted the entire budget, leaving 0 chars
# for the actual JSON. 2048 gives the model room to think AND respond.

LLM = ChatOllama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434",
    temperature=0,
    num_predict=2048,       # FIX 1: was 512 — caused 0 char responses
    num_ctx=2048,
    request_timeout=120.0,
)

# =============================================================================
# SEMANTIC KEYWORD DICTIONARIES
# =============================================================================
# FIX 2: Replaced arbitrary threshold logic with semantic keyword matching.
# ROOT CAUSE: Raw unique value count (<=20 = classification, >20 = regression)
# had no statistical basis. App_Usage_Count with 56 unique values was
# incorrectly forced to regression when it's a discrete count column.
# Semantics of the column NAME are a stronger signal than raw cardinality.

CLASSIFICATION_KEYWORDS = {
    "label", "grade", "class", "type", "category", "status", "outcome",
    "target", "result", "churn", "fraud", "spam", "survived", "approved",
    "diagnosis", "prediction", "flag", "group", "segment", "tier",
    "gender", "occupation", "device", "region", "country", "city",
}

REGRESSION_KEYWORDS = {
    # Strong regression signals — continuous by nature
    "price", "cost", "salary", "revenue", "amount", "value",
    "hours", "duration", "distance", "weight", "height",
    "temperature", "rate", "ratio", "percentage", "percent",
    "income", "total", "sum", "average", "mean",
    "quantity", "volume", "length", "width", "depth",
    # Deliberately REMOVED from this set:
    # "score"  → Work_Productivity_Score, Stress_Level are discrete (1-10) = classification
    # "age"    → int column, cardinality decides better than name alone
    # "count"  → App_Usage_Count is discrete (56 unique / 50k rows = 0.001 ratio)
    # "size"   → ambiguous — could be categorical bucket or continuous measurement
    # "time"   → ambiguous — could be duration (regression) or time-slot (classification)
}

# =============================================================================
# FLAML-SUPPORTED METRICS (source of truth for validation)
# =============================================================================
# FIX 3: Centralized metric sets used across ALL functions.
# ROOT CAUSE: _validate_and_fix_plan had its own hardcoded sets that
# didn't match what FLAML actually accepts. f1_macro and poisson were
# being suggested by research but would crash FLAML immediately.

VALID_CLASSIFICATION_METRICS = {"roc_auc", "accuracy", "f1", "log_loss"}
VALID_REGRESSION_METRICS     = {"rmse", "mae", "mse", "r2", "mape"}

# =============================================================================
# PROMPT DESIGN
# =============================================================================

SYSTEM_PROMPT = """You are an expert machine learning engineer.
Your job is to analyze a dataset schema and decide how to train an ML model.
You respond ONLY with a valid JSON object.
No markdown. No code fences. No explanation. No preamble. Just raw JSON."""

HUMAN_PROMPT = """Analyze this dataset and create a training plan.

DATASET INFORMATION:
- Column names: {columns}
- Column data types: {dtypes}
- Number of columns: {num_columns}
- Target column cardinality: {n_unique} unique values out of {n_total} total rows
- Cardinality ratio: {cardinality_ratio:.4f}
- User's prediction goal: "{task_description}"

YOUR TASK:
Choose the best values for each field below.

DECISION RULES (follow these strictly):
1. target_column: Pick the column most likely to be the prediction target.
   - If user mentioned a specific column in their goal, use EXACTLY that column name
   - Prefer columns named: target, label, class, churn, fraud, outcome, status, survived, approved, result
   - Never pick ID columns (customer_id, user_id, row_id, index, uuid)
   - Never pick timestamp columns (created_at, date, timestamp)

2. task_type:
   - "classification" if target dtype is object/string/bool OR cardinality ratio < 0.01 OR n_unique <= 15
   - "regression" if target dtype is float64 OR cardinality ratio > 0.20 OR n_unique > 50
   - When ambiguous: prefer classification for discrete integer columns (scores, levels, counts)

3. metric — pick from these ONLY (no other values are valid):
   Classification options: "roc_auc", "accuracy", "f1", "log_loss"
   Regression options: "rmse", "mae", "mse", "r2", "mape"

   Metric selection rules:
   - Binary classification (n_unique == 2) → "roc_auc"
   - Multiclass classification (n_unique >= 3) → "accuracy"
   - Regression → "rmse" (default) or "mae" if interpretability matters

4. time_limit:
   - Use exactly {time_limit} seconds (set by the user in the dashboard)

Respond with ONLY this JSON structure, nothing else:
{{
  "target_column": "exact_column_name_from_the_list",
  "task_type": "classification",
  "metric": "roc_auc",
  "time_limit": {time_limit},
  "reasoning": "one sentence explaining your target and metric choice"
}}"""


# =============================================================================
# HELPER: CLEAN LLM RESPONSE
# =============================================================================

def _clean_llm_response(raw_text: str) -> str:
    """Strip <think> blocks, markdown fences, and extract JSON object."""
    text = raw_text
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'```(?:json)?', '', text)
    text = re.sub(r'```', '', text)
    json_match = re.search(r'\{.*\}', text, flags=re.DOTALL)
    if json_match:
        text = json_match.group(0)
    return text.strip()


# =============================================================================
# HELPER: VALIDATE AND FIX LLM PLAN
# =============================================================================
# FIX 4: Validator now uses centralized metric sets and correctly handles
# metric-task_type mismatches (the root cause of the Stress_Level crash).

def _validate_and_fix_plan(plan: dict, state: AgentState) -> dict:
    """Validate the LLM's JSON plan and fix any invalid values."""

    # --- Validate target_column ---
    valid_columns = set(state["columns"])
    target = plan.get("target_column", "")
    if target not in valid_columns:
        task_lower = state.get("task_description", "").lower()
        found = None
        for col in state["columns"]:
            if col.lower() in task_lower:
                found = col
                break
        plan["target_column"] = found if found else state["columns"][-1]

    # --- Validate task_type ---
    task_type = plan.get("task_type", "").lower()
    if task_type not in ("classification", "regression"):
        plan["task_type"] = "classification"

    # --- Validate metric against task_type (centralized sets) ---
    # FIX 4a: Cross-check metric vs task_type to prevent FLAML crash
    metric = plan.get("metric", "")
    if plan["task_type"] == "classification":
        if metric not in VALID_CLASSIFICATION_METRICS:
            # Determine binary vs multiclass to pick correct default
            plan["metric"] = _default_classification_metric(state, plan["target_column"])
    else:
        if metric not in VALID_REGRESSION_METRICS:
            plan["metric"] = "rmse"

    plan["time_limit"] = int(state.get("time_limit", 60))
    return plan


def _default_classification_metric(state: AgentState, target_column: str) -> str:
    """
    Pick roc_auc for binary, accuracy for multiclass.
    Reads actual data to count unique values — no guessing.
    """
    try:
        import pandas as pd
        n_unique = pd.read_csv(
            state["file_path"], usecols=[target_column]
        )[target_column].nunique()
        return "roc_auc" if n_unique == 2 else "accuracy"
    except Exception:
        return "roc_auc"  # safe default if file read fails


# =============================================================================
# HELPER: INFER TASK TYPE FROM DTYPE
# =============================================================================

def _infer_task_type_from_dtype(state: AgentState, target_column: str) -> str:
    """
    Infer task_type from the target column's dtype.
    Used as first layer in rule-based fallback.
    """
    target_dtype = state["dtypes"].get(target_column, "object").lower()

    if "float" in target_dtype:
        return "regression"
    elif "bool" in target_dtype or "category" in target_dtype:
        return "classification"
    elif "object" in target_dtype:
        return "classification"
    elif "int" in target_dtype:
        # FIX 5: int columns are AMBIGUOUS — check name semantics first
        col_lower = target_column.lower()
        # Regression keyword in name → regression
        if any(kw in col_lower for kw in REGRESSION_KEYWORDS - {"count", "score"}):
            return "regression"
        # Classification keyword in name → classification
        if any(kw in col_lower for kw in CLASSIFICATION_KEYWORDS):
            return "classification"
        # No semantic signal — return None to trigger cardinality check
        return "ambiguous"
    return "classification"


# =============================================================================
# HELPER: INFER TASK TYPE FROM DATA CARDINALITY
# =============================================================================
# FIX 6: Replaced raw count threshold (20) with ratio-based logic.
# ROOT CAUSE: n_unique > 20 → regression was arbitrary and broke on
# App_Usage_Count (56 unique, but ratio = 0.0011 = very low = classification).
# Ratio captures what raw count misses: how SPARSE the values are.

def _infer_task_type_from_data(state: AgentState, target_column: str) -> Optional[str]:
    """
    Infer task_type from actual CSV cardinality using ratio-based logic.

    Decision table:
    ┌─────────────────────────────────────────────────────────┐
    │ n_unique <= 15 AND ratio < 0.01  → classification       │
    │ dtype == float                   → regression           │
    │ n_unique > 50  AND ratio > 0.20  → regression           │
    │ Semantic keyword match           → classification/reg   │
    │ int with ratio < 0.01            → classification       │
    │ Everything else                  → None (LLM decides)   │
    └─────────────────────────────────────────────────────────┘
    """
    try:
        import pandas as pd
        target_series = pd.read_csv(
            state["file_path"], usecols=[target_column]
        )[target_column]

        n_unique = target_series.nunique()
        n_total  = len(target_series)
        ratio    = n_unique / n_total if n_total > 0 else 0
        col_lower = target_column.lower()
        dtype_str = state["dtypes"].get(target_column, "object").lower()

        print(f"[Orchestrator] Cardinality check: {target_column} → "
              f"n_unique={n_unique}, n_total={n_total}, ratio={ratio:.4f}, dtype={dtype_str}")

        # --- Layer 1: Semantic keyword check (strongest signal) ---
        if any(kw in col_lower for kw in CLASSIFICATION_KEYWORDS):
            return "classification"
        if any(kw in col_lower for kw in REGRESSION_KEYWORDS - {"count", "score"}):
            return "regression"

        # --- Layer 2: Clear classification signals ---
        if n_unique <= 15 and ratio < 0.01:
            return "classification"

        # --- Layer 3: Float dtype → regression ---
        if "float" in dtype_str:
            return "regression"

        # --- Layer 4: High cardinality + high ratio → regression ---
        if n_unique > 50 and ratio > 0.20:
            return "regression"

        # --- Layer 5: Low ratio regardless of count → classification ---
        # e.g., App_Usage_Count: 56 unique but ratio=0.0011 → discrete
        if ratio < 0.01:
            return "classification"

        # --- Layer 6: Ambiguous — let LLM decide ---
        return None

    except Exception as e:
        print(f"[Orchestrator] Cardinality check failed: {e}")
        return None


# =============================================================================
# HELPER: RULE-BASED FALLBACK
# =============================================================================
# FIX 7: Fallback now correctly selects metric based on:
#   - task_type (regression vs classification)
#   - binary vs multiclass (roc_auc vs accuracy)
# ROOT CAUSE: Old fallback always defaulted to roc_auc for classification,
# causing FLAML to crash on multiclass targets like Stress_Level (10 classes).

def _rule_based_fallback(state: AgentState) -> dict:
    print(f"[Orchestrator] Using rule-based fallback...")

    # --- Step 1: Find target column by semantic keywords ---
    target_col = None
    columns_lower = {col.lower(): col for col in state["columns"]}

    # Check classification keywords first (exact match)
    for keyword in CLASSIFICATION_KEYWORDS:
        if keyword in columns_lower:
            target_col = columns_lower[keyword]
            break

    # Then check partial matches
    if not target_col:
        for col_lower, col_orig in columns_lower.items():
            if any(kw in col_lower for kw in CLASSIFICATION_KEYWORDS):
                target_col = col_orig
                break

    # Then regression keywords
    if not target_col:
        for col_lower, col_orig in columns_lower.items():
            if any(kw in col_lower for kw in REGRESSION_KEYWORDS):
                target_col = col_orig
                break

    # Final fallback: last column (most datasets put target last)
    if not target_col:
        target_col = state["columns"][-1]

    # --- Step 2: Infer task_type (multi-layer) ---
    dtype_inference = _infer_task_type_from_dtype(state, target_col)

    if dtype_inference == "ambiguous":
        # Ambiguous int column — use cardinality
        data_inference = _infer_task_type_from_data(state, target_col)
        task_type = data_inference if data_inference else "classification"
    else:
        task_type = dtype_inference

    # --- Step 3: Select metric (binary vs multiclass awareness) ---
    # FIX 7: This is the critical fix — multiclass must use accuracy not roc_auc
    if task_type == "regression":
        metric = "rmse"
    else:
        # Read actual data to distinguish binary vs multiclass
        metric = _default_classification_metric(state, target_col)

    plan = {
        "target_column": target_col,
        "task_type": task_type,
        "metric": metric,
        "time_limit": state.get("time_limit", 60),
        "reasoning": f"Rule-based fallback: target={target_col}, "
                     f"task={task_type}, metric={metric}",
    }
    print(f"[Orchestrator] Rule-based plan: {plan}")
    return plan


# =============================================================================
# THE ORCHESTRATOR NODE
# =============================================================================

def orchestrator_node(state: AgentState) -> AgentState:
    """The Orchestrator agent function. Called by LangGraph as the entry node."""
    print(f"\n[Orchestrator] Analyzing schema with DeepSeek-R1...")
    print(f"[Orchestrator] Columns: {state['columns']}")
    print(f"[Orchestrator] Task: {state.get('task_description', 'not specified')}")

    plan = None

    # =========================================================================
    # LAYER 1: LLM-based planning
    # =========================================================================
    # FIX 8: Enriched prompt now passes cardinality data to the LLM so it
    # can make a better-informed decision about task_type and metric.
    try:
        # Pre-compute cardinality for prompt enrichment
        # Try to find the likely target column for cardinality hints
        import pandas as pd
        try:
            # Try to infer likely target from task description
            task_lower = state.get("task_description", "").lower()
            likely_target = None
            for col in state["columns"]:
                if col.lower() in task_lower:
                    likely_target = col
                    break
            if not likely_target:
                likely_target = state["columns"][-1]

            target_series = pd.read_csv(
                state["file_path"], usecols=[likely_target]
            )[likely_target]
            n_unique = int(target_series.nunique())
            n_total  = int(len(target_series))
            cardinality_ratio = n_unique / n_total if n_total > 0 else 0
        except Exception:
            n_unique = 0
            n_total  = 0
            cardinality_ratio = 0.0

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ])
        chain = prompt | LLM

        print(f"[Orchestrator] Calling LLM...")
        response = chain.invoke({
            "columns": state["columns"],
            "dtypes": state["dtypes"],
            "num_columns": len(state["columns"]),
            "task_description": state.get("task_description",
                                          "predict the most relevant target"),
            "time_limit": state.get("time_limit", 60),
            "n_unique": n_unique,
            "n_total": n_total,
            "cardinality_ratio": cardinality_ratio,
        })

        raw_text = response.content
        print(f"[Orchestrator] Raw LLM response length: {len(raw_text)} chars")
        print(f"[Orchestrator] Raw response preview: {raw_text[:200]}...")

        cleaned = _clean_llm_response(raw_text)
        print(f"[Orchestrator] Cleaned response: {cleaned[:200]}...")

        plan = json.loads(cleaned)
        print(f"[Orchestrator] LLM plan parsed successfully: {plan}")

    except json.JSONDecodeError as e:
        print(f"[Orchestrator] JSON parse failed: {e}")
        print(f"[Orchestrator] Falling through to Layer 2 (rule-based fallback)")
        plan = None

    except Exception as e:
        print(f"[Orchestrator] LLM call failed: {type(e).__name__}: {e}")
        print(f"[Orchestrator] Is Ollama running? Try: ollama serve")
        plan = None

    # =========================================================================
    # LAYER 2: Rule-based fallback
    # =========================================================================
    if plan is None:
        plan = _rule_based_fallback(state)

    # =========================================================================
    # VALIDATE AND FIX the plan (catches LLM errors and hallucinations)
    # =========================================================================
    plan = _validate_and_fix_plan(plan, state)

    # =========================================================================
    # SECONDARY CHECK: Verify task_type using actual data cardinality
    # =========================================================================
    # FIX 9: Secondary check now uses improved ratio-based logic.
    # Only overrides if there is a CLEAR conflict — not for ambiguous cases.
    inferred_task_type = _infer_task_type_from_data(state, plan["target_column"])

    if inferred_task_type and inferred_task_type != plan["task_type"]:
        print(f"[Orchestrator] Data cardinality overrides task_type: "
              f"{plan['task_type']} → {inferred_task_type}")
        plan["task_type"] = inferred_task_type
        # Recalculate metric after task_type change
        if inferred_task_type == "regression":
            plan["metric"] = "rmse"
        else:
            plan["metric"] = _default_classification_metric(
                state, plan["target_column"]
            )

    # =========================================================================
    # FINAL SUMMARY LOG
    # =========================================================================
    print(f"\n[Orchestrator] ✅ Final Plan:")
    print(f"  Target column : {plan['target_column']}")
    print(f"  Task type     : {plan['task_type']}")
    print(f"  Metric        : {plan['metric']}")
    print(f"  Time limit    : {plan['time_limit']}s")
    print(f"  Reasoning     : {plan.get('reasoning', 'N/A')}")

    return {
        **state,
        "target_column": plan["target_column"],
        "task_type":     plan["task_type"],
        "metric":        plan["metric"],
        "time_limit":    plan["time_limit"],
    }


# =============================================================================
# STANDALONE TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Orchestrator Node — Standalone Test")
    print("=" * 60)
    print("NOTE: Ollama must be running → ollama serve")
    print()

    from app.agents.state import create_initial_state

    # ── Test 1: Binary classification ────────────────────────────────────────
    print("--- TEST 1: Binary Classification ---")
    state1 = create_initial_state(
        file_path="/tmp/dummy.csv",
        columns=["customer_id", "age", "tenure", "monthly_charges", "churn"],
        dtypes={
            "customer_id": "object",
            "age": "int64",
            "tenure": "int64",
            "monthly_charges": "float64",
            "churn": "object",
        },
        task_description="predict whether a customer will churn next month",
        time_limit=60,
    )
    result1 = orchestrator_node(state1)
    print(f"\nResult:")
    print(f"  target_column : {result1['target_column']}  (expected: churn)")
    print(f"  task_type     : {result1['task_type']}  (expected: classification)")
    print(f"  metric        : {result1['metric']}  (expected: roc_auc)")
    assert result1["target_column"] == "churn"
    assert result1["task_type"] == "classification"
    assert result1["metric"] == "roc_auc"
    print("✅ Test 1 PASSED")

    # ── Test 2: Regression ───────────────────────────────────────────────────
    print("\n--- TEST 2: Regression ---")
    state2 = create_initial_state(
        file_path="/tmp/dummy.csv",
        columns=["bedrooms", "bathrooms", "sqft_living", "sqft_lot",
                 "floors", "zipcode", "price"],
        dtypes={
            "bedrooms": "int64",
            "bathrooms": "float64",
            "sqft_living": "int64",
            "sqft_lot": "int64",
            "floors": "float64",
            "zipcode": "int64",
            "price": "float64",
        },
        task_description="predict house sale price",
        time_limit=60,
    )
    result2 = orchestrator_node(state2)
    print(f"\nResult:")
    print(f"  target_column : {result2['target_column']}  (expected: price)")
    print(f"  task_type     : {result2['task_type']}  (expected: regression)")
    print(f"  metric        : {result2['metric']}  (expected: rmse)")
    assert result2["target_column"] == "price"
    assert result2["task_type"] == "regression"
    assert result2["metric"] == "rmse"
    print("✅ Test 2 PASSED")

    # ── Test 3: Multiclass classification ────────────────────────────────────
    print("\n--- TEST 3: Multiclass Classification (Stress_Level) ---")
    state3 = create_initial_state(
        file_path="/tmp/dummy.csv",
        columns=["Age", "Gender", "Daily_Phone_Hours", "Sleep_Hours",
                 "App_Usage_Count", "Stress_Level"],
        dtypes={
            "Age": "int64",
            "Gender": "object",
            "Daily_Phone_Hours": "float64",
            "Sleep_Hours": "float64",
            "App_Usage_Count": "int64",
            "Stress_Level": "int64",
        },
        task_description="predict Stress_Level from phone usage patterns",
        time_limit=60,
    )
    result3 = orchestrator_node(state3)
    print(f"\nResult:")
    print(f"  target_column : {result3['target_column']}  (expected: Stress_Level)")
    print(f"  task_type     : {result3['task_type']}  (expected: classification)")
    print(f"  metric        : {result3['metric']}  (expected: accuracy, NOT roc_auc)")
    assert result3["metric"] != "roc_auc", \
        "FAIL: roc_auc on multiclass crashes FLAML — must be accuracy"
    print("✅ Test 3 PASSED")

    # ── Test 4: User-guided target ───────────────────────────────────────────
    print("\n--- TEST 4: User-guided target ---")
    state4 = create_initial_state(
        file_path="/tmp/dummy.csv",
        columns=["id", "feature_a", "feature_b", "col_z"],
        dtypes={col: "float64" for col in
                ["id", "feature_a", "feature_b", "col_z"]},
        task_description="predict col_z which is the fraud indicator",
        time_limit=45,
    )
    result4 = orchestrator_node(state4)
    print(f"\nResult:")
    print(f"  target_column : {result4['target_column']}  (expected: col_z)")
    print(f"  time_limit    : {result4['time_limit']}  (expected: 45)")
    assert result4["time_limit"] == 45
    print("✅ Test 4 PASSED")

    print("\n" + "=" * 60)
    print("orchestrator.py — ALL TESTS PASSED")
    print("=" * 60)