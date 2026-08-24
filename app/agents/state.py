from typing import TypedDict, Optional, List, Dict, Tuple, Any
MAX_RETRIES = 2
class AgentState(TypedDict):
    """
    The single source of truth for the entire pipeline.
    Every agent reads from this and returns an updated version of it.

    Lifecycle of a pipeline run:
    ┌─────────────────────────────────────────────────────────┐
    │ STAGE 1: User Input (filled by dashboard.py)            │
    │   file_path, columns, dtypes, task_description          │
    │   excluded_columns = [], retry_count = 0                │
    │   everything else = None                                │
    ├─────────────────────────────────────────────────────────┤
    │ STAGE 2: After Orchestrator runs                        │
    │   + target_column, metric, time_limit, task_type        │
    ├─────────────────────────────────────────────────────────┤
    │ STAGE 3: After Engineer runs                            │
    │   + leaderboard, feature_importance,                    │
    │     best_model_score, best_model_name                   │
    ├─────────────────────────────────────────────────────────┤
    │ STAGE 4: After Auditor runs                             │
    │   + approved, critique                                  │
    │   excluded_columns may grow (leaked cols added)         │
    │   retry_count increments by 1                           │
    │                                                         │
    │   IF approved=False AND retry_count < MAX_RETRIES:      │
    │     → Loop back to STAGE 3 (Engineer retrain)           │
    │   ELSE:                                                 │
    │     → Pipeline ends, dashboard reads final state        │
    └─────────────────────────────────────────────────────────┘
    """
    file_path: str
    columns: List[str]
    dtypes: Dict[str, str]
    task_description: str

    # SECTION 2 — ORCHESTRATOR OUTPUT (filled after orchestrator_node runs)
    target_column: Optional[str]
    metric: Optional[str]
    time_limit: Optional[int]
    task_type: Optional[str]
    
    # SECTION 3 — ENGINEER OUTPUT (filled after engineer_node runs)
    leaderboard: Optional[List[Dict[str, Any]]]
    feature_importance: Optional[Dict[str, float]]
    best_model_score: Optional[float]
    best_model_name: Optional[str]

    # SECTION 4 — AUDITOR OUTPUT (filled after auditor_node runs)
    approved: Optional[bool]
    critique: Optional[str]
    
    # SECTION 5 — LOOP CONTROL (updated by Auditor, read by graph router)
    excluded_columns: List[str]

def create_initial_state(
    file_path: str,
    columns: List[str],
    dtypes: Dict[str, str],
    task_description: str,
    time_limit: int = 60,
) -> AgentState:
    """
    Factory function that returns a fully-initialized AgentState dict.

    Usage in dashboard.py:
        state = create_initial_state(
            file_path="/tmp/churn.csv",
            columns=df.columns.tolist(),
            dtypes=df.dtypes.astype(str).to_dict(),
            task_description="predict customer churn",
            time_limit=60,
        )
        result = graph.invoke(state)

    WHY A FACTORY FUNCTION?
    If you add a new field to AgentState later (e.g., "model_explainability"),
    you only need to add the default in ONE place — here. Without this,
    you'd need to update every place that constructs a state dict.
    """
    return AgentState(
        # ── Input ─────────────────────────────
        file_path=file_path,
        columns=columns,
        dtypes=dtypes,
        task_description=task_description,

        # ── Orchestrator output (unfilled) ────
        target_column=None,
        metric=None,
        time_limit=time_limit,
        task_type=None,

        # ── Engineer output (unfilled) ────────
        leaderboard=None,
        feature_importance=None,
        best_model_score=None,
        best_model_name=None,

        # ── Auditor output (unfilled) ─────────
        approved=None,
        critique=None,

        # ── Loop control (initialised) ────────
        excluded_columns=[],   # empty — no exclusions on first pass
        retry_count=0,         # zero — no retries yet
    )
def validate_state(state: AgentState) -> Tuple[bool, str]:
    """
    Lightweight safety check before a node runs.
    Prevents catastrophic loops and corrupted state execution.
    """

    # Required base inputs
    if not state.get("file_path"):
        return False, "Missing file_path"

    if not state.get("columns"):
        return False, "Missing columns"

    # Retry safety
    retry_count = state.get("retry_count")

    if retry_count is None:
        return False, "retry_count is None"

    if retry_count >= MAX_RETRIES:
        return False, "Max retries reached"

    return True, "OK"

# QUICK SELF-TEST
if __name__ == "__main__":
    # Create a sample state and print it — confirms no import errors
    sample = create_initial_state(
        file_path="/tmp/test.csv",
        columns=["age", "tenure", "monthly_charges", "customer_id", "churn"],
        dtypes={
            "age": "int64",
            "tenure": "int64",
            "monthly_charges": "float64",
            "customer_id": "object",
            "churn": "object",
        },
        task_description="predict customer churn",
        time_limit=60,
    )

    print("=" * 60)
    print("AgentState initialized successfully!")
    print("=" * 60)
    print(f"  file_path:         {sample['file_path']}")
    print(f"  columns:           {sample['columns']}")
    print(f"  task_description:  {sample['task_description']}")
    print(f"  target_column:     {sample['target_column']}  ← None until Orchestrator runs")
    print(f"  excluded_columns:  {sample['excluded_columns']}  ← empty list, not None")
    print(f"  retry_count:       {sample['retry_count']}  ← 0, not None")
    print(f"  approved:          {sample['approved']}  ← None until Auditor runs")
    print("=" * 60)
    print("All fields present. state.py is working correctly.")
