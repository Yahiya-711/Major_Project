from langgraph.graph import StateGraph, END
from app.agents.state import AgentState
from app.agents.orchestrator import orchestrator_node
from app.agents.engineer import engineer_node
from app.agents.auditor import auditor_node

MAX_RETRIES = 2

def route_after_audit(state: AgentState) -> str:


    approved = state.get("approved", True)
    retry_count = state.get("retry_count", 0)
    excluded_columns = state.get("excluded_columns", [])

    # ── Condition 1: Approved → stop ─────────────────────────────────────────
    if approved:
        print(f"\n[Router] ✅ Approved after {retry_count} training run(s). Pipeline complete.")
        return "end"

    # ── Condition 2: Max retries reached → stop ───────────────────────────────
    if retry_count >= MAX_RETRIES:
        print(f"\n[Router] ⚠️ Max retries ({MAX_RETRIES}) reached. "
              f"Stopping with current results.")
        print(f"[Router] Note: Model may still have leakage — "
              f"excluded: {excluded_columns}")
        return "end"

    # ── Condition 3: No columns to exclude → stop (avoid infinite loop) ───────
    if not excluded_columns:
        print(f"\n[Router] ⚠️ Auditor flagged leakage but no specific columns identified.")
        print(f"[Router] Cannot retrain without knowing what to remove. Stopping.")
        return "end"

    # ── Condition 4: Loop back for retraining ─────────────────────────────────
    print(f"\n[Router] 🔄 Leakage detected. Routing back to Engineer.")
    print(f"[Router] Columns excluded for next run: {excluded_columns}")
    print(f"[Router] Retry {retry_count} of {MAX_RETRIES} max.")
    return "engineer"

def build_graph() -> StateGraph:
    """
    Constructs and compiles the LangGraph workflow.

    Returns a compiled graph ready for graph.invoke(initial_state).

    WHY A FUNCTION INSTEAD OF MODULE-LEVEL GRAPH?
    -----------------------------------------------
    If the graph were built at module level (top of file), it would be
    constructed every time the module is imported — even during testing
    when you only want to import the router function.

    As a function, the graph is only built when explicitly called.
    Streamlit calls build_graph() once per button click, which is correct.

    COMPILATION:
    workflow.compile() does several things:
    1. Validates the graph structure (no orphan nodes, valid edges)
    2. Optimizes the state passing mechanism
    3. Returns a Runnable that supports .invoke(), .stream(), .ainvoke()

    If compile() raises an error, it means the graph is misconfigured —
    usually a typo in a node name or missing entry point.
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("orchestrator", orchestrator_node)
    # orchestrator_node: reads schema → LLM plans → writes target/metric/time

    workflow.add_node("engineer", engineer_node)
    # engineer_node: reads plan → FLAML trains → writes leaderboard/importance

    workflow.add_node("auditor", auditor_node)
    # auditor_node: reads importance → LLM audits → writes approved/critique

    workflow.set_entry_point("orchestrator")

    workflow.add_edge("orchestrator", "engineer")

    workflow.add_edge("engineer", "auditor")
    workflow.add_conditional_edges(
        "auditor",           # FROM: this node
        route_after_audit,   # CALL: this router function
        {
            "engineer": "engineer",   # IF router returns "engineer" → go to engineer
            "end": END,               # IF router returns "end" → stop the graph
        }
    )
    compiled = workflow.compile()

    print("[Graph] Workflow compiled successfully.")
    print(f"[Graph] Nodes: orchestrator → engineer → auditor → (conditional: engineer | END)")
    print(f"[Graph] MAX_RETRIES: {MAX_RETRIES}")

    return compiled

def print_graph_structure():
    """
    Prints a text representation of the graph structure.
    Useful for understanding the flow and for including in your project report.

    Call this from anywhere:
        from app.agents.graph import print_graph_structure
        print_graph_structure()
    """
    structure = f"""
╔══════════════════════════════════════════════════════════════╗
║              AGENTIC AUTOML STUDIO — GRAPH STRUCTURE         ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  [START]                                                     ║
║     │                                                        ║
║     ▼                                                        ║
║  ┌──────────────┐                                            ║
║  │ orchestrator │  DeepSeek-R1: plans target/metric/time     ║
║  └──────┬───────┘                                            ║
║         │ always                                             ║
║         ▼                                                    ║
║  ┌──────────────┐                                            ║
║  │   engineer   │  FLAML: trains models, builds leaderboard  ║
║  └──────┬───────┘                                            ║
║         │ always                                             ║
║         ▼                                                    ║
║  ┌──────────────┐                                            ║
║  │   auditor    │  DeepSeek-R1: checks for data leakage      ║
║  └──────┬───────┘                                            ║
║         │                                                    ║
║    route_after_audit()                                       ║
║         │                                                    ║
║    ┌────┴────────────────┐                                   ║
║    │ approved=True       │ approved=False                    ║
║    │ OR retry>=MAX(2)    │ AND retry<MAX(2)                  ║
║    │ OR no cols to drop  │ AND excluded_cols not empty       ║
║    ▼                     ▼                                   ║
║  [END]            ┌──────────────┐                          ║
║  return           │   engineer   │  retrain without leaks   ║
║  final_state      └──────┬───────┘                          ║
║                          │ always                            ║
║                          ▼                                   ║
║                   ┌──────────────┐                          ║
║                   │   auditor    │  re-audit new model       ║
║                   └──────┬───────┘                          ║
║                          │ (same routing logic repeats)     ║
╚══════════════════════════════════════════════════════════════╝

MAX_RETRIES = {MAX_RETRIES}
Worst case: {MAX_RETRIES + 1} training runs × ~60s each = ~{(MAX_RETRIES + 1) * 2} minutes
Best case:  1 training run (clean data, approved on first pass)
"""
    print(structure)


# =============================================================================
# STANDALONE TEST
# Run this file directly to test the complete end-to-end pipeline:
#   python3 app/agents/graph.py
#
# This is the INTEGRATION TEST — it tests all four components together:
#   state.py + orchestrator.py + engineer.py + auditor.py + graph.py
#
# Two scenarios:
#   1. Leaky dataset  → Auditor should reject → Engineer retrains → approved
#   2. Clean dataset  → Auditor should approve on first pass
#
# Requirements:
#   - Ollama running: ollama serve
#   - deepseek-r1:1.5b pulled: ollama pull deepseek-r1:1.5b
#   - FLAML installed: pip install flaml[automl]
# =============================================================================

if __name__ == "__main__":
    import tempfile
    import pandas as pd
    from sklearn.datasets import load_breast_cancer

    print("=" * 60)
    print("Graph — Full Integration Test")
    print("=" * 60)
    print("Requirements: ollama serve + deepseek-r1:1.5b + flaml")
    print()

    print_graph_structure()

    from app.agents.state import create_initial_state

    # ── Build test datasets ───────────────────────────────────────────────────
    cancer = load_breast_cancer(as_frame=True)
    df_clean = cancer.frame.copy()

    df_leaky = df_clean.copy()
    df_leaky["patient_id"] = range(len(df_leaky))       # ID leak
    df_leaky["target_copy"] = df_leaky["target"]         # proxy leak

    # Save both to temp files
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='w') as f:
        df_leaky.to_csv(f, index=False)
        leaky_path = f.name

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='w') as f:
        df_clean.to_csv(f, index=False)
        clean_path = f.name

    print(f"Leaky dataset:  {leaky_path} ({df_leaky.shape[0]} rows, {df_leaky.shape[1]} cols)")
    print(f"Clean dataset:  {clean_path} ({df_clean.shape[0]} rows, {df_clean.shape[1]} cols)")

    # ── Test 1: Leaky dataset ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("TEST 1: Leaky dataset (should trigger Auditor loop)")
    print("─" * 60)

    graph = build_graph()

    state_leaky = create_initial_state(
        file_path=leaky_path,
        columns=df_leaky.columns.tolist(),
        dtypes=df_leaky.dtypes.astype(str).to_dict(),
        task_description="predict cancer diagnosis",
        time_limit=30,   # short for testing
    )

    print("\nInvoking graph with leaky dataset...")
    result_leaky = graph.invoke(state_leaky)

    print(f"\n{'='*40}")
    print("FINAL STATE — LEAKY DATASET:")
    print(f"  target_column    : {result_leaky['target_column']}")
    print(f"  best_model       : {result_leaky['best_model_name']}")
    print(f"  best_score       : {result_leaky['best_model_score']}")
    print(f"  approved         : {result_leaky['approved']}")
    print(f"  retry_count      : {result_leaky['retry_count']}")
    print(f"  excluded_columns : {result_leaky['excluded_columns']}")
    print(f"  critique         : {result_leaky['critique']}")
    print(f"  leaderboard rows : {len(result_leaky['leaderboard'] or [])}")

    if result_leaky["excluded_columns"]:
        print(f"\n✅ Agentic loop TRIGGERED — leakage detected and handled!")
    else:
        print(f"\n ℹ️ No leakage detected (LLM may have varied response)")

    # ── Test 2: Clean dataset ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("TEST 2: Clean dataset (should approve on first pass)")
    print("─" * 60)

    graph2 = build_graph()

    state_clean = create_initial_state(
        file_path=clean_path,
        columns=df_clean.columns.tolist(),
        dtypes=df_clean.dtypes.astype(str).to_dict(),
        task_description="predict cancer diagnosis",
        time_limit=30,
    )

    print("\nInvoking graph with clean dataset...")
    result_clean = graph2.invoke(state_clean)

    print(f"\n{'='*40}")
    print("FINAL STATE — CLEAN DATASET:")
    print(f"  target_column    : {result_clean['target_column']}")
    print(f"  best_model       : {result_clean['best_model_name']}")
    print(f"  best_score       : {result_clean['best_model_score']}")
    print(f"  approved         : {result_clean['approved']}")
    print(f"  retry_count      : {result_clean['retry_count']}")
    print(f"  excluded_columns : {result_clean['excluded_columns']}")

    assert result_clean["retry_count"] >= 1, "Pipeline should have run at least once"
    assert result_clean["leaderboard"] is not None, "Leaderboard should be populated"
    assert result_clean["feature_importance"] is not None, "Feature importance should be populated"
    print(f"\n✅ Clean pipeline completed. All assertions passed.")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("INTEGRATION TEST COMPLETE")
    print(f"  Leaky run  → {result_leaky['retry_count']} training loop(s), "
          f"excluded: {result_leaky['excluded_columns']}")
    print(f"  Clean run  → {result_clean['retry_count']} training loop(s), "
          f"approved: {result_clean['approved']}")
    print("=" * 60)
