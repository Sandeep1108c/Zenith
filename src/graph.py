"""
LangGraph cyclic state machine orchestration for Zenith.
"""
from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, StateGraph

from src.nodes import (
    analyze_node,
    deconstruct_query_node,
    evaluate_node,
    finalize_report_node,
    recursive_search_node,
    search_node,
    should_continue_research,
)
from src.state import ZenithState


def create_zenith_graph():
    """
    Create the Zenith cyclic autonomous research graph.

    Flow:
    deconstruct -> search -> analyze -> evaluate
        ├── recurse -> deconstruct (cyclic loop up to max_depth / max_steps)
        └── finalize -> END
    """
    workflow = StateGraph(ZenithState)

    workflow.add_node("deconstruct", deconstruct_query_node)
    workflow.add_node("search", search_node)
    workflow.add_node("analyze", analyze_node)
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("recurse", recursive_search_node)
    workflow.add_node("finalize", finalize_report_node)

    workflow.set_entry_point("deconstruct")

    workflow.add_edge("deconstruct", "search")
    workflow.add_edge("search", "analyze")
    workflow.add_edge("analyze", "evaluate")

    workflow.add_conditional_edges(
        "evaluate",
        should_continue_research,
        {
            "recurse": "recurse",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("recurse", "deconstruct")
    workflow.add_edge("finalize", END)

    return workflow.compile()


zenith_graph = create_zenith_graph()


def build_initial_state(
    query: str,
    max_depth: int = 3,
    max_steps: int = 50,
    search_depth_mode: str = "advanced",
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    use_cache: bool = True,
) -> ZenithState:
    """Build a clean initial state dictionary for a Zenith research run."""
    return {
        "original_query": query.strip(),
        "current_query": query.strip(),
        "sub_queries": [],
        "search_results": [],
        "all_search_results": [],
        "structured_findings": [],
        "unknown_terms": [],
        "visited_terms": [query.strip()],
        "backtrack_log": [],
        "depth": 0,
        "max_depth": max(0, int(max_depth)),
        "step_count": 0,
        "max_steps": max(10, int(max_steps)),
        "search_depth_mode": search_depth_mode if search_depth_mode in ("basic", "advanced") else "advanced",
        "include_domains": list(include_domains or []),
        "exclude_domains": list(exclude_domains or []),
        "use_cache": bool(use_cache),
        "analysis": "",
        "all_analyses": [],
        "verification": {},
        "final_report": "",
        "structured_brief": {},
        "trajectory": [],
        "cache_stats": {"hits": 0, "misses": 0, "stored": 0},
        "hop_utility_score": 0.0,
        "messages": [],
    }


_NODE_STAGE_FRACTION = {
    "deconstruct": 0.18,
    "search": 0.42,
    "analyze": 0.62,
    "evaluate": 0.78,
    "recurse": 0.85,
    "finalize": 1.0,
}

_NODE_LABELS = {
    "deconstruct": "Decomposer",
    "search": "Web Crawler",
    "analyze": "Extractor",
    "evaluate": "Self-Critic",
    "recurse": "Backtracker",
    "finalize": "Synthesizer",
}


def run_zenith_pipeline(
    query: str,
    max_depth: int = 3,
    max_steps: int = 50,
    search_depth_mode: str = "advanced",
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    use_cache: bool = True,
    progress_callback: Optional[Callable[[str, float, str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the Zenith LangGraph workflow with real-time streaming updates.

    Args:
        query: Research question or topic.
        max_depth: Maximum recursive exploration hops.
        max_steps: Hard upper limit on chained trajectory steps.
        search_depth_mode: Tavily search depth ('advanced' or 'basic').
        include_domains: Optional domain allowlist.
        exclude_domains: Optional domain denylist.
        use_cache: Whether to query/populate the persistent semantic vector store.
        progress_callback: Optional callback(node_name, progress, status, state).

    Returns:
        Dictionary with 'success', 'state', 'final_report', and optional 'error'.
    """
    initial_state = build_initial_state(
        query=query,
        max_depth=max_depth,
        max_steps=max_steps,
        search_depth_mode=search_depth_mode,
        include_domains=include_domains,
        exclude_domains=exclude_domains,
        use_cache=use_cache,
    )

    if progress_callback:
        progress_callback(
            "deconstruct",
            0.05,
            "Decomposing research query into focused search vectors...",
            initial_state,
        )

    final_state: Dict[str, Any] = dict(initial_state)
    highest_progress = 0.05
    total_hops = max(max_depth + 1, 1)

    try:
        for state_snapshot in zenith_graph.stream(
            initial_state,
            config={"recursion_limit": max(100, max_steps * 3)},
            stream_mode="values",
        ):
            final_state = dict(state_snapshot)
            trajectory = final_state.get("trajectory", [])
            if not trajectory:
                continue

            last_step = trajectory[-1]
            node_key = last_step.get("node", "deconstruct")
            depth = int(final_state.get("depth", 0))

            if node_key == "finalize":
                pct = 1.0
            else:
                hop_span = 0.88 / total_hops
                stage_frac = _NODE_STAGE_FRACTION.get(node_key, 0.5)
                computed = min(0.92, (depth * hop_span) + (stage_frac * hop_span))
                highest_progress = max(highest_progress, computed)
                pct = highest_progress

            if progress_callback:
                label = _NODE_LABELS.get(node_key, node_key.title())
                status_msg = (
                    f"[Hop {depth}/{max_depth} | Step {final_state.get('step_count', 0)}] "
                    f"{label}: {last_step.get('action', '')}"
                )
                progress_callback(node_key, pct, status_msg, final_state)

        return {
            "success": True,
            "state": final_state,
            "final_report": final_state.get("final_report", ""),
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "state": final_state,
            "final_report": final_state.get("final_report", ""),
        }
