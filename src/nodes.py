"""
LangGraph node implementations and routing logic for Zenith.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List

from src.llm import ZenithLLM
from src.memory import ResearchMemory
from src.search import TavilySearch
from src.state import (
    SearchResult,
    StructuredFinding,
    TrajectoryStep,
    UnknownTerm,
    ZenithState,
)

# Shared runtime clients
search_client = TavilySearch()
llm_client = ZenithLLM()
memory_client = ResearchMemory()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def _extract_message_text(msg: Any) -> str:
    """Safely extract content from either a LangChain BaseMessage or a dict."""
    if isinstance(msg, dict):
        return str(msg.get("content", ""))
    return str(getattr(msg, "content", ""))


def _extract_message_role(msg: Any) -> str:
    """Safely extract role/type from either a LangChain BaseMessage or a dict."""
    if isinstance(msg, dict):
        return str(msg.get("role", ""))
    return str(getattr(msg, "type", ""))


def _make_step(
    step_id: int,
    node: str,
    depth: int,
    action: str,
    detail: str,
    status: str = "success",
    confidence: float = 0.0,
    cache_hits: int = 0,
    results_count: int = 0,
    backtracked: bool = False,
) -> Dict[str, Any]:
    return TrajectoryStep(
        step_id=step_id,
        node=node,
        depth=depth,
        action=action,
        detail=detail,
        status=status,
        confidence=confidence,
        cache_hits=cache_hits,
        results_count=results_count,
        backtracked=backtracked,
        timestamp=_utc_now(),
    ).model_dump()


def deconstruct_query_node(state: ZenithState) -> Dict[str, Any]:
    """Node 1: Decompose current query into focused, non-overlapping search vectors."""
    current_query = state["current_query"]
    depth = state.get("depth", 0)
    print(f"\n🔍 [Depth {depth}] Deconstructing query: {current_query}")

    sub_queries = llm_client.deconstruct_query(
        query=current_query,
        original_query=state.get("original_query", current_query),
        depth=depth,
        existing_terms=state.get("visited_terms", []),
    )

    print(f"✓ Generated {len(sub_queries)} search vectors")
    for idx, sq in enumerate(sub_queries, 1):
        print(f"  {idx}. {sq}")

    trajectory = list(state.get("trajectory", []))
    step_count = state.get("step_count", 0) + 1
    trajectory.append(
        _make_step(
            step_id=step_count,
            node="deconstruct",
            depth=depth,
            action=f"Decomposed '{current_query[:50]}'",
            detail=f"Generated {len(sub_queries)} search vectors: {'; '.join(sub_queries[:3])}",
            results_count=len(sub_queries),
        )
    )

    return {
        "sub_queries": sub_queries,
        "step_count": step_count,
        "trajectory": trajectory,
        "messages": [
            {
                "role": "system",
                "content": f"[Depth {depth}] Generated {len(sub_queries)} sub-queries for '{current_query}'",
            }
        ],
    }


def search_node(state: ZenithState) -> Dict[str, Any]:
    """Node 2: Execute semantic cache lookups, Tavily searches, and BS4 crawling."""
    sub_queries = state.get("sub_queries", [])
    depth = state.get("depth", 0)
    use_cache = state.get("use_cache", True)
    search_mode = state.get("search_depth_mode", "advanced")
    include_domains = state.get("include_domains") or None
    exclude_domains = state.get("exclude_domains") or None
    max_steps = state.get("max_steps", 50)

    print(f"\n🌐 [Depth {depth}] Executing search across {len(sub_queries)} vectors...")

    hop_results: List[SearchResult] = []
    accumulated_results: List[SearchResult] = list(state.get("all_search_results", []))
    seen_urls = {r.url for r in accumulated_results if r.url}

    trajectory = list(state.get("trajectory", []))
    step_count = state.get("step_count", 0)
    cache_stats = dict(state.get("cache_stats", {"hits": 0, "misses": 0, "stored": 0}))

    missed_queries: List[Dict[str, Any]] = []
    for query in sub_queries:
        if step_count >= max_steps - 3:
            print("⚠️  Approaching max chained step safety boundary; halting further searches.")
            break

        step_count += 1
        if use_cache and memory_client.has_researched(query):
            cached_entries = memory_client.retrieve_research(query, n_results=1)
            if cached_entries:
                entry = cached_entries[0]
                sim = entry.get("similarity", 1.0)
                print(f"  ⚡ Semantic cache hit ({sim:.2f}): {query}")
                cache_stats["hits"] = cache_stats.get("hits", 0) + 1

                cached_sources = entry.get("sources", [])
                if cached_sources:
                    for src in cached_sources:
                        sr = SearchResult(
                            query=query,
                            url=src.get("url", "cached://semantic-memory"),
                            title=src.get("title", f"Cached: {query}"),
                            content=src.get("content", entry.get("content", "")),
                            raw_excerpt=src.get("raw_excerpt", ""),
                            score=float(src.get("score", sim) or sim),
                            hop_depth=depth,
                            cached=True,
                            domain=src.get("domain", "semantic-cache"),
                        )
                        hop_results.append(sr)
                        if sr.url and sr.url not in seen_urls:
                            seen_urls.add(sr.url)
                            accumulated_results.append(sr)
                else:
                    sr = SearchResult(
                        query=query,
                        url=f"cached://{entry.get('term', query)[:40]}",
                        title=f"Cached Research: {entry.get('term', query)}",
                        content=entry.get("content", ""),
                        score=float(sim),
                        hop_depth=depth,
                        cached=True,
                        domain="semantic-cache",
                    )
                    hop_results.append(sr)
                    if sr.url not in seen_urls:
                        seen_urls.add(sr.url)
                        accumulated_results.append(sr)

                trajectory.append(
                    _make_step(
                        step_id=step_count,
                        node="search",
                        depth=depth,
                        action=f"Cache Hit: {query[:45]}",
                        detail=f"Semantic match similarity={sim:.2f}; reused cached findings.",
                        status="cached",
                        cache_hits=1,
                        results_count=len(cached_sources) or 1,
                    )
                )
                continue

        cache_stats["misses"] = cache_stats.get("misses", 0) + 1
        print(f"  🔎 Searching web: {query}")
        missed_queries.append({"query": query, "step_id": step_count})

    if missed_queries:
        def _run_one_search(q: str) -> List[SearchResult]:
            return search_client.search(
                query=q,
                search_depth=search_mode,
                max_results=3,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                hop_depth=depth,
                crawl_short_snippets=(search_mode == "advanced"),
            )

        with ThreadPoolExecutor(max_workers=min(4, len(missed_queries))) as pool:
            search_batches = list(
                pool.map(_run_one_search, [item["query"] for item in missed_queries])
            )

        for item, results in zip(missed_queries, search_batches):
            query = item["query"]
            hop_results.extend(results)

            for r in results:
                if r.url and r.url not in seen_urls:
                    seen_urls.add(r.url)
                    accumulated_results.append(r)

            if results:
                combined_content = "\n\n".join(
                    [f"[{r.title}] ({r.url})\n{r.content[:700]}" for r in results]
                )
                memory_client.store_research(
                    term=query,
                    context=combined_content,
                    metadata={"depth": depth, "original_query": state.get("original_query", "")},
                    sources=[r.model_dump() for r in results],
                )
                cache_stats["stored"] = cache_stats.get("stored", 0) + 1

            trajectory.append(
                _make_step(
                    step_id=item["step_id"],
                    node="search",
                    depth=depth,
                    action=f"Web Search: {query[:45]}",
                    detail=f"Retrieved {len(results)} sources ({search_mode} mode).",
                    status="success" if results else "warning",
                    cache_hits=0,
                    results_count=len(results),
                )
            )

    print(
        f"✓ Hop collected {len(hop_results)} results "
        f"(total unique sources: {len(accumulated_results)})"
    )

    return {
        "search_results": hop_results,
        "all_search_results": accumulated_results,
        "step_count": step_count,
        "trajectory": trajectory,
        "cache_stats": cache_stats,
        "messages": [
            {
                "role": "system",
                "content": f"[Depth {depth}] Collected {len(hop_results)} search results",
            }
        ],
    }


def analyze_node(state: ZenithState) -> Dict[str, Any]:
    """Node 3: Extract structured knowledge, score hop utility, and maintain frontier queue."""
    depth = state.get("depth", 0)
    max_depth = state.get("max_depth", 3)
    current_query = state["current_query"]
    print(f"\n🧬 [Depth {depth}/{max_depth}] Extracting structured knowledge...")

    analysis_result = llm_client.analyze_results(
        query=current_query,
        original_query=state.get("original_query", current_query),
        search_results=state.get("search_results", []),
        depth=depth,
        max_depth=max_depth,
        visited_terms=state.get("visited_terms", []),
    )

    hop_analysis = analysis_result["analysis"]
    new_findings: List[StructuredFinding] = analysis_result.get("structured_findings", [])
    discovered_terms: List[UnknownTerm] = analysis_result.get("unknown_terms", [])
    hop_utility = float(analysis_result.get("hop_utility_score", 0.75))

    print(f"✓ Synthesis ready (utility={hop_utility:.2f}, findings={len(new_findings)})")

    # Accumulate analyses and deduplicated structured findings
    all_analyses = list(state.get("all_analyses", []))
    all_analyses.append(hop_analysis)

    existing_findings = list(state.get("structured_findings", []))
    seen_claims = {f.claim.strip().lower() for f in existing_findings}
    for finding in new_findings:
        key = finding.claim.strip().lower()
        if key and key not in seen_claims:
            seen_claims.add(key)
            existing_findings.append(finding)

    # Backtracking check: low utility on a recursive branch triggers branch deprioritization
    backtrack_log = list(state.get("backtrack_log", []))
    backtracked = False
    if depth > 0 and (hop_utility < 0.35 or len(state.get("search_results", [])) == 0):
        backtracked = True
        msg = (
            f"Backtracked from '{current_query}' at depth {depth} "
            f"(utility={hop_utility:.2f}, results={len(state.get('search_results', []))})"
        )
        backtrack_log.append(msg)
        print(f"  ↩️  {msg}")
        for term_obj in discovered_terms:
            term_obj.priority = 1

    # Merge new knowledge gaps into preserved frontier queue
    visited_norm = {t.strip().lower() for t in state.get("visited_terms", [])}
    visited_norm.add(current_query.strip().lower())

    frontier: List[UnknownTerm] = []
    frontier_names = set()

    for existing_gap in state.get("unknown_terms", []):
        norm = existing_gap.term.strip().lower()
        if norm not in visited_norm and norm not in frontier_names:
            frontier.append(existing_gap)
            frontier_names.add(norm)

    added_count = 0
    for gap in discovered_terms:
        norm = gap.term.strip().lower()
        if norm not in visited_norm and norm not in frontier_names:
            frontier.append(gap)
            frontier_names.add(norm)
            added_count += 1

    frontier.sort(key=lambda item: item.priority, reverse=True)

    if added_count:
        print(f"  🔎 Queued {added_count} new knowledge gaps (frontier size: {len(frontier)})")
    else:
        print(f"  ✓ No new gaps queued (frontier size: {len(frontier)})")

    trajectory = list(state.get("trajectory", []))
    step_count = state.get("step_count", 0) + 1
    trajectory.append(
        _make_step(
            step_id=step_count,
            node="analyze",
            depth=depth,
            action=f"Extracted {len(new_findings)} claims",
            detail=f"Utility={hop_utility:.2f}; queued {added_count} gaps (frontier={len(frontier)}).",
            status="backtracked" if backtracked else "success",
            confidence=hop_utility,
            results_count=len(new_findings),
            backtracked=backtracked,
        )
    )

    return {
        "analysis": hop_analysis,
        "all_analyses": all_analyses,
        "structured_findings": existing_findings,
        "unknown_terms": frontier,
        "backtrack_log": backtrack_log,
        "hop_utility_score": hop_utility,
        "step_count": step_count,
        "trajectory": trajectory,
        "messages": [{"role": "assistant", "content": hop_analysis}],
    }


def evaluate_node(state: ZenithState) -> Dict[str, Any]:
    """Node 4: Self-evaluate completeness, confidence, and cross-source consistency."""
    depth = state.get("depth", 0)
    max_depth = state.get("max_depth", 3)
    print(f"\n🛡️  [Depth {depth}/{max_depth}] Running self-evaluation critic...")

    verification = llm_client.evaluate_research(
        original_query=state["original_query"],
        all_analyses=state.get("all_analyses", []),
        structured_findings=state.get("structured_findings", []),
        unknown_terms=state.get("unknown_terms", []),
        sources_count=len(state.get("all_search_results", [])),
        depth=depth,
        max_depth=max_depth,
    )

    conf = verification.get("confidence_score", 0.0)
    comp = verification.get("completeness_score", 0.0)
    print(
        f"✓ Critic verdict: confidence={conf:.2f} ({verification.get('overall_confidence')}), "
        f"completeness={comp:.2f}"
    )

    trajectory = list(state.get("trajectory", []))
    step_count = state.get("step_count", 0) + 1
    trajectory.append(
        _make_step(
            step_id=step_count,
            node="evaluate",
            depth=depth,
            action=f"Critic: {verification.get('overall_confidence', 'medium').upper()}",
            detail=f"Confidence={conf:.2f}, Completeness={comp:.2f}, Quality={verification.get('data_quality_score', 8)}/10",
            confidence=float(conf),
            results_count=len(state.get("structured_findings", [])),
        )
    )

    return {
        "verification": verification,
        "step_count": step_count,
        "trajectory": trajectory,
    }


def recursive_search_node(state: ZenithState) -> Dict[str, Any]:
    """Node 5: Pop highest-priority gap from frontier while preserving remaining queue."""
    frontier = sorted(
        state.get("unknown_terms", []),
        key=lambda item: item.priority,
        reverse=True,
    )
    if not frontier:
        return {}

    next_term = frontier[0]
    remaining_frontier = frontier[1:]
    next_depth = state.get("depth", 0) + 1

    print(f"\n🔄 Recursing to depth {next_depth}: {next_term.term} (priority {next_term.priority}/5)")
    print(f"  Context: {next_term.context}")

    visited = list(state.get("visited_terms", []))
    visited.append(next_term.term)

    trajectory = list(state.get("trajectory", []))
    step_count = state.get("step_count", 0) + 1
    trajectory.append(
        _make_step(
            step_id=step_count,
            node="recurse",
            depth=next_depth,
            action=f"Pivot -> {next_term.term[:45]}",
            detail=f"Priority {next_term.priority}/5; {len(remaining_frontier)} backup branches retained.",
            results_count=len(remaining_frontier),
        )
    )

    return {
        "current_query": next_term.search_query or next_term.term,
        "visited_terms": visited,
        "unknown_terms": remaining_frontier,
        "depth": next_depth,
        "sub_queries": [],
        "search_results": [],
        "step_count": step_count,
        "trajectory": trajectory,
        "messages": [
            {
                "role": "system",
                "content": f"Recursing to depth {next_depth} for: {next_term.term}",
            }
        ],
    }


def should_continue_research(state: ZenithState) -> str:
    """Conditional edge enforcing safety boundaries and completeness thresholds."""
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 50)
    depth = state.get("depth", 0)
    max_depth = state.get("max_depth", 3)
    frontier = state.get("unknown_terms", [])
    verification = state.get("verification", {})
    completeness = float(verification.get("completeness_score", 0.0) or 0.0)

    if step_count >= max_steps - 2:
        print(f"\n⚠️  Step safety boundary reached ({step_count}/{max_steps}), finalizing...")
        return "finalize"

    if depth >= max_depth:
        print(f"\n⚠️  Max depth reached ({depth}/{max_depth}), finalizing...")
        return "finalize"

    if frontier and completeness < 0.92:
        print(
            f"\n➡️  Continuing recursive exploration "
            f"(frontier={len(frontier)}, completeness={completeness:.2f})"
        )
        return "recurse"

    print(f"\n✓ Research sufficiency achieved at depth {depth} (completeness={completeness:.2f})")
    return "finalize"


def finalize_report_node(state: ZenithState) -> Dict[str, Any]:
    """Node 6: Synthesize cited technical brief and structured executive payload."""
    print("\n📝 Synthesizing final cited technical brief...")

    all_analyses = list(state.get("all_analyses", []))
    if not all_analyses:
        # Safely read message contents without dict-subscripting BaseMessage objects
        for msg in state.get("messages", []):
            role = _extract_message_role(msg)
            content = _extract_message_text(msg)
            if role in ("assistant", "ai") and content:
                all_analyses.append(content)
        if state.get("analysis") and state["analysis"] not in all_analyses:
            all_analyses.append(state["analysis"])

    step_count = state.get("step_count", 0) + 1
    report_bundle = llm_client.generate_final_report(
        original_query=state["original_query"],
        all_analyses=all_analyses,
        structured_findings=state.get("structured_findings", []),
        all_sources=state.get("all_search_results", []),
        verification=state.get("verification", {}),
        depth=state.get("depth", 0),
        total_steps=step_count,
    )

    markdown_report = report_bundle["markdown_report"]
    structured_brief = report_bundle["structured_brief"]

    trajectory = list(state.get("trajectory", []))
    trajectory.append(
        _make_step(
            step_id=step_count,
            node="finalize",
            depth=state.get("depth", 0),
            action="Synthesized Technical Brief",
            detail=f"Compiled {len(markdown_report)} chars with {len(state.get('all_search_results', []))} verified sources.",
            confidence=float(state.get("verification", {}).get("confidence_score", 0.85)),
            results_count=len(state.get("all_search_results", [])),
        )
    )

    print(f"✓ Technical brief ready ({len(markdown_report)} characters)")

    return {
        "final_report": markdown_report,
        "structured_brief": structured_brief,
        "step_count": step_count,
        "trajectory": trajectory,
        "messages": [{"role": "assistant", "content": "Final technical brief generated"}],
    }
