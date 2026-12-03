"""
Interactive Streamlit UI and Plotly analytics components for Zenith.
Modeled on the Obsidian & Gold glassmorphic design system from MSME Copilot.
"""
import html
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PLOTLY_THEME = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#e5e5e5", "family": "Inter, sans-serif"},
    "xaxis": {
        "gridcolor": "rgba(201,162,39,0.12)",
        "zerolinecolor": "rgba(201,162,39,0.25)",
    },
    "yaxis": {
        "gridcolor": "rgba(201,162,39,0.12)",
        "zerolinecolor": "rgba(201,162,39,0.25)",
    },
}

_PIPELINE_NODES = [
    ("deconstruct", "🔍", "Decomposer", "Search Vectors"),
    ("search", "🌐", "Web Crawler", "Tavily + BS4 + Cache"),
    ("analyze", "🧬", "Extractor", "Structured Claims"),
    ("evaluate", "🛡️", "Self-Critic", "Gap & Confidence Eval"),
    ("recurse", "🔄", "Backtracker", "Recursive Hop Loop"),
    ("finalize", "📑", "Synthesizer", "Cited Technical Brief"),
]

_NODE_ORDER = {key: idx for idx, (key, _, _, _) in enumerate(_PIPELINE_NODES)}


def _as_dict(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump()
    return {}


def render_langgraph_pipeline(
    active_node: str,
    progress: float,
    status: str,
    state: Dict[str, Any] = None,
) -> None:
    """Render the 6-node animated LangGraph cyclic state machine visualizer."""
    active_idx = _NODE_ORDER.get(active_node, 0)
    cols = st.columns(6)

    for idx, (key, emoji, name, desc) in enumerate(_PIPELINE_NODES):
        with cols[idx]:
            if progress >= 1.0:
                status_icon = "✅"
                card_class = "agent-card complete"
            elif key == active_node:
                status_icon = "🔄"
                card_class = "agent-card active"
            elif idx < active_idx:
                status_icon = "✅"
                card_class = "agent-card complete"
            else:
                status_icon = "⏳"
                card_class = "agent-card"

            st.markdown(
                f"""
                <div class="{card_class}" style="animation-delay: {idx * 0.08}s">
                    <span class="agent-emoji">{emoji}</span>
                    <div class="agent-name">{name}</div>
                    <div class="agent-desc">{desc}</div>
                    <div class="agent-status">{status_icon}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.progress(min(max(float(progress), 0.0), 1.0))

    snapshot = state or {}
    sources_count = len(snapshot.get("all_search_results", []))
    findings_count = len(snapshot.get("structured_findings", []))
    steps_count = snapshot.get("step_count", 0)
    depth = snapshot.get("depth", 0)
    cache_hits = snapshot.get("cache_stats", {}).get("hits", 0)

    st.markdown(
        f'<p class="status-text">{html.escape(status)} &nbsp;•&nbsp; '
        f'Hop {depth} &nbsp;|&nbsp; Steps: {steps_count} &nbsp;|&nbsp; '
        f'Sources: {sources_count} &nbsp;|&nbsp; Claims: {findings_count} &nbsp;|&nbsp; '
        f'Cache Hits: {cache_hits}</p>',
        unsafe_allow_html=True,
    )


def render_telemetry_cards(state: Dict[str, Any]) -> None:
    """Render 6 executive telemetry cards in a responsive 3x2 grid without truncation."""
    verif = state.get("verification", {})
    sources = state.get("all_search_results", [])
    cache_stats = state.get("cache_stats", {})

    conf_pct = int(round(float(verif.get("confidence_score", 0.0)) * 100))
    comp_pct = int(round(float(verif.get("completeness_score", 0.0)) * 100))
    depth = state.get("depth", 0)
    max_depth = state.get("max_depth", 3)
    steps = state.get("step_count", 0)
    hits = cache_stats.get("hits", 0)

    cards = [
        ("Confidence", f"{conf_pct}%", str(verif.get("overall_confidence", "medium")).upper(), "#22c55e"),
        ("Completeness", f"{comp_pct}%", f"Quality {verif.get('data_quality_score', 8)}/10", "#9acd32"),
        ("Hops Executed", f"{depth}/{max_depth}", "Cyclic Depth", "#f5d061"),
        ("Chained Steps", f"{steps}", f"Cap {state.get('max_steps', 50)}", "#f5d061"),
        ("Verified Sources", f"{len(sources)}", "Deduplicated URLs", "#d4a574"),
        ("Cache Hits", f"{hits}", f"{cache_stats.get('stored', 0)} Stored", "#38bdf8"),
    ]

    cards_html = ""
    for label, value, sublabel, accent in cards:
        cards_html += f"""
        <div style="
            background: linear-gradient(145deg, rgba(24, 24, 26, 0.94) 0%, rgba(15, 15, 17, 0.94) 100%);
            border: 1px solid rgba(201, 162, 39, 0.22);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            min-width: 0;
        ">
            <div style="color: #b0a090; font-size: 0.82rem; font-weight: 500; margin-bottom: 0.25rem;">
                {html.escape(label)}
            </div>
            <div style="color: #f5d061; font-size: 1.7rem; font-weight: 700; line-height: 1.2;">
                {html.escape(value)}
            </div>
            <div style="color: {accent}; font-size: 0.78rem; font-weight: 600; margin-top: 0.3rem;">
                ↑ {html.escape(sublabel)}
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div style="
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.5rem;
        ">
            {cards_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources_sidebar(sources: List[Any]) -> None:
    """Render verified sources in the sidebar with clickable links and scores."""
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<h4 style="color: #f5d061; margin-bottom: 0.4rem;">📚 Verified Sources</h4>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption(f"✓ {len(sources)} unique sources indexed")

    for idx, raw_src in enumerate(sources[:15], start=1):
        src = _as_dict(raw_src)
        title = html.escape((src.get("title") or src.get("domain") or "Source")[:38])
        url = html.escape(src.get("url", "#"))
        score = float(src.get("score", 0.0) or 0.0)
        hop = src.get("hop_depth", 0)
        cached_badge = " ⚡" if src.get("cached") else ""

        st.sidebar.markdown(
            f"""
            <div style="
                background: rgba(201, 162, 39, 0.09);
                padding: 0.55rem 0.75rem;
                border-radius: 8px;
                margin-bottom: 0.45rem;
                border-left: 3px solid #c9a227;
                font-size: 0.8rem;
            ">
                <a href="{url}" target="_blank" style="color: #f5d061; text-decoration: none; font-weight: 500;">
                    {idx}. {title}{cached_badge}
                </a>
                <div style="color: #8f8f8f; font-size: 0.72rem; margin-top: 2px;">
                    Hop {hop} &nbsp;•&nbsp; Relevance {score:.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_structured_knowledge(state: Dict[str, Any]) -> None:
    """Render extracted structured claims, evidence cards, and knowledge gaps."""
    findings = [_as_dict(f) for f in state.get("structured_findings", [])]
    visited = state.get("visited_terms", [])
    remaining_gaps = [_as_dict(u) for u in state.get("unknown_terms", [])]

    st.markdown(
        '<h3 style="color: #f5d061; margin-bottom: 1rem;">🧬 Extracted Knowledge Claims</h3>',
        unsafe_allow_html=True,
    )

    if findings:
        df = pd.DataFrame(
            [
                {
                    "Hop": f.get("hop_depth", 0),
                    "Category": f.get("category", "Technical"),
                    "Claim": f.get("claim", ""),
                    "Confidence": round(float(f.get("confidence", 0.8)) * 100, 1),
                    "Source": f.get("source_title") or f.get("source_url", ""),
                }
                for f in findings
            ]
        )
        st.dataframe(df, width="stretch", hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        for idx, f in enumerate(findings, start=1):
            conf_val = float(f.get("confidence", 0.8))
            badge = "🟢" if conf_val >= 0.8 else "🟡" if conf_val >= 0.6 else "🔴"
            claim_title = f.get("claim", "Claim")
            with st.expander(
                f"{badge} [{f.get('category', 'Technical')}] {claim_title[:85]}"
            ):
                st.markdown(f"**Claim:** {claim_title}")
                st.markdown(f"**Supporting Evidence:** {f.get('evidence', 'N/A')}")
                st.progress(min(max(conf_val, 0.0), 1.0))
                src_url = f.get("source_url", "#")
                src_title = f.get("source_title") or src_url
                st.markdown(
                    f"**Attribution:** [{src_title}]({src_url}) *(Hop {f.get('hop_depth', 0)} • Confidence {int(conf_val * 100)}%)*"
                )
    else:
        st.info("No structured claims extracted yet.")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            '<h4 style="color: #9acd32;">✅ Explored Trajectory Nodes</h4>',
            unsafe_allow_html=True,
        )
        for term in visited:
            st.markdown(f"- `{term}`")
    with col2:
        st.markdown(
            '<h4 style="color: #f5d061;">🧭 Remaining Frontier Queue</h4>',
            unsafe_allow_html=True,
        )
        if remaining_gaps:
            for gap in remaining_gaps:
                st.markdown(
                    f"- **{gap.get('term', '')}** *(Priority {gap.get('priority', 3)}/5)* — {gap.get('context', '')}"
                )
        else:
            st.success("All queued knowledge gaps resolved within exploration budget.")


def render_trajectory_analytics(state: Dict[str, Any]) -> None:
    """Render Plotly trajectory charts, domain breakdown, and step trace."""
    trajectory = [_as_dict(s) for s in state.get("trajectory", [])]
    sources = [_as_dict(s) for s in state.get("all_search_results", [])]
    backtrack_log = state.get("backtrack_log", [])

    st.markdown(
        '<h3 style="color: #f5d061; margin-bottom: 1rem;">🧭 Chained Exploration Trajectory</h3>',
        unsafe_allow_html=True,
    )

    if trajectory:
        traj_df = pd.DataFrame(trajectory)

        col1, col2 = st.columns(2)
        with col1:
            fig_steps = go.Figure()
            fig_steps.add_trace(
                go.Bar(
                    x=traj_df["step_id"],
                    y=traj_df["results_count"],
                    name="Items / Results",
                    marker_color="#c9a227",
                )
            )
            conf_series = traj_df["confidence"].fillna(0.0) * 100.0
            fig_steps.add_trace(
                go.Scatter(
                    x=traj_df["step_id"],
                    y=conf_series,
                    name="Confidence / Utility (%)",
                    yaxis="y2",
                    mode="lines+markers",
                    line=dict(color="#f5d061", width=2.5),
                    marker=dict(size=7),
                )
            )
            fig_steps.update_layout(
                **PLOTLY_THEME,
                title="Step-by-Step Throughput & Confidence Progression",
                xaxis_title="Chained Step ID",
                yaxis_title="Artifacts / Results Count",
                yaxis2=dict(
                    title="Confidence (%)",
                    overlaying="y",
                    side="right",
                    range=[0, 105],
                    gridcolor="rgba(0,0,0,0)",
                ),
                height=380,
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_steps, width="stretch")

        with col2:
            if sources:
                src_df = pd.DataFrame(sources)
                src_df["domain_label"] = src_df["domain"].replace("", "web-source")
                domain_counts = (
                    src_df.groupby("domain_label")
                    .agg(sources=("url", "count"), avg_score=("score", "mean"))
                    .reset_index()
                    .sort_values("sources", ascending=False)
                    .head(8)
                )
                fig_dom = px.pie(
                    domain_counts,
                    values="sources",
                    names="domain_label",
                    hole=0.52,
                    color_discrete_sequence=[
                        "#f5d061",
                        "#c9a227",
                        "#d4a574",
                        "#b8860b",
                        "#daa520",
                        "#9a7b2c",
                        "#705b24",
                        "#4a3c18",
                    ],
                )
                fig_dom.update_layout(
                    **PLOTLY_THEME,
                    title="Verified Source Domain Distribution",
                    height=380,
                    annotations=[
                        dict(
                            text=f"{len(sources)}<br>URLs",
                            x=0.5,
                            y=0.5,
                            font_size=14,
                            font_color="#f5d061",
                            showarrow=False,
                        )
                    ],
                )
                st.plotly_chart(fig_dom, width="stretch")
            else:
                st.info("No source domain telemetry available.")

        st.markdown("#### 📜 Execution Trace Ledger")
        display_cols = [
            c
            for c in [
                "step_id",
                "node",
                "depth",
                "action",
                "status",
                "results_count",
                "cache_hits",
                "backtracked",
                "timestamp",
                "detail",
            ]
            if c in traj_df.columns
        ]
        st.dataframe(traj_df[display_cols], width="stretch", hide_index=True)

    if backtrack_log:
        st.markdown("#### ↩️ Dynamic Backtracking Events")
        for event in backtrack_log:
            st.warning(event)


def render_critic_verification(state: Dict[str, Any]) -> None:
    """Render self-evaluation metrics, conflicts, takeaways, and full source bibliography."""
    verif = state.get("verification", {})
    sources = [_as_dict(s) for s in state.get("all_search_results", [])]

    overall_conf = str(verif.get("overall_confidence", "medium")).lower()
    conf_score = int(round(float(verif.get("confidence_score", 0.75)) * 100))
    dq_score = verif.get("data_quality_score", 8)
    verified_claims = verif.get("verified_claims_count", len(state.get("structured_findings", [])))

    badge_map = {
        "high": ("🟢", "#22c55e", "High Confidence"),
        "medium": ("🟡", "#eab308", "Medium Confidence"),
        "low": ("🔴", "#ef4444", "Low Confidence"),
    }
    emoji, color, label = badge_map.get(overall_conf, ("⚪", "#a0a0a0", "Evaluated"))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div style="background: linear-gradient(145deg, rgba(25,25,25,0.9), rgba(15,15,15,0.9));
                        padding: 1.4rem; border-radius: 16px; text-align: center;
                        border: 1px solid {color}55;">
                <div style="font-size: 2rem;">{emoji}</div>
                <div style="color: #b0a090; font-size: 0.85rem; margin-top: 0.4rem;">Critic Verdict</div>
                <div style="color: {color}; font-size: 1.25rem; font-weight: 700;">{label} ({conf_score}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div style="background: linear-gradient(145deg, rgba(25,25,25,0.9), rgba(15,15,15,0.9));
                        padding: 1.4rem; border-radius: 16px; text-align: center;
                        border: 1px solid rgba(201,162,39,0.35);">
                <div style="font-size: 2rem;">📊</div>
                <div style="color: #b0a090; font-size: 0.85rem; margin-top: 0.4rem;">Evidence Quality</div>
                <div style="color: #f5d061; font-size: 1.4rem; font-weight: 700;">{dq_score}/10</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div style="background: linear-gradient(145deg, rgba(25,25,25,0.9), rgba(15,15,15,0.9));
                        padding: 1.4rem; border-radius: 16px; text-align: center;
                        border: 1px solid rgba(100,140,60,0.4);">
                <div style="font-size: 2rem;">✅</div>
                <div style="color: #b0a090; font-size: 0.85rem; margin-top: 0.4rem;">Attributed Claims</div>
                <div style="color: #9acd32; font-size: 1.4rem; font-weight: 700;">{verified_claims}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    takeaways = verif.get("key_takeaways", [])
    if takeaways:
        st.markdown("#### 🎯 Critic Key Takeaways")
        for tk in takeaways:
            st.markdown(f"- {tk}")

    conflicts = verif.get("conflicts_found", [])
    if conflicts:
        st.markdown("#### ⚠️ Cross-Source Nuances & Conflicts")
        for conflict in conflicts:
            if isinstance(conflict, dict):
                st.warning(
                    f"**Issue:** {conflict.get('issue', '')}\n\n"
                    f"**Resolution:** {conflict.get('resolution', '')}"
                )

    st.markdown("#### 🔗 Source Bibliography & Excerpts")
    for idx, src in enumerate(sources, start=1):
        title = src.get("title") or src.get("domain") or "Source"
        with st.expander(
            f"[{idx}] {title} — Score {float(src.get('score', 0.0)):.2f} (Hop {src.get('hop_depth', 0)})"
        ):
            st.markdown(f"**URL:** {src.get('url', '')}")
            st.markdown(f"**Search Vector:** `{src.get('query', '')}`")
            st.markdown(src.get("content", "")[:900])


def render_semantic_cache_tab(memory_client: Any) -> None:
    """Render ChromaDB / Persistent Vector Store inspector and live similarity probe."""
    stats = memory_client.get_stats()

    st.markdown(
        '<h3 style="color: #f5d061; margin-bottom: 1rem;">🧠 Trajectory-Level Semantic Vector Store</h3>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Cached Vectors", stats.get("total_entries", 0))
    with c2:
        st.metric("Session Cache Hits", stats.get("session_hits", 0))
    with c3:
        st.metric("Session Misses", stats.get("session_misses", 0))
    with c4:
        st.metric("Storage Dir", stats.get("persist_dir", "./chroma_db"))

    st.caption(f"Active Backend: **{stats.get('backend_type', 'Vector Store')}**")

    st.markdown("#### 🔎 Live Semantic Similarity Probe")
    probe_query = st.text_input(
        "Test semantic cache lookup against stored vectors",
        placeholder="e.g., LangGraph cyclic workflow state management",
        key="semantic_probe_input",
    )
    if probe_query:
        matches = memory_client.retrieve_research(
            probe_query, n_results=5, min_similarity=0.35
        )
        if matches:
            for m in matches:
                st.markdown(
                    f"- **{m.get('term', '')}** — Similarity: `{m.get('similarity', 0):.4f}` "
                    f"*(Model: {m.get('embedding_model', 'unknown')})*"
                )
        else:
            st.info("No cached vectors matched above 0.35 similarity.")

    entries = stats.get("entries", [])
    if entries:
        st.markdown("#### 📦 Persisted Cache Ledger")
        st.dataframe(pd.DataFrame(entries), width="stretch", hide_index=True)
    else:
        st.info("Semantic cache is currently empty. Run a research query to populate vector memory.")
