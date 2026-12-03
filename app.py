"""
Zenith — Agentic Autonomous Deep Research System
Streamlit Web Application (evolved from MSME Copilot / Dhanda AI)
"""
import time
from typing import Any, Dict

import streamlit as st

st.set_page_config(
    page_title="Zenith — Autonomous Deep Research",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.graph import run_zenith_pipeline
from src.nodes import memory_client
from src.pdf_generator import generate_research_pdf
from src.ui_components import (
    render_critic_verification,
    render_langgraph_pipeline,
    render_semantic_cache_tab,
    render_sources_sidebar,
    render_structured_knowledge,
    render_telemetry_cards,
    render_trajectory_analytics,
)

PRESET_QUERIES = [
    "How does Agentic RAG with cyclic LangGraph state machines improve multi-hop reasoning over naive RAG?",
    "Compare INT8 vs AWQ/GPTQ 4-bit quantization trade-offs for edge LLM deployment on embedded ARM hardware",
    "Analyze Gowin FPGA SDRAM arbitration strategies for real-time 640x480 HDMI scanout and DMA blitting",
]


st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    * { font-family: 'Inter', sans-serif; }
    code, pre { font-family: 'JetBrains Mono', monospace !important; }

    .stApp {
        background: linear-gradient(135deg, #090909 0%, #101012 45%, #0c0c0e 80%, #080808 100%);
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    .main-header {
        background: linear-gradient(135deg, rgba(18, 18, 22, 0.96) 0%, rgba(28, 23, 14, 0.95) 100%);
        backdrop-filter: blur(20px);
        padding: 2.2rem 2.6rem;
        border-radius: 20px;
        margin-bottom: 1.8rem;
        text-align: center;
        box-shadow: 0 10px 42px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(212, 165, 116, 0.22);
        border: 1px solid rgba(201, 162, 39, 0.32);
        position: relative;
        overflow: hidden;
        animation: fadeInDown 0.7s ease-out;
    }

    .main-header::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #c9a227, #f5d061, #c9a227, transparent);
    }

    .main-header h1 {
        font-size: 2.55rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(135deg, #f5d061 0%, #c9a227 50%, #d4a574 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.6px;
    }

    .main-header p {
        font-size: 1.05rem;
        color: #b7a992;
        margin-top: 0.6rem;
        font-weight: 300;
    }

    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-22px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes goldGlow {
        0%, 100% { box-shadow: 0 0 8px rgba(201, 162, 39, 0.3); }
        50% { box-shadow: 0 0 24px rgba(245, 208, 97, 0.55); }
    }

    .agent-card {
        background: linear-gradient(145deg, rgba(24, 24, 26, 0.92) 0%, rgba(14, 14, 16, 0.92) 100%);
        padding: 1rem 0.7rem;
        border-radius: 15px;
        text-align: center;
        min-height: 132px;
        border: 1px solid rgba(201, 162, 39, 0.16);
        transition: all 0.3s ease;
        animation: fadeInUp 0.5s ease-out;
    }

    .agent-card.active {
        animation: goldGlow 1.8s ease-in-out infinite;
        border-color: rgba(245, 208, 97, 0.85);
    }

    .agent-card.complete {
        background: linear-gradient(145deg, rgba(28, 40, 24, 0.9) 0%, rgba(16, 26, 14, 0.9) 100%);
        border-color: rgba(115, 185, 85, 0.5);
    }

    .agent-emoji { font-size: 2rem; display: block; margin-bottom: 0.4rem; }
    .agent-name { font-weight: 600; color: #f5d061; font-size: 0.9rem; margin-bottom: 0.2rem; }
    .agent-desc { font-size: 0.72rem; color: #8c8c94; line-height: 1.25; }
    .agent-status { margin-top: 0.45rem; font-size: 1.05rem; }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(24, 24, 26, 0.92) 0%, rgba(16, 16, 18, 0.92) 100%);
        padding: 1rem 1.2rem;
        border-radius: 14px;
        border: 1px solid rgba(201, 162, 39, 0.18);
    }
    [data-testid="stMetricLabel"] { color: #b0a090 !important; font-size: 0.82rem !important; }
    [data-testid="stMetricValue"] { color: #f5d061 !important; font-size: 1.65rem !important; font-weight: 700 !important; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(20, 20, 22, 0.85);
        padding: 7px;
        border-radius: 12px;
        border: 1px solid rgba(201, 162, 39, 0.14);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 9px;
        color: #a6a6ae;
        font-weight: 500;
        padding: 10px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #c9a227 0%, #d4a574 100%) !important;
        color: #090909 !important;
        font-weight: 600 !important;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #c9a227 0%, #d4a574 50%, #c9a227 100%);
        color: #090909;
        border: none;
        border-radius: 12px;
        font-weight: 600;
        box-shadow: 0 4px 18px rgba(201, 162, 39, 0.35);
    }

    .welcome-section {
        background: linear-gradient(145deg, rgba(201, 162, 39, 0.08) 0%, rgba(16, 16, 18, 0.95) 100%);
        border-radius: 18px;
        padding: 2rem;
        border: 1px solid rgba(201, 162, 39, 0.24);
        animation: fadeInUp 0.6s ease-out;
    }

    .feature-card {
        background: linear-gradient(145deg, rgba(24, 22, 18, 0.92) 0%, rgba(16, 15, 13, 0.92) 100%);
        border-radius: 15px;
        padding: 1.35rem;
        border: 1px solid rgba(201, 162, 39, 0.2);
        height: 100%;
    }
    .feature-icon { font-size: 2rem; margin-bottom: 0.7rem; }
    .feature-title { color: #f5d061; font-weight: 600; font-size: 1.05rem; margin-bottom: 0.4rem; }
    .feature-desc { color: #9a9aa2; font-size: 0.88rem; line-height: 1.45; }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(18, 18, 20, 0.96) 0%, rgba(13, 13, 15, 0.96) 100%);
        border-radius: 18px !important;
        padding: 1.5rem !important;
        border: 1px solid rgba(201, 162, 39, 0.22) !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] h1,
    [data-testid="stVerticalBlockBorderWrapper"] h2,
    [data-testid="stVerticalBlockBorderWrapper"] h3 { color: #f5d061; }
    [data-testid="stVerticalBlockBorderWrapper"] p,
    [data-testid="stVerticalBlockBorderWrapper"] li { color: #d0d0d6; line-height: 1.68; }

    .success-banner {
        background: linear-gradient(135deg, rgba(46, 60, 36, 0.95) 0%, rgba(30, 42, 22, 0.95) 100%);
        color: #cfe4b2;
        padding: 1rem 1.5rem;
        border-radius: 14px;
        text-align: center;
        margin: 1rem 0 1.5rem 0;
        font-weight: 500;
        border: 1px solid rgba(110, 160, 70, 0.35);
    }

    .status-text {
        color: #b7a992;
        font-size: 0.88rem;
        text-align: center;
        padding: 0.5rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c0c0e 0%, #111114 50%, #09090b 100%);
        border-right: 1px solid rgba(201, 162, 39, 0.16);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #f5d061 !important;
    }
    a { color: #f5d061 !important; }
</style>
""",
    unsafe_allow_html=True,
)


def _set_preset_query(preset: str) -> None:
    st.session_state["zenith_query_input"] = preset


def render_header() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>🔭 Zenith — Autonomous Deep Research Engine</h1>
            <p>
                LangGraph Cyclic State Machine &nbsp;•&nbsp; Multi-Hop Web Exploration &nbsp;•&nbsp;
                Trajectory Semantic Vector Cache &nbsp;•&nbsp; Self-Evaluating Technical Briefs
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="welcome-section">
            <h2 style="color: #f5d061; margin-top: 0;">✨ Autonomous Multi-Hop Deep Research</h2>
            <p style="color: #b7a992; font-size: 1.03rem; margin-bottom: 0;">
                Built as the autonomous research evolution of <strong>MSME Copilot</strong>, Zenith decomposes ambiguous technical questions into focused search vectors, crawls live sources, self-evaluates knowledge gaps, backtracks across unproductive branches, and synthesizes cited technical briefs exportable as Markdown and PDF.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("🔄", "Cyclic LangGraph Loop", "Recursive exploration with frontier queue, priority scheduling, and backtracking."),
        ("🧠", "Semantic Vector Cache", "Trajectory-level persistent embedding memory eliminates redundant searches."),
        ("🛡️", "Self-Critic Verification", "Automated completeness scoring, claim attribution, and conflict detection."),
        ("📑", "Markdown & PDF Briefs", "Publication-ready technical briefs with inline citations and source ledger."),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <div class="feature-title">{title}</div>
                    <div class="feature-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### ⚡ Quick-Select Preset Deep Research Queries")
    for idx, preset in enumerate(PRESET_QUERIES):
        st.button(
            f"📌 {preset}",
            key=f"preset_btn_{idx}",
            on_click=_set_preset_query,
            args=(preset,),
            width="stretch",
        )


def main() -> None:
    render_header()

    if "zenith_query_input" not in st.session_state:
        st.session_state["zenith_query_input"] = PRESET_QUERIES[0]
    if "zenith_results" not in st.session_state:
        st.session_state["zenith_results"] = None
    if "zenith_running" not in st.session_state:
        st.session_state["zenith_running"] = False

    with st.sidebar:
        st.markdown("### 🎯 Research Objective")
        query = st.text_area(
            "Research Query",
            key="zenith_query_input",
            height=110,
            placeholder="Enter a complex or ambiguous technical research question...",
        )

        st.markdown("---")
        st.markdown("### ⚙️ Exploration Boundaries")

        max_depth = st.slider(
            "Max Recursion Depth (Hops)",
            min_value=1,
            max_value=5,
            value=2,
            help="Maximum recursive pivots into discovered knowledge gaps.",
        )

        max_steps = st.slider(
            "Max Chained Steps (Safety Cap)",
            min_value=10,
            max_value=60,
            value=50,
            step=5,
            help="Upper execution boundary across all chained LangGraph steps.",
        )

        search_mode = st.selectbox(
            "Tavily Search Mode",
            options=["advanced", "basic"],
            index=0,
        )

        with st.expander("🌐 Domain Filters (Optional)"):
            include_raw = st.text_input(
                "Include Domains (comma-separated)",
                placeholder="e.g., arxiv.org, github.com",
            )
            exclude_raw = st.text_input(
                "Exclude Domains (comma-separated)",
                placeholder="e.g., pinterest.com",
            )

        st.markdown("---")
        st.markdown("### 🧠 Semantic Vector Cache")
        use_cache = st.toggle("Enable Trajectory Semantic Cache", value=True)
        cache_stats = memory_client.get_stats()
        st.caption(
            f"📦 **{cache_stats['total_entries']}** cached vectors "
            f"({cache_stats['backend_type']})"
        )
        if st.button("🗑️ Clear Vector Cache", width="stretch"):
            memory_client.clear_all()
            st.toast("Semantic vector cache cleared.")
            st.rerun()

        st.markdown("---")
        can_run = bool(query and query.strip())
        run_clicked = st.button(
            "🚀 Launch Deep Research",
            type="primary",
            disabled=not can_run,
            width="stretch",
        )

        if st.session_state["zenith_results"]:
            state = st.session_state["zenith_results"].get("state", {})
            sources = state.get("all_search_results", [])
            if sources:
                render_sources_sidebar(sources)

    if run_clicked and can_run:
        st.session_state["zenith_running"] = True
        st.session_state["zenith_results"] = None

        include_domains = [d.strip() for d in include_raw.split(",") if d.strip()]
        exclude_domains = [d.strip() for d in exclude_raw.split(",") if d.strip()]

        st.markdown("### 🔬 LangGraph Cyclic Execution Pipeline")
        pipeline_placeholder = st.empty()

        def update_ui(
            node_name: str,
            progress: float,
            status_msg: str,
            snapshot_state: Dict[str, Any],
        ) -> None:
            with pipeline_placeholder.container():
                render_langgraph_pipeline(node_name, progress, status_msg, snapshot_state)
            time.sleep(0.05)

        with st.spinner("Executing multi-hop autonomous research..."):
            result = run_zenith_pipeline(
                query=query.strip(),
                max_depth=max_depth,
                max_steps=max_steps,
                search_depth_mode=search_mode,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                use_cache=use_cache,
                progress_callback=update_ui,
            )

        st.session_state["zenith_results"] = result
        st.session_state["zenith_running"] = False

        if result.get("success"):
            st.markdown(
                '<div class="success-banner">🎉 Deep Research Complete! Cited Technical Brief & Trajectory Ready Below.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.error(f"Research run failed: {result.get('error', 'Unknown error')}")

    if st.session_state["zenith_results"] and not st.session_state["zenith_running"]:
        res = st.session_state["zenith_results"]
        state = res.get("state", {})
        final_report = res.get("final_report", "")

        render_telemetry_cards(state)
        st.markdown("<br>", unsafe_allow_html=True)

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "📜 Cited Technical Brief",
                "🧬 Structured Knowledge & Claims",
                "🧭 Exploration Trajectory & Analytics",
                "🛡️ Self-Evaluation & Critic",
                "🧠 ChromaDB Semantic Cache",
            ]
        )

        with tab1:
            if final_report:
                with st.container(border=True):
                    st.markdown(final_report)

                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        "📄 Download Technical Brief (.md)",
                        data=final_report,
                        file_name="zenith_technical_brief.md",
                        mime="text/markdown",
                        width="stretch",
                    )
                with col2:
                    try:
                        pdf_bytes = generate_research_pdf(state)
                        st.download_button(
                            "📑 Download Technical Brief (.pdf)",
                            data=pdf_bytes,
                            file_name="zenith_technical_brief.pdf",
                            mime="application/pdf",
                            width="stretch",
                        )
                    except Exception as exc:
                        st.error(f"PDF export failed: {exc}")
            else:
                st.warning("No technical brief was produced.")

        with tab2:
            render_structured_knowledge(state)

        with tab3:
            render_trajectory_analytics(state)

        with tab4:
            render_critic_verification(state)

        with tab5:
            render_semantic_cache_tab(memory_client)

    elif not st.session_state["zenith_running"]:
        render_welcome()
        with st.expander("🧠 Inspect Persisted Semantic Vector Store"):
            render_semantic_cache_tab(memory_client)


if __name__ == "__main__":
    main()
