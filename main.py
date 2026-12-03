"""
CLI and programmatic entry point for Zenith — Autonomous Deep Research System.
"""
import argparse
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.graph import run_zenith_pipeline
from src.pdf_generator import generate_research_pdf

load_dotenv()


def run_research(
    query: str,
    max_depth: int = 3,
    max_steps: int = 50,
    search_depth_mode: str = "advanced",
    use_cache: bool = True,
    save_outputs: bool = False,
    output_md: str = "research_report.md",
    output_pdf: str = "research_report.pdf",
) -> str:
    """
    Execute the Zenith cyclic research pipeline and return the final Markdown brief.
    """
    print("=" * 80)
    print("🔭 ZENITH - Agentic Autonomous Deep Research System")
    print("=" * 80)
    print(f"\n📋 Query: {query}")
    print(f"🔢 Max Depth: {max_depth} | Step Cap: {max_steps} | Cache: {'ON' if use_cache else 'OFF'}\n")

    result = run_zenith_pipeline(
        query=query,
        max_depth=max_depth,
        max_steps=max_steps,
        search_depth_mode=search_depth_mode,
        use_cache=use_cache,
    )

    if not result.get("success"):
        error_msg = result.get("error", "Unknown pipeline failure")
        print(f"\n❌ Research pipeline error: {error_msg}")
        return f"Error: {error_msg}"

    state = result.get("state", {})
    report = result.get("final_report", "")
    verif = state.get("verification", {})
    cache_stats = state.get("cache_stats", {})

    print("\n" + "=" * 80)
    print("✅ RESEARCH COMPLETE")
    print(
        f"   Hops: {state.get('depth', 0)}/{max_depth} | "
        f"Chained Steps: {state.get('step_count', 0)} | "
        f"Sources: {len(state.get('all_search_results', []))} | "
        f"Claims: {len(state.get('structured_findings', []))} | "
        f"Confidence: {verif.get('confidence_score', 0.0):.2f} | "
        f"Cache Hits: {cache_stats.get('hits', 0)}"
    )
    print("=" * 80)

    if save_outputs and report:
        Path(output_md).write_text(report, encoding="utf-8")
        pdf_bytes = generate_research_pdf(state)
        Path(output_pdf).write_bytes(pdf_bytes)
        print(f"💾 Markdown brief saved to: {output_md}")
        print(f"📑 PDF brief saved to:      {output_pdf}")

    return report


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zenith — Autonomous Multi-Hop Deep Research Engine"
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Research query to investigate",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=int(os.getenv("MAX_SEARCH_DEPTH", "3")),
        help="Maximum recursive exploration depth (default: 3)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum chained LangGraph steps safety boundary (default: 50)",
    )
    parser.add_argument(
        "--mode",
        choices=["advanced", "basic"],
        default="advanced",
        help="Tavily search depth mode (default: advanced)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable semantic vector cache lookup for this run",
    )
    parser.add_argument(
        "--out-md",
        default="research_report.md",
        help="Output Markdown file path",
    )
    parser.add_argument(
        "--out-pdf",
        default="research_report.pdf",
        help="Output PDF file path",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    query = (
        " ".join(args.query).strip()
        if args.query
        else "What is Agentic RAG and how does cyclic graph orchestration improve multi-hop retrieval?"
    )

    report = run_research(
        query=query,
        max_depth=args.depth,
        max_steps=args.max_steps,
        search_depth_mode=args.mode,
        use_cache=not args.no_cache,
        save_outputs=True,
        output_md=args.out_md,
        output_pdf=args.out_pdf,
    )

    print("\n" + "=" * 80)
    print("📊 FINAL TECHNICAL BRIEF")
    print("=" * 80)
    print(report)


if __name__ == "__main__":
    main()
