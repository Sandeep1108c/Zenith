"""
Automated unit & integration verification suite for Zenith.
"""
import tempfile
import unittest
from pathlib import Path

from src.graph import run_zenith_pipeline
from src.llm import ZenithLLM
from src.memory import ResearchMemory
from src.pdf_generator import generate_research_pdf
from src.search import TavilySearch, _is_safe_public_url
from src.state import SearchResult, StructuredFinding


class TestZenithComponents(unittest.TestCase):
    def test_memory_semantic_cache_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = ResearchMemory(persist_dir=tmpdir)
            mem.store_research(
                term="LangGraph cyclic state machine orchestration",
                context="LangGraph models multi-actor agent workflows as cyclic graphs with shared typed state.",
                metadata={"depth": 0},
                sources=[{"url": "https://example.com/langgraph", "title": "LangGraph Docs", "score": 0.92}],
            )

            # Exact hit
            self.assertTrue(mem.has_researched("LangGraph cyclic state machine orchestration"))

            # Semantic similarity retrieval
            matches = mem.retrieve_research("LangGraph cyclic state orchestration", n_results=1, min_similarity=0.65)
            self.assertGreaterEqual(len(matches), 1)
            self.assertGreaterEqual(matches[0]["similarity"], 0.65)
            self.assertEqual(len(matches[0]["sources"]), 1)

            # Persistence across fresh instance
            mem2 = ResearchMemory(persist_dir=tmpdir)
            stats = mem2.get_stats()
            self.assertEqual(stats["total_entries"], 1)
            self.assertTrue(mem2.has_researched("LangGraph cyclic state machine orchestration"))

    def test_search_safety_boundaries_and_tavily(self):
        # Safety checks: block local/private targets and non-http schemes
        self.assertFalse(_is_safe_public_url("http://127.0.0.1:8080/admin"))
        self.assertFalse(_is_safe_public_url("http://localhost/secret"))
        self.assertFalse(_is_safe_public_url("http://192.168.1.1/"))
        self.assertFalse(_is_safe_public_url("file:///etc/passwd"))
        self.assertTrue(_is_safe_public_url("https://example.com/article"))

        searcher = TavilySearch()
        results = searcher.search("LangGraph multi-agent cyclic workflow", search_depth="basic", max_results=2)
        self.assertGreater(len(results), 0)
        self.assertTrue(all(isinstance(r, SearchResult) and r.url.startswith("http") for r in results))

    def test_llm_sdk_pipeline_methods(self):
        llm = ZenithLLM()
        sub_queries = llm.deconstruct_query("What is Agentic RAG?")
        self.assertIsInstance(sub_queries, list)
        self.assertGreaterEqual(len(sub_queries), 1)

        sample_results = [
            SearchResult(
                query="Agentic RAG architecture",
                url="https://example.com/agentic-rag",
                title="Agentic RAG Overview",
                content=(
                    "Agentic RAG embeds autonomous planning, tool use, self-reflection, and iterative "
                    "retrieval loops inside a retrieval-augmented generation workflow."
                ),
                score=0.91,
                hop_depth=0,
                domain="example.com",
            )
        ]

        analysis_out = llm.analyze_results(
            query="What is Agentic RAG?",
            original_query="What is Agentic RAG?",
            search_results=sample_results,
            depth=0,
            max_depth=2,
        )
        self.assertIn("analysis", analysis_out)
        self.assertIn("structured_findings", analysis_out)
        self.assertGreater(len(analysis_out["analysis"]), 20)

        verif = llm.evaluate_research(
            original_query="What is Agentic RAG?",
            all_analyses=[analysis_out["analysis"]],
            structured_findings=analysis_out["structured_findings"],
            unknown_terms=analysis_out["unknown_terms"],
            sources_count=1,
            depth=0,
            max_depth=2,
        )
        self.assertIn("confidence_score", verif)
        self.assertIn("completeness_score", verif)

        report_bundle = llm.generate_final_report(
            original_query="What is Agentic RAG?",
            all_analyses=[analysis_out["analysis"]],
            structured_findings=analysis_out["structured_findings"],
            all_sources=sample_results,
            verification=verif,
            depth=1,
            total_steps=6,
        )
        self.assertIn("## Executive Summary", report_bundle["markdown_report"])
        self.assertIn("## References & Verified Sources", report_bundle["markdown_report"])

    def test_pdf_generation(self):
        sample_state = {
            "original_query": "Agentic RAG Verification Query",
            "depth": 2,
            "max_depth": 2,
            "step_count": 12,
            "verification": {
                "overall_confidence": "high",
                "confidence_score": 0.9,
                "completeness_score": 0.88,
                "data_quality_score": 9,
                "conflicts_found": [],
            },
            "cache_stats": {"hits": 2, "misses": 4, "stored": 4},
            "all_search_results": [
                SearchResult(
                    query="Agentic RAG",
                    url="https://example.com/rag",
                    title="Agentic RAG Guide",
                    content="Detailed overview.",
                    score=0.9,
                    domain="example.com",
                )
            ],
            "structured_findings": [
                StructuredFinding(
                    claim="Cyclic graphs allow iterative gap filling",
                    evidence="Self-critic routes back to search when completeness is below threshold.",
                    source_url="https://example.com/rag",
                    source_title="Agentic RAG Guide",
                    category="Architecture",
                    confidence=0.92,
                    hop_depth=0,
                )
            ],
            "final_report": "# Technical Brief: Agentic RAG\n\n## Executive Summary\n\nAgentic RAG uses cyclic loops [1].\n\n## References & Verified Sources\n\n1. [Agentic RAG Guide](https://example.com/rag)",
        }
        pdf_bytes = generate_research_pdf(sample_state)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 1500)

    def test_end_to_end_graph_recursion_and_cache(self):
        query = "How does cyclic LangGraph state orchestration improve Agentic RAG?"
        res1 = run_zenith_pipeline(
            query=query,
            max_depth=1,
            max_steps=30,
            search_depth_mode="basic",
            use_cache=True,
        )
        self.assertTrue(res1["success"], msg=res1.get("error"))
        state1 = res1["state"]
        self.assertGreater(len(state1.get("all_search_results", [])), 0)
        self.assertGreater(len(state1.get("trajectory", [])), 3)
        self.assertIn("References & Verified Sources", res1["final_report"])
        self.assertNotIn("Error:", res1["final_report"])

    def test_fastapi_endpoints(self):
        from fastapi.testclient import TestClient
        from server import app

        client = TestClient(app)

        root_res = client.get("/")
        self.assertEqual(root_res.status_code, 200)
        self.assertIn("Zenith", root_res.text)

        health_res = client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        health_data = health_res.json()
        self.assertEqual(health_data.get("status"), "ok")
        self.assertIn("memory", health_data)

        mem_res = client.get("/api/memory")
        self.assertEqual(mem_res.status_code, 200)
        self.assertIn("total_entries", mem_res.json())

        probe_res = client.get("/api/memory/probe", params={"q": "LangGraph"})
        self.assertEqual(probe_res.status_code, 200)
        self.assertEqual(probe_res.json().get("query"), "LangGraph")
        self.assertIsInstance(probe_res.json().get("matches"), list)

        pdf_res = client.post(
            "/api/export/pdf",
            json={
                "query": "FastAPI Export Smoke Test",
                "final_report": "# Technical Brief: FastAPI Test\n\n## Executive Summary\n\nVerified export [1].\n\n## References & Verified Sources\n\n1. [Example](https://example.com)",
                "all_search_results": [
                    {
                        "title": "Example Source",
                        "url": "https://example.com",
                        "content": "Verified snippet",
                        "score": 0.9,
                        "hop": 1,
                    }
                ],
                "structured_findings": [],
                "verification_report": {"coverage_score": 0.9, "passed": True},
                "trajectory": [],
                "current_step": 3,
                "current_hop": 1,
            },
        )
        self.assertEqual(pdf_res.status_code, 200)
        self.assertEqual(pdf_res.headers.get("content-type"), "application/pdf")
        self.assertTrue(pdf_res.content.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
