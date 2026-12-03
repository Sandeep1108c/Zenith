"""
LLM interface for Zenith powered by the official Google GenAI SDK.
"""
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai

from src.state import SearchResult, StructuredFinding, UnknownTerm

load_dotenv()


def _extract_json(text: str, expected_type: type = dict) -> Any:
    """Extract and parse JSON object or array from model output robustly."""
    if not text:
        raise ValueError("Empty LLM response")

    cleaned = text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    pattern = r"\[[\s\S]*\]" if expected_type is list else r"\{[\s\S]*\}"
    match = re.search(pattern, cleaned)
    candidate = match.group(0) if match else cleaned

    # Remove trailing commas before closing brackets/braces
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    parsed = json.loads(candidate)
    if not isinstance(parsed, expected_type):
        raise ValueError(f"Expected {expected_type.__name__}, got {type(parsed).__name__}")
    return parsed


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ZenithLLM:
    """LLM reasoning engine for query decomposition, synthesis, critic evaluation, and reporting."""

    PRIMARY_MODEL = "gemini-3.5-flash-lite"
    FALLBACK_MODELS = (
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
    )

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None):
        """Initialize Google GenAI client using GOOGLE_API_KEY or GEMINI_API_KEY."""
        resolved_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY not found in environment variables")

        self.client = genai.Client(
            api_key=resolved_key,
            http_options={"timeout": 20000},
        )
        self.model_name = model_name or os.getenv("ZENITH_GEMINI_MODEL") or self.PRIMARY_MODEL
        self._disabled_models: set = set()

    def _generate_text(self, prompt: str, temperature: float = 0.3, json_mode: bool = False) -> str:
        """Call Gemini with automatic model fallback and fast failover on errors/timeouts."""
        candidates = [self.model_name] + [
            m for m in self.FALLBACK_MODELS if m != self.model_name
        ]
        models_to_try = [m for m in candidates if m not in self._disabled_models]
        if not models_to_try:
            self._disabled_models.clear()
            models_to_try = candidates
        last_error: Optional[Exception] = None

        for model in models_to_try:
            for attempt in range(2):
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=(
                            {"temperature": temperature, "response_mime_type": "application/json"}
                            if json_mode
                            else {"temperature": temperature}
                        ),
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    if text:
                        return text
                except Exception as exc:
                    last_error = exc
                    err_upper = str(exc).upper()
                    # Fast failover on missing model, quota, gateway deadline, or socket timeout
                    if any(
                        tok in err_upper
                        for tok in (
                            "404",
                            "NOT_FOUND",
                            "429",
                            "RESOURCE_EXHAUSTED",
                            "504",
                            "DEADLINE_EXCEEDED",
                            "TIMED OUT",
                            "TIMEOUT",
                        )
                    ):
                        self._disabled_models.add(model)
                        break
                    if attempt == 0:
                        time.sleep(0.4)
        raise RuntimeError(f"Gemini generation failed across models: {last_error}")

    def deconstruct_query(
        self,
        query: str,
        original_query: str = "",
        depth: int = 0,
        existing_terms: Optional[List[str]] = None,
    ) -> List[str]:
        """Decompose a complex or ambiguous query into 3-5 focused search vectors."""
        context_note = (
            f"Parent research objective: {original_query}\nCurrent recursion depth: {depth}"
            if original_query and original_query.strip() != query.strip()
            else f"Current recursion depth: {depth}"
        )
        visited_note = (
            f"\nAlready explored concepts (avoid duplicating): {', '.join(existing_terms[:10])}"
            if existing_terms
            else ""
        )

        prompt = f"""You are Zenith's query decomposition planner.
Break down the target query into 3 to 5 specific, non-overlapping web search vectors.

Rules:
- Each search query must be concise, concrete, and directly usable in a search engine.
- Cover distinct angles: technical mechanism, empirical benchmarks/evidence, architecture/implementation, and limitations/trade-offs.
- Return ONLY a valid JSON array of strings, nothing else.

{context_note}{visited_note}
Target Query: {query}"""

        try:
            raw = self._generate_text(prompt, temperature=0.2, json_mode=True)
            sub_queries = _extract_json(raw, list)
            cleaned = [str(q).strip() for q in sub_queries if str(q).strip()]
            return cleaned[:5] if cleaned else [query]
        except Exception as exc:
            print(f"Error deconstructing query: {exc}")
            # Deterministic fallback decomposition
            base = query.strip()
            return [
                base,
                f"{base} architecture implementation details",
                f"{base} benchmarks limitations trade-offs",
            ]

    def analyze_results(
        self,
        query: str,
        original_query: str = "",
        search_results: Optional[List[SearchResult]] = None,
        depth: int = 0,
        max_depth: int = 3,
        visited_terms: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Extract structured claims, technical synthesis, hop utility score,
        and prioritized knowledge gaps from the current hop's search results.
        """
        results = search_results or []
        if not results:
            return {
                "analysis": f"No usable search evidence was retrieved for '{query}' at depth {depth}.",
                "structured_findings": [],
                "unknown_terms": [],
                "hop_utility_score": 0.1,
            }

        visited_set = {t.strip().lower() for t in (visited_terms or []) if t.strip()}
        formatted_sources = "\n\n".join(
            [
                f"[Source {i + 1}] Title: {r.title or r.domain}\nURL: {r.url}\n"
                f"Relevance: {r.score:.2f}\nContent: {r.content[:1200]}"
                for i, r in enumerate(results[:8])
            ]
        )

        gap_instruction = (
            "Identify 2-4 concrete technical terms, sub-systems, protocols, or unresolved questions "
            "that remain insufficiently explained and would deepen understanding if researched recursively."
            if depth < max_depth
            else "We have reached max recursion depth, so return an empty [] array for unknown_terms."
        )

        prompt = f"""You are Zenith's technical knowledge extraction analyst.
Analyze the retrieved evidence for the current hop and extract structured, source-attributed knowledge.

Original Research Objective: {original_query or query}
Current Hop Query: {query}
Recursion Depth: {depth}/{max_depth}
Already Visited Terms (DO NOT repeat these): {', '.join(sorted(visited_set)) or 'None'}

Instructions:
1. Synthesize a concise, factual technical analysis of what the evidence establishes for this hop.
2. Extract 3-6 atomic structured_findings grounded strictly in the provided URLs.
3. {gap_instruction}
4. Score hop_utility_score between 0.0 and 1.0 reflecting how informative and relevant these sources were.

Return ONLY valid JSON matching this schema:
{{
  "analysis": "Clear 2-3 paragraph synthesis with concrete facts.",
  "hop_utility_score": 0.85,
  "structured_findings": [
    {{
      "claim": "Specific factual claim or technical mechanism",
      "evidence": "Direct supporting detail from the source",
      "source_url": "exact URL from provided sources",
      "source_title": "title of source",
      "category": "Architecture|Mechanism|Benchmark|Limitation|Application",
      "confidence": 0.9
    }}
  ],
  "unknown_terms": [
    {{
      "term": "Short concept or sub-topic name",
      "search_query": "Focused search query to investigate this gap",
      "context": "Why resolving this gap strengthens the brief",
      "priority": 4
    }}
  ]
}}

Retrieved Sources:
{formatted_sources}"""

        try:
            raw = self._generate_text(prompt, temperature=0.2, json_mode=True)
            parsed = _extract_json(raw, dict)

            findings: List[StructuredFinding] = []
            for item in parsed.get("structured_findings", []):
                if not isinstance(item, dict) or not item.get("claim"):
                    continue
                findings.append(
                    StructuredFinding(
                        claim=str(item.get("claim", "")).strip(),
                        evidence=str(item.get("evidence", "")).strip(),
                        source_url=str(item.get("source_url", results[0].url)).strip(),
                        source_title=str(item.get("source_title", results[0].title)).strip(),
                        category=str(item.get("category", "Technical")).strip(),
                        confidence=_clamp(float(item.get("confidence", 0.8) or 0.8), 0.0, 1.0),
                        hop_depth=depth,
                    )
                )

            unknowns: List[UnknownTerm] = []
            if depth < max_depth:
                for item in parsed.get("unknown_terms", []):
                    if not isinstance(item, dict) or not item.get("term"):
                        continue
                    term_name = str(item.get("term", "")).strip()
                    if term_name.lower() in visited_set:
                        continue
                    unknowns.append(
                        UnknownTerm(
                            term=term_name,
                            search_query=str(item.get("search_query") or term_name).strip(),
                            context=str(item.get("context", "")).strip()
                            or f"Follow-up investigation from hop {depth}",
                            priority=int(_clamp(float(item.get("priority", 3) or 3), 1, 5)),
                            source_hop=depth,
                        )
                    )

            utility = _clamp(float(parsed.get("hop_utility_score", 0.75) or 0.75), 0.0, 1.0)
            analysis_text = str(parsed.get("analysis", "")).strip()
            if not analysis_text:
                analysis_text = f"Extracted {len(findings)} findings from {len(results)} sources for '{query}'."

            return {
                "analysis": analysis_text,
                "structured_findings": findings,
                "unknown_terms": unknowns,
                "hop_utility_score": utility,
            }
        except Exception as exc:
            print(f"Error parsing analysis for '{query}': {exc}")
            fallback_findings = [
                StructuredFinding(
                    claim=f"Evidence retrieved for {r.query}",
                    evidence=r.content[:260],
                    source_url=r.url,
                    source_title=r.title or r.domain,
                    category="Technical",
                    confidence=_clamp(r.score or 0.7, 0.4, 0.95),
                    hop_depth=depth,
                )
                for r in results[:3]
            ]
            fallback_analysis = (
                f"Synthesized {len(results)} sources for '{query}'. "
                + " ".join(r.content[:220] for r in results[:2])
            )
            return {
                "analysis": fallback_analysis.strip(),
                "structured_findings": fallback_findings,
                "unknown_terms": [],
                "hop_utility_score": 0.6,
            }

    def evaluate_research(
        self,
        original_query: str,
        all_analyses: List[str],
        structured_findings: List[StructuredFinding],
        unknown_terms: List[UnknownTerm],
        sources_count: int,
        depth: int,
        max_depth: int,
    ) -> Dict[str, Any]:
        """Self-evaluate research completeness, confidence, and cross-source conflicts."""
        analyses_text = "\n\n".join(
            [f"[Hop {i}] {a[:700]}" for i, a in enumerate(all_analyses)]
        )
        findings_preview = "\n".join(
            [
                f"- ({f.category}, conf={f.confidence:.2f}) {f.claim} [{f.source_url}]"
                for f in structured_findings[:12]
            ]
        )
        gaps_preview = ", ".join([u.term for u in unknown_terms[:6]]) or "None"

        prompt = f"""You are Zenith's self-evaluation critic.
Assess whether the accumulated evidence thoroughly answers the original query or requires deeper recursive exploration.

Original Query: {original_query}
Current Depth: {depth}/{max_depth}
Total Unique Sources: {sources_count}
Total Structured Findings: {len(structured_findings)}
Open Frontier Knowledge Gaps: {gaps_preview}

Hop Analyses:
{analyses_text}

Sample Extracted Claims:
{findings_preview}

Return ONLY valid JSON:
{{
  "overall_confidence": "high|medium|low",
  "confidence_score": 0.86,
  "completeness_score": 0.84,
  "data_quality_score": 8,
  "conflicts_found": [
    {{
      "issue": "Any discrepancy or nuance observed across sources (or omit if none)",
      "resolution": "How to interpret it"
    }}
  ],
  "knowledge_gaps_remaining": ["gap 1"],
  "should_continue": true,
  "key_takeaways": ["takeaway 1", "takeaway 2", "takeaway 3"]
}}"""

        try:
            raw = self._generate_text(prompt, temperature=0.2, json_mode=True)
            parsed = _extract_json(raw, dict)
            conf_score = _clamp(float(parsed.get("confidence_score", 0.78) or 0.78), 0.0, 1.0)
            comp_score = _clamp(float(parsed.get("completeness_score", 0.75) or 0.75), 0.0, 1.0)
            dq_score = int(_clamp(float(parsed.get("data_quality_score", 8) or 8), 1, 10))
            overall_conf = str(parsed.get("overall_confidence", "medium")).lower()
            if overall_conf not in ("high", "medium", "low"):
                overall_conf = "high" if conf_score >= 0.8 else "medium" if conf_score >= 0.55 else "low"

            return {
                "overall_confidence": overall_conf,
                "confidence_score": round(conf_score, 3),
                "completeness_score": round(comp_score, 3),
                "data_quality_score": dq_score,
                "verified_claims_count": len(structured_findings),
                "sources_count": sources_count,
                "conflicts_found": [
                    c for c in parsed.get("conflicts_found", []) if isinstance(c, dict) and c.get("issue")
                ],
                "knowledge_gaps_remaining": [
                    str(g) for g in parsed.get("knowledge_gaps_remaining", []) if str(g).strip()
                ],
                "should_continue": bool(parsed.get("should_continue", bool(unknown_terms) and depth < max_depth)),
                "key_takeaways": [
                    str(t) for t in parsed.get("key_takeaways", []) if str(t).strip()
                ],
            }
        except Exception as exc:
            print(f"Error in self-evaluation: {exc}")
            conf = 0.82 if sources_count >= 5 else 0.65
            comp = 0.85 if depth >= max_depth or not unknown_terms else 0.68
            return {
                "overall_confidence": "high" if conf >= 0.8 else "medium",
                "confidence_score": conf,
                "completeness_score": comp,
                "data_quality_score": 8 if sources_count >= 4 else 6,
                "verified_claims_count": len(structured_findings),
                "sources_count": sources_count,
                "conflicts_found": [],
                "knowledge_gaps_remaining": [u.term for u in unknown_terms[:4]],
                "should_continue": bool(unknown_terms) and depth < max_depth,
                "key_takeaways": [f.claim for f in structured_findings[:3]],
            }

    def generate_final_report(
        self,
        original_query: str,
        all_analyses: List[str],
        structured_findings: Optional[List[StructuredFinding]] = None,
        all_sources: Optional[List[SearchResult]] = None,
        verification: Optional[Dict[str, Any]] = None,
        depth: int = 0,
        total_steps: int = 0,
    ) -> Dict[str, Any]:
        """
        Synthesize a cited technical brief as both structured JSON and formatted Markdown.
        Includes deterministic synthesis fallback so output is always reliable.
        """
        findings = structured_findings or []
        sources = all_sources or []
        verif = verification or {}

        numbered_sources = "\n".join(
            [
                f"[{i + 1}] {s.title or s.domain or 'Source'} — {s.url} (score={s.score:.2f}, hop={s.hop_depth})"
                for i, s in enumerate(sources[:60])
            ]
        ) or "No external sources indexed."

        url_to_idx = {s.url: i + 1 for i, s in enumerate(sources) if s.url}

        analyses_text = "\n\n".join(
            [f"### Hop {i} Synthesis\n{a[:1500]}" for i, a in enumerate(all_analyses)]
        )

        findings_text = "\n".join(
            [
                f"- [{f.category} | conf={f.confidence:.2f}] {f.claim} — Evidence: {f.evidence[:220]} "
                f"(cite as [{url_to_idx.get(f.source_url, '?')}])"
                for f in findings[:40]
            ]
        )

        prompt = f"""You are Zenith's Principal Research Editor.
Synthesize all multi-hop research findings into an authoritative, publication-grade Technical Brief.

Original Query: {original_query}
Exploration Depth Reached: {depth}
Total Chained Steps Executed: {total_steps}
Self-Evaluation Confidence: {verif.get('confidence_score', 0.85)} ({verif.get('overall_confidence', 'high')})

Multi-Hop Analyses:
{analyses_text}

Structured Knowledge Claims:
{findings_text}

Numbered Verified Sources (cite using [1], [2], etc. matching these numbers):
{numbered_sources}

Return ONLY valid JSON with this exact schema:
{{
  "title": "Descriptive Technical Brief Title",
  "executive_summary": "3-4 sentence authoritative summary directly answering the query with inline citations like [1], [2].",
  "deep_dive_sections": [
    {{
      "heading": "Section Heading (e.g. Architecture & Core Mechanisms)",
      "content": "Detailed multi-paragraph technical analysis with inline [1], [2] citations.",
      "key_points": ["Specific technical takeaway 1 [1]", "Specific technical takeaway 2 [2]"]
    }}
  ],
  "comparative_insights": [
    {{
      "dimension": "Aspect or trade-off compared",
      "finding": "Evidence-backed finding [1]"
    }}
  ],
  "key_recommendations": [
    "Actionable engineering or strategic recommendation backed by evidence [1]"
  ],
  "limitations_and_open_questions": [
    "Remaining uncertainty or boundary condition observed during research"
  ],
  "conclusion": "Concise closing synthesis."
}}

Ensure at least 3 detailed deep_dive_sections and cite sources using [1], [2], etc. strictly matching the numbered list."""

        structured_brief: Dict[str, Any]
        structured_brief = {}
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                raw = self._generate_text(
                    prompt, temperature=0.3 if attempt == 0 else 0.1, json_mode=True
                )
                structured_brief = _extract_json(raw, dict)
                if structured_brief.get("deep_dive_sections") or structured_brief.get("executive_summary"):
                    last_exc = None
                    break
                last_exc = ValueError("Brief JSON missing required sections")
            except Exception as exc:
                last_exc = exc
                print(f"Brief synthesis attempt {attempt + 1} failed: {exc}")
        if last_exc is not None:
            print(f"Error synthesizing structured final brief: {last_exc}")
            structured_brief = self._build_fallback_brief(
                original_query=original_query,
                all_analyses=all_analyses,
                findings=findings,
                verif=verif,
                sources=sources,
            )

        markdown_report = self._format_brief_markdown(
            original_query=original_query,
            brief=structured_brief,
            sources=sources,
            verif=verif,
            depth=depth,
            total_steps=total_steps,
        )

        return {
            "structured_brief": structured_brief,
            "markdown_report": markdown_report,
        }

    def _build_fallback_brief(
        self,
        original_query: str,
        all_analyses: List[str],
        findings: List[StructuredFinding],
        verif: Dict[str, Any],
        sources: Optional[List[SearchResult]] = None,
    ) -> Dict[str, Any]:
        """Deterministic fallback brief built directly from verified hop data (with [n] citations)."""
        url_to_idx = {s.url: i + 1 for i, s in enumerate(sources or []) if s.url}

        def _cite(f: StructuredFinding) -> str:
            n = url_to_idx.get(f.source_url)
            return f" [{n}]" if n else ""

        sections = []
        for idx, analysis in enumerate(all_analyses):
            hop_findings = [f for f in findings if f.hop_depth == idx]
            hop_cites = sorted({url_to_idx[f.source_url] for f in hop_findings if f.source_url in url_to_idx})
            cite_tail = " " + "".join(f"[{n}]" for n in hop_cites[:4]) if hop_cites else ""
            sections.append(
                {
                    "heading": f"Hop {idx} Exploration & Synthesis",
                    "content": analysis + cite_tail,
                    "key_points": [
                        f"{f.claim}{_cite(f)}" for f in hop_findings
                    ][:4],
                }
            )
        if not sections:
            sections.append(
                {
                    "heading": "Research Findings",
                    "content": "Findings compiled from web search and vector memory.",
                    "key_points": [f.claim for f in findings[:5]],
                }
            )

        return {
            "title": f"Technical Brief: {original_query}",
            "executive_summary": (
                all_analyses[0][:600]
                if all_analyses
                else f"Autonomous deep research synthesis for: {original_query}."
            ),
            "deep_dive_sections": sections,
            "comparative_insights": [
                {"dimension": f.category, "finding": f"{f.claim}{_cite(f)}"} for f in findings[:6]
            ],
            "key_recommendations": verif.get("key_takeaways", [])
            or [f.claim for f in findings[:3]],
            "limitations_and_open_questions": verif.get("knowledge_gaps_remaining", [])
            or ["Further domain-specific benchmarking may refine operational thresholds."],
            "conclusion": "Research trajectory completed with source-attributed verification.",
        }

    def _format_brief_markdown(
        self,
        original_query: str,
        brief: Dict[str, Any],
        sources: List[SearchResult],
        verif: Dict[str, Any],
        depth: int,
        total_steps: int,
    ) -> str:
        """Format structured brief JSON + numbered sources into publication-grade Markdown."""
        title = brief.get("title") or f"Technical Brief: {original_query}"
        conf_pct = int(round(float(verif.get("confidence_score", 0.85)) * 100))
        comp_pct = int(round(float(verif.get("completeness_score", 0.85)) * 100))

        lines = [
            f"# {title}",
            "",
            f"> **Query:** {original_query}  ",
            f"> **Confidence:** {conf_pct}% ({verif.get('overall_confidence', 'high').title()}) | "
            f"**Completeness:** {comp_pct}% | **Depth:** {depth} hops | "
            f"**Chained Steps:** {total_steps} | **Verified Sources:** {len(sources)}",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
            brief.get("executive_summary", "Executive summary unavailable."),
            "",
        ]

        for sec in brief.get("deep_dive_sections", []):
            if not isinstance(sec, dict):
                continue
            heading = sec.get("heading", "Technical Findings")
            content = sec.get("content", "")
            key_points = sec.get("key_points", [])
            lines.extend([f"## {heading}", "", content, ""])
            if key_points:
                for kp in key_points:
                    lines.append(f"- {kp}")
                lines.append("")

        comp_insights = brief.get("comparative_insights", [])
        if comp_insights:
            lines.extend(["## Comparative Synthesis", "", "| Dimension | Verified Finding |", "|---|---|"])
            for row in comp_insights:
                if isinstance(row, dict):
                    dim = str(row.get("dimension", "")).replace("|", "/")
                    finding = str(row.get("finding", "")).replace("|", "/")
                    lines.append(f"| {dim} | {finding} |")
            lines.append("")

        recs = brief.get("key_recommendations", [])
        if recs:
            lines.extend(["## Key Engineering & Strategic Recommendations", ""])
            for rec in recs:
                lines.append(f"- {rec}")
            lines.append("")

        limits = brief.get("limitations_and_open_questions", [])
        if limits:
            lines.extend(["## Limitations & Open Questions", ""])
            for lim in limits:
                lines.append(f"- {lim}")
            lines.append("")

        conclusion = brief.get("conclusion", "")
        if conclusion:
            lines.extend(["## Conclusion", "", conclusion, ""])

        lines.extend(["---", "", "## References & Verified Sources", ""])
        if sources:
            for idx, src in enumerate(sources[:25], start=1):
                label = src.title or src.domain or src.url
                cache_tag = " *(Semantic Cache)*" if src.cached else ""
                lines.append(
                    f"{idx}. [{label}]({src.url}) — *Hop {src.hop_depth} | Relevance {src.score:.2f}*{cache_tag}"
                )
        else:
            lines.append("1. No external web sources were recorded for this run.")

        return "\n".join(lines).strip()
