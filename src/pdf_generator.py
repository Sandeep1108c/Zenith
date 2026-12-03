"""
PDF Technical Brief Generator for Zenith using FPDF2.
"""
from datetime import datetime
import re
from typing import Any, Dict, List

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def sanitize_text(text: Any) -> str:
    """Sanitize text for standard Helvetica latin-1 rendering in FPDF2."""
    if text is None:
        return ""
    value = str(text)
    replacements = {
        "₹": "Rs.",
        "…": "...",
        "–": "-",
        "—": "-",
        "→": "->",
        "←": "<-",
        "↔": "<->",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "✓": "[OK]",
        "✅": "[OK]",
        "⚠️": "[!]",
        "🔍": "",
        "🌐": "",
        "🧬": "",
        "🛡️": "",
        "🔄": "",
        "📑": "",
        "🚀": "",
        "📊": "",
    }
    for src, dst in replacements.items():
        value = value.replace(src, dst)

    # Break extremely long unbroken URLs/tokens so multi_cell never overflows page width
    value = re.sub(r"(\S{65})(?=\S)", r"\1 ", value)
    return value.encode("latin-1", errors="replace").decode("latin-1")


def _strip_markdown_inline(text: str) -> str:
    """Convert inline markdown links and emphasis markers into clean PDF prose."""
    cleaned = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    return sanitize_text(cleaned).strip()


class ZenithBriefPDF(FPDF):
    """Styled PDF builder for Zenith Autonomous Deep Research Technical Briefs."""

    def __init__(self, generated_at: str):
        super().__init__()
        self.generated_at = generated_at
        self.set_margins(12, 42, 12)
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        # Dark obsidian-navy banner
        self.set_fill_color(14, 18, 28)
        self.rect(0, 0, 210, 32, "F")

        # Gold accent bottom stripe
        self.set_fill_color(201, 162, 39)
        self.rect(0, 31, 210, 1.5, "F")

        # Title
        self.set_xy(12, 8)
        self.set_text_color(245, 208, 97)
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 8, "ZENITH", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Subtitle
        self.set_x(12)
        self.set_text_color(210, 215, 225)
        self.set_font("Helvetica", "", 9)
        self.cell(
            0,
            5,
            "Autonomous Multi-Hop Deep Research Technical Brief",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        self.set_y(40)
        self.set_text_color(25, 28, 35)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 125, 135)
        self.cell(
            0,
            8,
            sanitize_text(
                f"Page {self.page_no()} | Zenith Deep Research Engine | {self.generated_at}"
            ),
            align="C",
        )

    def chapter_title(self, title: str) -> None:
        self.ln(2)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(18, 35, 68)
        self.multi_cell(0, 7, sanitize_text(title))
        y = self.get_y()
        self.set_draw_color(201, 162, 39)
        self.set_line_width(0.6)
        self.line(self.l_margin, y + 1, 210 - self.r_margin, y + 1)
        self.ln(4)
        self.set_text_color(30, 34, 42)

    def subheading(self, title: str) -> None:
        self.ln(1)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(50, 62, 84)
        self.multi_cell(0, 6, sanitize_text(title))
        self.ln(1)
        self.set_text_color(30, 34, 42)

    def body_paragraph(self, text: str) -> None:
        if not text.strip():
            return
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.8)
        self.set_text_color(35, 38, 46)
        self.multi_cell(0, 5.5, _strip_markdown_inline(text))
        self.ln(2)

    def bullet_item(self, text: str, prefix: str = "-") -> None:
        if not text.strip():
            return
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(35, 38, 46)
        self.set_x(self.l_margin + 3)
        self.cell(6, 5.5, sanitize_text(prefix))
        self.set_x(self.l_margin + 9)
        self.multi_cell(self.epw - 9, 5.5, _strip_markdown_inline(text))
        self.ln(0.8)

    def telemetry_grid(self, pairs: List[tuple]) -> None:
        """Render 2-column key-value telemetry summary block."""
        col_w = self.epw / 2.0
        row_h = 8
        for i in range(0, len(pairs), 2):
            self.set_x(self.l_margin)
            for j in range(2):
                if i + j < len(pairs):
                    label, val = pairs[i + j]
                    self.set_fill_color(246, 244, 236)
                    self.set_draw_color(218, 200, 145)
                    self.set_font("Helvetica", "B", 8.5)
                    self.set_text_color(95, 75, 20)
                    txt = sanitize_text(f" {label}: {val}")[:52]
                    self.cell(col_w, row_h, txt, border=1, fill=True)
                else:
                    self.cell(col_w, row_h, "", border=0)
            self.ln(row_h)
        self.ln(4)

    def add_findings_table(self, rows: List[List[str]]) -> None:
        """Render structured findings compact table."""
        if not rows:
            return
        col_widths = [26.0, 78.0, 62.0, 20.0]  # sums to 186mm (210 - 24 margins)
        headers = ["Category", "Verified Claim", "Supporting Evidence", "Conf."]

        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(18, 26, 44)
        self.set_text_color(245, 208, 97)
        for idx, hdr in enumerate(headers):
            self.cell(col_widths[idx], 7.5, hdr, border=1, fill=True, align="C")
        self.ln()

        self.set_font("Helvetica", "", 8)
        self.set_text_color(30, 34, 42)
        for row_idx, row in enumerate(rows[:15]):
            if self.get_y() > 260:
                self.add_page()
            fill = row_idx % 2 == 1
            self.set_fill_color(248, 248, 250) if fill else self.set_fill_color(255, 255, 255)
            self.set_x(self.l_margin)
            cells = [
                sanitize_text(row[0])[:16],
                sanitize_text(row[1])[:54],
                sanitize_text(row[2])[:42],
                sanitize_text(row[3])[:8],
            ]
            for idx, val in enumerate(cells):
                align = "C" if idx in (0, 3) else "L"
                self.cell(col_widths[idx], 7, val, border=1, fill=True, align=align)
            self.ln()
        self.ln(4)

    def render_markdown(self, md_text: str) -> None:
        """Render structured Markdown sections cleanly into PDF layout."""
        lines = (md_text or "").splitlines()
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line == "---":
                continue
            if line.startswith(">"):
                continue
            if line.startswith("# "):
                self.chapter_title(line[2:].strip())
            elif line.startswith("## "):
                self.chapter_title(line[3:].strip())
            elif line.startswith("### "):
                self.subheading(line[4:].strip())
            elif line.startswith("|"):
                # Render markdown table rows cleanly as bullet rows
                cells = [c.strip() for c in line.strip("|").split("|")]
                if all(re.fullmatch(r"[-: ]+", c or "-") for c in cells):
                    continue
                self.bullet_item(" | ".join(cells), prefix=">")
            elif line.startswith("- ") or line.startswith("* "):
                self.bullet_item(line[2:].strip(), prefix="-")
            elif re.match(r"^\d+\.\s+", line):
                match = re.match(r"^(\d+\.)\s+(.*)$", line)
                if match:
                    self.bullet_item(match.group(2), prefix=match.group(1))
            else:
                self.body_paragraph(line)


def _to_dict(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump()
    return {}


def generate_research_pdf(state_or_results: Dict[str, Any]) -> bytes:
    """
    Generate an exportable PDF technical brief from Zenith state or pipeline results.
    """
    state = state_or_results.get("state", state_or_results)
    now_str = datetime.now().strftime("%B %d, %Y %H:%M")

    pdf = ZenithBriefPDF(generated_at=now_str)
    pdf.add_page()

    query = state.get("original_query", "Autonomous Research Query")
    verif = state.get("verification", {})
    sources = [_to_dict(s) for s in state.get("all_search_results", [])]
    findings = [_to_dict(f) for f in state.get("structured_findings", [])]
    cache_stats = state.get("cache_stats", {})

    conf_pct = int(round(float(verif.get("confidence_score", 0.85)) * 100))
    comp_pct = int(round(float(verif.get("completeness_score", 0.85)) * 100))

    pdf.chapter_title(f"Research Topic: {query}")
    pdf.telemetry_grid(
        [
            ("Confidence", f"{conf_pct}% ({verif.get('overall_confidence', 'high').upper()})"),
            ("Completeness", f"{comp_pct}% (Quality {verif.get('data_quality_score', 8)}/10)"),
            ("Recursion Depth", f"{state.get('depth', 0)} / {state.get('max_depth', 3)} hops"),
            ("Chained Steps", f"{state.get('step_count', 0)} steps"),
            ("Verified Sources", f"{len(sources)} unique URLs"),
            ("Semantic Cache", f"{cache_stats.get('hits', 0)} hits / {cache_stats.get('stored', 0)} stored"),
        ]
    )

    final_report = state.get("final_report", "")
    if final_report:
        pdf.render_markdown(final_report)
    else:
        pdf.body_paragraph("No markdown report content was generated.")

    if findings:
        pdf.add_page()
        pdf.chapter_title("Structured Knowledge Extraction Ledger")
        rows = [
            [
                str(f.get("category", "Tech")),
                str(f.get("claim", "")),
                str(f.get("evidence", "")),
                f"{int(round(float(f.get('confidence', 0.8)) * 100))}%",
            ]
            for f in findings
        ]
        pdf.add_findings_table(rows)

    conflicts = verif.get("conflicts_found", [])
    if conflicts:
        pdf.chapter_title("Self-Evaluation & Conflict Resolution")
        for c in conflicts:
            if isinstance(c, dict):
                pdf.bullet_item(
                    f"Issue: {c.get('issue', '')} | Resolution: {c.get('resolution', '')}"
                )

    return bytes(pdf.output())
