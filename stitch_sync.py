"""
Helper script to generate and sync Zenith's minimal 3-pane workspace UI
in Google Stitch via the Stitch MCP JSON-RPC endpoint.
"""
import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

STITCH_URL = "https://stitch.googleapis.com/mcp"
STITCH_API_KEY = os.getenv("STITCH_API_KEY", "")
if not STITCH_API_KEY:
    raise SystemExit("Set STITCH_API_KEY in your environment before running stitch_sync.py")
OUT_DIR = Path(__file__).resolve().parent / "stitch_design"


def call_mcp_tool(
    name: str,
    arguments: Dict[str, Any],
    req_id: int = 1,
    timeout: int = 180,
) -> Dict[str, Any]:
    headers = {
        "X-Goog-Api-Key": STITCH_API_KEY,
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    resp = requests.post(STITCH_URL, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"Stitch MCP error on {name}: {data['error']}")
    result = data.get("result", {})
    if result.get("isError"):
        raise RuntimeError(f"Stitch tool error on {name}: {result}")
    return result


def extract_structured(result: Dict[str, Any]) -> Dict[str, Any]:
    structured = result.get("structuredContent")
    if isinstance(structured, dict) and structured:
        return structured
    for item in result.get("content", []):
        if item.get("type") == "text":
            try:
                parsed = json.loads(item["text"])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return result


def find_file_name(obj: Any, target_key: str) -> Optional[str]:
    """Recursively locate html_code / screenshot resource names in Stitch responses."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower().replace("_", "") == target_key.lower().replace("_", ""):
                if isinstance(v, dict) and v.get("name"):
                    return str(v["name"])
            found = find_file_name(v, target_key)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_file_name(item, target_key)
            if found:
                return found
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Creating Stitch project...")
    proj_res = extract_structured(
        call_mcp_tool(
            "create_project",
            {"title": "Zenith — Minimal Deep Research Workspace"},
            req_id=10,
            timeout=30,
        )
    )
    proj_name = proj_res.get("name", "")
    project_id = proj_name.split("/")[-1] if "/" in proj_name else proj_name
    print(f"   Project created: {proj_name} (id={project_id})")

    prompt = (
        "Design a calm, high-density, ultra-minimal AI Deep Research desktop workspace web app called 'Zenith', "
        "combining Linear's monochromatic zinc precision, Perplexity's source-grounded citation chips, and Claude's clean artifact drawer. "
        "Color palette: Zinc-950 (#09090B) primary background, Zinc-900 (#121215) sidebars, Zinc-800 (#27272A) subtle 1px hairline borders, "
        "clean crisp white (#F4F4F5) typography, muted zinc (#A1A1AA) secondary text, and restrained Emerald (#10B981) active indicators. No heavy gradients or gold glow. "
        "Typography: Inter for UI, Newsreader serif for technical brief headings, JetBrains Mono with tabular numbers for telemetry metrics. "
        "Layout: Full-viewport 3-pane workspace: "
        "(1) Left Control Rail (260px): Zenith minimal logo + v2.0 badge, '+ New Research' button, segmented Recursion Depth selector (1..5 hops), "
        "Max Chained Steps slider (10..60), Search Mode pill toggle (Advanced/Basic), Domain Filters accordion, Semantic Vector Cache toggle with '22 vectors' counter badge & Clear action, and Explored Trajectory tree. "
        "(2) Center Research Stage: Top minimal bar with Dark/Paper-Light theme toggle, centered Command Input bar with auto-expanding prompt textarea, Cmd+Enter hint, 'Run Research' button, and 3 compact preset query pills; "
        "below it a collapsible live 'Thought Accordion' developer trace showing the 6 LangGraph cyclic stages (Decomposer, Web Crawler, Extractor, Self-Critic, Backtracker, Synthesizer) with step timestamps and cache-hit badges; "
        "and below that a clean editorial Technical Brief article canvas with 'Copy Markdown', 'Download .md', and 'Download .pdf' action buttons and inline clickable [1], [2] citation pills. "
        "(3) Right Context Drawer (340px): Segmented inspector tabs for 'Sources', 'Claims', 'Critic & Telemetry' (6 compact metric tiles: Confidence, Completeness, Quality/10, Hops, Steps, Cache Hits), and 'Vector Memory' similarity probe."
    )

    print("2. Generating minimal 3-pane screen via Stitch...")
    screen_res: Dict[str, Any] = {}
    try:
        raw_gen = call_mcp_tool(
            "generate_screen_from_text",
            {
                "projectId": project_id,
                "prompt": prompt,
                "deviceType": "DESKTOP",
                "modelId": "GEMINI_3_5_FLASH_LITE",
            },
            req_id=11,
            timeout=180,
        )
        screen_res = extract_structured(raw_gen)
    except Exception as exc:
        print(f"   generate_screen_from_text returned/timed out ({exc}); polling list_screens...")
        for attempt in range(10):
            time.sleep(15)
            listed = extract_structured(
                call_mcp_tool("list_screens", {"projectId": project_id}, req_id=20 + attempt, timeout=30)
            )
            screens = listed.get("screens", [])
            if screens:
                screen_res = screens[0]
                break

    info_bundle = {"project": proj_res, "screen": screen_res}

    # If screen_res only has project/outputComponents, check list_screens as well
    html_file_name = find_file_name(screen_res, "htmlCode")
    shot_file_name = find_file_name(screen_res, "screenshot")

    if (not html_file_name or not shot_file_name) and project_id:
        listed = extract_structured(
            call_mcp_tool("list_screens", {"projectId": project_id}, req_id=99, timeout=30)
        )
        info_bundle["listed_screens"] = listed
        if not html_file_name:
            html_file_name = find_file_name(listed, "htmlCode")
        if not shot_file_name:
            shot_file_name = find_file_name(listed, "screenshot")

    (OUT_DIR / "project_info.json").write_text(
        json.dumps(info_bundle, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if html_file_name:
        print(f"3. Downloading HTML asset: {html_file_name}")
        html_dl = extract_structured(
            call_mcp_tool("download_file", {"name": html_file_name}, req_id=101, timeout=60)
        )
        html_text = html_dl.get("html") or ""
        if html_text:
            (OUT_DIR / "stitch_screen.html").write_text(html_text, encoding="utf-8")
            print(f"   Saved stitch_screen.html ({len(html_text)} chars)")
    else:
        print("   Warning: No htmlCode file handle returned by Stitch.")

    if shot_file_name:
        print(f"4. Downloading PNG preview: {shot_file_name}")
        img_dl = extract_structured(
            call_mcp_tool("download_file", {"name": shot_file_name}, req_id=102, timeout=60)
        )
        img_b64 = img_dl.get("image") or ""
        if img_b64:
            raw_png = base64.b64decode(img_b64)
            (OUT_DIR / "stitch_preview.png").write_bytes(raw_png)
            print(f"   Saved stitch_preview.png ({len(raw_png)} bytes)")
    else:
        print("   Warning: No screenshot file handle returned by Stitch.")

    print("Done! Stitch sync complete.")


if __name__ == "__main__":
    main()
