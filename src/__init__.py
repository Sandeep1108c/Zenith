"""
Zenith - Agentic RAG System
A high-performance blueprint for Agentic RAG with recursive research capabilities
"""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

__version__ = "0.1.0"
