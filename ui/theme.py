"""JobShield Neo-Brutalism Design System — CSS Injector.

Reads style.css at import time, collapses it into a single-line <style> block,
and injects it via st.markdown(unsafe_allow_html=True). The single-line approach
prevents Streamlit's Markdown parser from breaking the HTML block at newlines.
"""
import re
from pathlib import Path

import streamlit as st

_CSS_PATH = Path(__file__).parent / "style.css"
_RAW_CSS = _CSS_PATH.read_text(encoding="utf-8")

# Collapse to one line: strip comments, collapse whitespace, remove newlines.
# This guarantees Streamlit never breaks the HTML block.
_COLLAPSED = re.sub(r"/\*.*?\*/", "", _RAW_CSS, flags=re.DOTALL)  # strip comments
_COLLAPSED = re.sub(r"\s+", " ", _COLLAPSED).strip()  # collapse whitespace

NEO_BRUTALISM_CSS = f"<style>{_COLLAPSED}</style>"


def inject_neo_brutalism_theme() -> None:
    """Inject the JobShield Neo-Brutalism stylesheet into the Streamlit page."""
    st.markdown(NEO_BRUTALISM_CSS, unsafe_allow_html=True)
