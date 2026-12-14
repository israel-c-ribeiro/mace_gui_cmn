"""
Page registry so any view can jump to another page (``st.switch_page`` needs
the ``st.Page`` object when pages are defined from callables).
"""

from __future__ import annotations

import streamlit as st

_REGISTRY_KEY = "_pages"


def register(pages: dict[str, "st.Page"]) -> None:
    st.session_state[_REGISTRY_KEY] = pages


def pages() -> dict[str, "st.Page"]:
    return st.session_state.get(_REGISTRY_KEY, {})


SECTIONS: list[tuple[str, list[str]]] = [
    ("nav.section.workspace", ["home", "structure", "run", "batch", "jobs"]),
    ("nav.section.deliver", ["scripts"]),
    ("nav.section.assist", ["assistant", "about"]),
]


def go(name: str) -> None:
    pages = st.session_state.get(_REGISTRY_KEY, {})
    page = pages.get(name)
    if page is not None:
        st.switch_page(page)
