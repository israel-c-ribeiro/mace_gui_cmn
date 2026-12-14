"""
Two-way binding between Streamlit widgets and plain dicts in session state.

Why: a widget rendered with ``value=store[field]`` and no ``key`` changes its
identity every time the default changes, so every *second* user edit is lost.
Binding the widget to a stable key and syncing through ``on_change`` avoids
that, and keeps the *Run* page and *Script Studio* perfectly in step.
"""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st


def bind(widget: Callable[..., Any], store: dict[str, Any], field: str, key: str,
         cast: Callable[[Any], Any] | None = None, **kwargs: Any) -> Any:
    """Render *widget* bound to ``store[field]`` under a stable session key.

    The widget's value parameter (``value`` / ``default`` / ``index``) must
    **not** be passed — the session key carries it.
    """
    # Always seed from the store: the store is the source of truth (``_sync``
    # keeps it current), and a widget rendered on another page gets a new
    # identity, so the value left under *key* by the previous page is stale.
    st.session_state[key] = store[field]

    def _sync() -> None:
        v = st.session_state.get(key)
        if v is None:  # e.g. segmented control deselected → keep previous
            return
        store[field] = cast(v) if cast else v

    return widget(key=key, on_change=_sync, **kwargs)


def push(store: dict[str, Any], updates: dict[str, Any], prefix: str) -> None:
    """Apply *updates* to *store* and to already-initialised widget keys.

    Call this **before** the bound widgets are rendered in the current run
    (e.g. from a preset button placed above the form).
    """
    store.update(updates)
    for field, value in updates.items():
        key = f"{prefix}{field}"
        if key in st.session_state:
            st.session_state[key] = value
