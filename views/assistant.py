"""Assistant — chat with Claude about the workspace; every tool call becomes an action card."""

from __future__ import annotations

import streamlit as st

from modules import assistant as A
from modules import jobs, state, ui
from modules.i18n import t
from views import nav

_QUICK = {
    "explain": "assistant.quick.explain",
    "suggest": "assistant.quick.suggest",
    "converge": "assistant.quick.converge",
    "slurm": "assistant.quick.slurm",
}


def _credentials_panel() -> bool:
    """Render the key / status panel; return True when a client can be built."""
    key, source = A.api_key_source()
    ok = source != "none"
    label = t(f"assistant.key.source.{source}")
    with st.expander(f"🔑 {t('assistant.key.title')} · {label}", expanded=not ok):
        st.markdown(t("assistant.key.body"))
        c1, c2 = st.columns([3, 1])
        with c1:
            typed = st.text_input(t("assistant.key.input"), type="password", key="assistant_key_input",
                                  placeholder="sk-ant-…", label_visibility="collapsed")
        with c2:
            if st.button(t("common.apply"), key="assistant_key_apply", width="stretch"):
                A.set_session_key(typed)
                st.rerun()
        st.caption(t("assistant.key.privacy"))
    return ok


def _action_card(ev: dict) -> None:
    card = ev["card"]
    tone = "ok" if card.get("ok", True) else "bad"
    with st.container(border=True):
        st.markdown(
            f"<div style='display:flex;gap:.5rem;align-items:center;flex-wrap:wrap'>"
            f"{ui.pill(t('assistant.action'), tone)}<b>{ui._esc(card['title'])}</b>"
            f"<span style='font-family:var(--cmn-font-mono);font-size:.74rem;color:var(--cmn-muted)'>{ui._esc(ev['tool'])}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if card.get("body"):
            st.markdown(card["body"])
        if card.get("code"):
            with st.expander(t("assistant.show_code"), expanded=False):
                st.code(card["code"], language=card.get("language", "python"), line_numbers=True)
                st.download_button("⬇ run_mace.py", data=card["code"].encode(), file_name="run_mace.py",
                                   mime="text/x-python", key=f"dl_{id(ev)}")
        if ev["tool"] == "submit_job" and card.get("ok", True):
            if st.button(f"▶ {t('assistant.follow_job')}", key=f"follow_{id(ev)}"):
                nav.go("run")


def _render_history() -> None:
    for i, entry in enumerate(st.session_state.get(A.CHAT_KEY, [])):
        if entry["role"] == "user":
            with st.chat_message("user"):
                st.markdown(entry["text"])
        else:
            with st.chat_message("assistant", avatar="⚛️"):
                for ev in entry["events"]:
                    if ev["type"] == "text":
                        st.markdown(ev["text"])
                    elif ev["type"] == "action":
                        _action_card(ev)
                    elif ev["type"] == "notice":
                        st.warning(ev["text"])
                    elif ev["type"] == "error":
                        st.error(ev["text"])


def _send(text: str, model: str, effort: str) -> None:
    client = A.make_client()
    if client is None:
        st.session_state[A.CHAT_KEY].append({"role": "assistant",
                                             "events": [{"type": "error", "text": t("assistant.no_client")}]})
        return
    st.session_state[A.CHAT_KEY].append({"role": "user", "text": text})
    try:
        with st.spinner(t("assistant.thinking")):
            events = A.chat_turn(client, model, effort, text)
    except Exception as exc:  # noqa: BLE001 — show API errors in the chat
        # Drop the user turn that never got an answer so the history stays valid.
        hist = st.session_state.get(A.API_KEY_HISTORY, [])
        if hist and hist[-1].get("role") == "user" and isinstance(hist[-1].get("content"), str):
            hist.pop()
        events = [{"type": "error", "text": t("assistant.error", error=f"{type(exc).__name__}: {exc}")}]
    st.session_state[A.CHAT_KEY].append({"role": "assistant", "events": events})


def render() -> None:
    ui.page_header(t("assistant.title"), t("assistant.subtitle"), "🤖")
    st.session_state.setdefault(A.CHAT_KEY, [])

    if not A.SDK_AVAILABLE:
        st.warning(t("assistant.no_sdk"), icon="📦")
        st.code("pip install anthropic", language="bash")

    ready = _credentials_panel() and A.SDK_AVAILABLE

    c1, c2, c3 = st.columns([2.2, 1.2, 1])
    with c1:
        model = st.selectbox(t("assistant.model"), list(A.MODELS), format_func=lambda k: A.MODELS[k],
                             key="assistant_model")
    with c2:
        effort = st.selectbox(t("assistant.effort"), A.EFFORTS, index=A.EFFORTS.index(A.DEFAULT_EFFORT),
                              key="assistant_effort")
    with c3:
        st.write("")
        st.write("")
        if st.button(f"🧹 {t('assistant.clear')}", width="stretch"):
            A.reset_chat()
            st.rerun()

    # Context strip: what the assistant can see right now
    atoms = state.atoms()
    chips = [
        (f"{atoms.get_chemical_formula()} · {len(atoms)}" if atoms is not None else t("sb.structure.none"),
         "violet" if atoms is not None else ""),
        (f"{state.resolved_model_id() or '…'}", "primary"),
        (t("home.status.calc.ready") if state.calc_ready() else t("home.status.calc.none"),
         "ok" if state.calc_ready() else "warn"),
        (f"{len(jobs.list_jobs())} jobs", "accent"),
    ]
    ui.pills(chips)

    if not st.session_state[A.CHAT_KEY]:
        ui.empty_state(t("assistant.empty.title"), t("assistant.empty.body"), "🤖")

    cols = st.columns(len(_QUICK))
    pending: str | None = None
    for col, (key, i18n_key) in zip(cols, _QUICK.items()):
        if col.button(t(i18n_key), key=f"quick_{key}", width="stretch", disabled=not ready):
            pending = t(i18n_key)

    _render_history()

    typed = st.chat_input(t("assistant.placeholder"), disabled=not ready, key="assistant_input")
    text = typed or pending
    if text:
        _send(text, model, effort)
        st.rerun()

    st.caption(t("assistant.disclaimer"))
