"""Jobs — the persistent workspace: every calculation, live or finished, as a card."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from modules import jobs, state, ui
from modules.i18n import t
from modules.structure import classify_structure
from views import nav
from views.bind import push
from views.jobmon import status_pill

_FILTERS = {
    "all": None,
    "active": ("queued", "running"),
    "done": ("done",),
    "failed": ("failed", "cancelled", "interrupted"),
}


def _when(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    today = datetime.now().date()
    return dt.strftime("%H:%M:%S") if dt.date() == today else dt.strftime("%Y-%m-%d %H:%M")


def _duration(meta: dict) -> str:
    try:
        a = datetime.fromisoformat(meta["started"])
        b = datetime.fromisoformat(meta["finished"]) if meta.get("finished") else datetime.now()
    except (TypeError, ValueError):
        return ""
    sec = (b - a).total_seconds()
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.1f} min"
    return f"{sec / 3600:.1f} h"


def _open_results(meta: dict) -> None:
    res = jobs.load_result(meta["id"])
    if res is None:
        st.toast(t("jobs.no_result"), icon="⚠️")
        return
    state.set_result(meta["mode"], res)
    if meta["mode"] == "batch":
        nav.go("batch")
    else:
        push(state.sim(), {"mode": meta["mode"]}, "sim_")
        nav.go("run")


def _use_structure(meta: dict) -> None:
    atoms = jobs.load_final(meta["id"])
    if atoms is None:
        inputs = jobs.load_input(meta["id"])
        atoms = inputs[0] if inputs else None
    if atoms is None:
        st.toast(t("jobs.no_result"), icon="⚠️")
        return
    state.set_structure(atoms, f"{meta['id']}.extxyz", classify_structure(atoms))
    st.toast(t("jobs.structure_loaded", id=meta["id"]), icon="🧬")
    nav.go("structure")


def _card(meta: dict) -> None:
    jid, status, mode = meta["id"], meta["status"], meta["mode"]
    active = status in jobs.ACTIVE
    with st.container(border=True):
        c1, c2, c3 = st.columns([3.2, 2.2, 1.6])
        with c1:
            st.markdown(
                f"<div style='display:flex;gap:.5rem;align-items:center;flex-wrap:wrap'>"
                f"{status_pill(status)}{ui.pill(t(f'common.mode.{mode}'), 'violet')}"
                f"<b>{ui._esc(meta['formula'])}</b>"
                f"<span style='color:var(--cmn-muted)'>· {meta['n_atoms']} {t('common.atoms')}</span></div>"
                f"<div style='font-family:var(--cmn-font-mono);font-size:.76rem;color:var(--cmn-muted);margin-top:.3rem'>"
                f"{ui._esc(jid)}</div>",
                unsafe_allow_html=True,
            )
        with c2:
            m = meta.get("model") or {}
            desc = " · ".join(x for x in [str(m.get("model") or ""), m.get("device") or "", m.get("dtype") or "",
                                          "D3" if m.get("dispersion") else ""] if x)
            st.markdown(
                f"<div style='font-size:.82rem;color:var(--cmn-muted)'>{ui._esc(desc)}</div>"
                f"<div style='font-size:.82rem;color:var(--cmn-muted)'>{t('jobs.created', when=_when(meta['created']))}"
                f"{(' · ' + _duration(meta)) if meta.get('started') else ''}</div>",
                unsafe_allow_html=True,
            )
        with c3:
            if active:
                if st.button(f"⏹ {t('common.cancel')}", key=f"jcancel_{jid}", width="stretch"):
                    jobs.cancel(jid)
                    st.rerun()
            else:
                if st.button(f"📊 {t('jobs.open')}", key=f"jopen_{jid}", width="stretch", type="primary",
                             disabled=status in ("failed", "interrupted")):
                    _open_results(meta)

        if active:
            st.progress(float(meta.get("progress") or 0.0), text=meta.get("message") or t("run.running"))
        elif status == "done":
            st.markdown(
                f"<div style='font-family:var(--cmn-font-mono);font-size:.86rem;color:var(--cmn-text);margin-top:.2rem'>"
                f"{ui._esc(meta.get('headline') or '')}</div>",
                unsafe_allow_html=True,
            )
        elif meta.get("error"):
            st.markdown(f"<div style='color:var(--cmn-danger);font-size:.85rem'>{ui._esc(meta['error'])}</div>",
                        unsafe_allow_html=True)
        elif meta.get("headline"):
            st.caption(meta["headline"])

        if not active:
            a1, a2, a3, a4, a5 = st.columns([1.4, 1.1, 1.1, 1.1, 0.9])
            with a1:
                if st.button(f"🧬 {t('jobs.use_structure')}", key=f"juse_{jid}", width="stretch"):
                    _use_structure(meta)
            with a2:
                with st.popover(f"📄 {t('jobs.log')}", width="stretch"):
                    st.code(jobs.read_log(jid) or "—", language="text")
            with a3:
                with st.popover(f"📁 {t('jobs.files')}", width="stretch"):
                    st.code(str(jobs.job_dir(jid)), language="text")
                    if st.button(f"📦 {t('jobs.zip')}", key=f"jzip_{jid}", width="stretch"):
                        st.session_state[f"_zip_{jid}"] = jobs.job_zip(jid)
                    data = st.session_state.get(f"_zip_{jid}")
                    if data:
                        st.download_button(f"⬇ {jid}.zip", data=data, file_name=f"{jid}.zip",
                                           mime="application/zip", key=f"jdl_{jid}", width="stretch")
            with a4:
                with st.popover(f"⚙ {t('jobs.params')}", width="stretch"):
                    st.json({"params": meta.get("params", {}), "model": meta.get("model", {})}, expanded=True)
            with a5:
                with st.popover("🗑", width="stretch"):
                    st.caption(t("jobs.delete.confirm"))
                    if st.button(t("jobs.delete"), key=f"jdel_{jid}", type="primary", width="stretch"):
                        jobs.delete(jid)
                        st.session_state.pop(f"_zip_{jid}", None)
                        st.rerun()


def _counts(all_jobs: list[dict]) -> None:
    n = {s: sum(1 for m in all_jobs if m["status"] == s) for s in ("queued", "running", "done", "failed")}
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            "<div style='display:flex;gap:.4rem;flex-wrap:wrap'>"
            + ui.pill(f"{n['running']} {t('jobs.status.running').lower()}", "accent" if n["running"] else "")
            + ui.pill(f"{n['queued']} {t('jobs.status.queued').lower()}", "warn" if n["queued"] else "")
            + ui.pill(f"{n['done']} {t('jobs.status.done').lower()}", "ok" if n["done"] else "")
            + ui.pill(f"{n['failed']} {t('jobs.status.failed').lower()}", "bad" if n["failed"] else "")
            + "</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.caption(f"{t('jobs.workspace')}: `{jobs.workspace_dir()}`")


def _list(filter_key: str) -> None:
    allowed = _FILTERS.get(filter_key)
    all_jobs = jobs.list_jobs()
    _counts(all_jobs)
    shown = [m for m in all_jobs if allowed is None or m["status"] in allowed]
    if not all_jobs:
        ui.empty_state(t("jobs.empty.title"), t("jobs.empty.body"), "🗂️")
        return
    if not shown:
        st.caption(t("jobs.none_filtered"))
        return
    for meta in shown:
        _card(meta)


@st.fragment(run_every=2.0)
def _list_live(filter_key: str) -> None:
    _list(filter_key)


def render() -> None:
    ui.page_header(t("jobs.title"), t("jobs.subtitle"), "🗂️")

    filter_key = st.segmented_control(
        t("jobs.filter"), options=list(_FILTERS), format_func=lambda k: t(f"jobs.filter.{k}"),
        default="all", key="jobs_filter", label_visibility="collapsed",
    ) or "all"

    if jobs.active_jobs():
        _list_live(filter_key)
    else:
        _list(filter_key)
