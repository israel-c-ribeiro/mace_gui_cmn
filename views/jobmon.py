"""
Live job card shared by the Run and Batch pages.

A page stores the id of the job it is following under a session key. While
the job is active, :func:`follow` renders a self-refreshing fragment with the
progress bar and a cancel button. As soon as the job reaches a final status
the result is loaded from the workspace into ``st.session_state["results"]``
and the whole page reruns, so the result panels pick it up.
"""

from __future__ import annotations

import streamlit as st

from modules import jobs, state, ui
from modules.i18n import t

_NOTICE_KEY = "_job_notice"

STATUS_TONE = {"queued": "warn", "running": "accent", "done": "ok", "failed": "bad",
               "cancelled": "", "interrupted": "bad"}


def status_pill(status: str) -> str:
    return ui.pill(t(f"jobs.status.{status}"), STATUS_TONE.get(status, ""))


def finish(meta: dict) -> None:
    """Load a finished job's result into the session and remember the notice."""
    res = jobs.load_result(meta["id"])
    if res is not None:
        state.set_result(meta["mode"], res)
    st.session_state[_NOTICE_KEY] = meta


@st.fragment(run_every=1.0)
def _live(session_key: str) -> None:
    jid = st.session_state.get(session_key)
    if not jid:
        return
    meta = jobs.get(jid)
    if meta is None:
        st.session_state[session_key] = None
        return
    if meta["status"] in jobs.ACTIVE:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            with c1:
                st.markdown(
                    f"<div style='display:flex;gap:.5rem;align-items:center;flex-wrap:wrap'>"
                    f"{status_pill(meta['status'])}<b>{ui._esc(meta['name'])}</b>"
                    f"<span style='color:var(--cmn-muted);font-family:var(--cmn-font-mono);font-size:.78rem'>"
                    f"{ui._esc(jid)}</span></div>",
                    unsafe_allow_html=True,
                )
                st.progress(float(meta.get("progress") or 0.0), text=meta.get("message") or t("run.running"))
            with c2:
                st.write("")
                if st.button(f"⏹ {t('common.cancel')}", key=f"cancel_{jid}", width="stretch"):
                    jobs.cancel(jid)
        return
    # Final status reached: hand the result over to the page and rerun everything.
    st.session_state[session_key] = None
    finish(meta)
    st.rerun(scope="app")


def follow(session_key: str) -> None:
    """Render the live card for the job stored under *session_key*, if any."""
    if st.session_state.get(session_key):
        _live(session_key)
    notice = st.session_state.pop(_NOTICE_KEY, None)
    if notice:
        if notice["status"] == "done":
            st.success(t("run.finished.done", id=notice["id"], headline=notice.get("headline", "")), icon="✅")
        elif notice["status"] == "cancelled":
            st.info(t("run.finished.cancelled", id=notice["id"]), icon="⏹")
        else:
            st.error(t("run.finished.failed", id=notice["id"], error=notice.get("error") or notice["status"]))
            with st.expander(t("jobs.log")):
                st.code(jobs.read_log(notice["id"]), language="text")


def model_description() -> dict:
    """Free-form record of the calculator settings stored with each job."""
    cfg = state.model_cfg()
    return {
        "model": state.resolved_model_id(),
        "loader": state.model_loader(),
        "device": cfg["device"],
        "dtype": cfg["dtype"],
        "dispersion": bool(cfg["dispersion"]),
    }
