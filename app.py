"""
CMN-MACE Studio — entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

import config
from modules import state, ui
from modules.i18n import t
from views import about, assistant, batch, home, jobs, nav, run, scripts, sidebar, structure

# ── Page configuration ─────────────────────────────────────────────────────
st.set_page_config(
    page_title=config.APP_NAME,
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": config.APP_REPO,
        "Report a bug": f"{config.APP_REPO}/issues",
        "About": f"**{config.APP_NAME}** v{config.APP_VERSION} · {config.APP_TAGLINE} · {config.LAB_NAME}",
    },
)

# ── Bootstrap ──────────────────────────────────────────────────────────────
state.init()
ui.apply_streamlit_theme()
ui.inject_css()

# ── Navigation ─────────────────────────────────────────────────────────────
PAGES = {
    "home": st.Page(home.render, title=t("nav.home"), icon=":material/home:", default=True),
    "structure": st.Page(structure.render, title=t("nav.structure"), icon=":material/deployed_code:",
                         url_path="structure"),
    "run": st.Page(run.render, title=t("nav.run"), icon=":material/play_circle:", url_path="run"),
    "batch": st.Page(batch.render, title=t("nav.batch"), icon=":material/stacks:", url_path="batch"),
    "jobs": st.Page(jobs.render, title=t("nav.jobs"), icon=":material/folder_open:", url_path="jobs"),
    "scripts": st.Page(scripts.render, title=t("nav.scripts"), icon=":material/terminal:", url_path="scripts"),
    "assistant": st.Page(assistant.render, title=t("nav.assistant"), icon=":material/smart_toy:",
                         url_path="assistant"),
    "about": st.Page(about.render, title=t("nav.about"), icon=":material/help:", url_path="about"),
}
nav.register(PAGES)

# The built-in nav is hidden; the sidebar draws a branded one with st.page_link.
current = st.navigation(list(PAGES.values()), position="hidden")

sidebar.render()
current.run()

ui.footer(
    t("footer", app=config.APP_NAME, version=config.APP_VERSION, lab=config.LAB_NAME),
    config.APP_REPO,
)
