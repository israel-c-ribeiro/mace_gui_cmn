"""Renders the sidebar plus one page (chosen with the CMN_PAGE env var) for AppTest."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import config  # noqa: E402
from modules import state, ui  # noqa: E402
from modules.i18n import t  # noqa: E402
from views import about, assistant, batch, home, jobs, run, scripts, sidebar, structure  # noqa: E402

VIEWS = {"home": home, "structure": structure, "run": run, "batch": batch, "jobs": jobs, "scripts": scripts,
         "assistant": assistant, "about": about}

state.init()
ui.apply_streamlit_theme()
ui.inject_css()
sidebar.render()
VIEWS[os.environ.get("CMN_PAGE", "home")].render()
ui.footer(t("footer", app=config.APP_NAME, version=config.APP_VERSION, lab=config.LAB_NAME), config.APP_REPO)
