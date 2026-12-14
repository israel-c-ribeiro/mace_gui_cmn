"""
Shared parameter editors — the same widgets power the *Run* page and
*Script Studio*, guaranteeing that what you run is what you export.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

import config
from modules.i18n import t
from views.bind import bind

PREFIX = "sim_"


def _k(field: str) -> str:
    return f"{PREFIX}{field}"


def task_selector(p: dict[str, Any]) -> str:
    """Segmented control for the simulation task, bound to ``p['mode']``."""
    if p["mode"] not in config.SIM_MODES:
        p["mode"] = config.SIM_MODES[0]
    bind(
        st.segmented_control, p, "mode", _k("mode"),
        label=t("run.mode"),
        options=config.SIM_MODES,
        format_func=lambda m: t(f"run.mode.{m}"),
        width="stretch",
    )
    return p["mode"]


def task_params(p: dict[str, Any], mode: str) -> None:
    """Render mode-specific parameter widgets bound to *p*."""
    if mode == "optimization":
        c1, c2 = st.columns(2)
        with c1:
            bind(st.selectbox, p, "optimizer", _k("optimizer"),
                 label=t("run.opt.optimizer"), options=config.OPTIMIZERS, help=t("run.opt.optimizer.help"))
            bind(st.number_input, p, "fmax", _k("fmax"), cast=float,
                 label=t("run.opt.fmax"), min_value=0.001, step=0.005, format="%.4f", help=t("run.opt.fmax.help"))
            bind(st.number_input, p, "max_steps", _k("max_steps"), cast=int,
                 label=t("run.opt.max_steps"), min_value=1, step=50)
        with c2:
            bind(st.toggle, p, "relax_cell", _k("relax_cell"), cast=bool,
                 label=t("run.opt.relax_cell"), help=t("run.opt.relax_cell.help"))
            bind(st.number_input, p, "pressure_gpa", _k("pressure_gpa"), cast=float,
                 label=t("run.opt.pressure"), step=0.1, format="%.2f", disabled=not p["relax_cell"])

    elif mode == "md":
        c1, c2 = st.columns(2)
        with c1:
            bind(st.selectbox, p, "ensemble", _k("ensemble"),
                 label=t("run.md.ensemble"), options=config.MD_ENSEMBLES)
            bind(st.number_input, p, "temperature_k", _k("temperature_k"), cast=float,
                 label=t("run.md.temperature"), min_value=1.0, step=50.0)
            bind(st.number_input, p, "timestep_fs", _k("timestep_fs"), cast=float,
                 label=t("run.md.timestep"), min_value=0.1, step=0.5, format="%.2f")
        with c2:
            bind(st.number_input, p, "n_steps", _k("n_steps"), cast=int,
                 label=t("run.md.steps"), min_value=1, step=100)
            bind(st.number_input, p, "friction", _k("friction"), cast=float,
                 label=t("run.md.friction"), min_value=0.0, step=0.005, format="%.4f",
                 disabled=(p["ensemble"] != "NVT-Langevin"), help=t("run.md.friction.help"))
            bind(st.number_input, p, "md_log_interval", _k("md_log_interval"), cast=int,
                 label=t("run.md.log_interval"), min_value=1, step=1, help=t("run.md.log_interval.help"))

    elif mode == "eos":
        c1, c2, c3 = st.columns(3)
        with c1:
            bind(st.number_input, p, "eos_strain", _k("eos_strain"), cast=float,
                 label=t("run.eos.strain"), min_value=0.005, max_value=0.5, step=0.01, format="%.3f",
                 help=t("run.eos.strain.help"))
        with c2:
            bind(st.number_input, p, "eos_points", _k("eos_points"), cast=int,
                 label=t("run.eos.points"), min_value=3, max_value=41, step=2)
        with c3:
            bind(st.selectbox, p, "eos_type", _k("eos_type"),
                 label=t("run.eos.type"), options=config.EOS_TYPES)
    # single_point has no parameters
