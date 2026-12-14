"""Batch — two-step relax & rank of many candidate structures, as a background job."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import config
from modules import jobs, state, ui
from modules.calculator import get_calculator, is_mace_available
from modules.codegen import generate_batch_script
from modules.i18n import t
from modules.structure import apply_constraints, load_all_frames, load_structure
from modules.visualization import plot_batch_ranking
from views import jobmon


def _load_files(files) -> tuple[list, list[str]]:
    structures, labels = [], []
    for f in files:
        stem, suffix = Path(f.name).stem, Path(f.name).suffix.lower()
        try:
            if suffix == ".traj":
                for j, fr in enumerate(load_all_frames(f.getvalue(), f.name)):
                    structures.append(apply_constraints(fr))
                    labels.append(f"{stem}_f{j:03d}")
            else:
                structures.append(apply_constraints(load_structure(f.getvalue(), f.name)))
                labels.append(stem)
        except Exception as exc:
            st.warning(t("batch.warn_load", name=f.name, error=exc))
    return structures, labels


def _show_results(res: dict) -> None:
    df = pd.DataFrame(res["ranking"])
    if df.empty:
        return
    if "rank" in df.columns:
        df = df.set_index("rank")
    ui.section(t("run.results"))
    st.success(t("batch.done", n=len(df)), icon="🏁")
    best = df.iloc[0]
    ui.kpi_row([
        ("🥇 " + str(best["label"]), f"{best['energy_ev']:.6f} eV", best["formula"], "ok"),
        ("ΔE max", f"{df['e_rel_ev'].max():.4f} eV"),
        ("converged", f"{int(df['converged'].sum())}/{len(df)}"),
    ])
    st.dataframe(
        df.style.format({"energy_ev": "{:.6f}", "energy_per_atom": "{:.6f}", "e_rel_ev": "{:.6f}"}),
        width="stretch",
    )
    st.plotly_chart(plot_batch_ranking(df), width="stretch", config={"displaylogo": False})
    c1, c2 = st.columns([1, 3])
    c1.download_button(f"⬇ {t('batch.download')}", data=df.to_csv().encode(), file_name="batch_ranking.csv",
                       mime="text/csv")
    if res.get("job_id"):
        c2.caption(f"{t('run.job_folder')}: `{jobs.job_dir(res['job_id'])}`")


def render() -> None:
    ui.page_header(t("batch.title"), t("batch.subtitle"), "🏁")
    st.caption(t("batch.pipeline"))

    # type=None so that extension-less POSCAR / CONTCAR files are accepted.
    files = st.file_uploader(t("batch.upload"), type=None, accept_multiple_files=True, key="batch_uploader")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            optimizer = st.selectbox(t("batch.optimizer"), config.OPTIMIZERS, key="batch_opt")
            relax_cell = st.toggle(t("batch.relax_cell"), value=True, key="batch_cell")
        with c2:
            fmax_coarse = float(st.number_input(t("batch.fmax_coarse"), value=0.1, min_value=0.001, step=0.01,
                                                format="%.3f", key="batch_fc"))
            fmax_fine = float(st.number_input(t("batch.fmax_fine"), value=0.01, min_value=0.001, step=0.005,
                                              format="%.4f", key="batch_ff"))
        with c3:
            pressure = float(st.number_input(t("batch.pressure"), value=0.0, step=0.1, format="%.2f",
                                             disabled=not relax_cell, key="batch_p"))

        run = st.button(f"▶ {t('batch.run')}", type="primary", disabled=not (files and is_mace_available()),
                        help=t("run.button.help"))

    if run and files:
        sig = st.session_state["calc_signature"]
        if sig is None:
            st.warning(t("run.no_calc"), icon="⚡")
        else:
            calc = get_calculator(*sig)
            structures, labels = _load_files(files)
            if not structures:
                st.error(t("batch.none_loaded"))
            else:
                params = {"optimizer": optimizer, "fmax_coarse": fmax_coarse, "fmax_fine": fmax_fine,
                          "relax_cell": relax_cell, "pressure_gpa": pressure}
                try:
                    jid = jobs.submit(structures, "batch", params, calc, model=jobmon.model_description(),
                                      labels=labels, name=f"batch × {len(structures)}")
                    st.session_state["active_batch_job"] = jid
                    st.toast(t("run.submitted", id=jid), icon="🚀")
                    st.rerun()
                except Exception as exc:
                    st.error(t("batch.failed", error=exc))

    jobmon.follow("active_batch_job")

    res = state.get_result("batch")
    if res is not None:
        _show_results(res)

    # ── Script export ───────────────────────────────────────────────────
    ui.section(t("batch.script.title"), t("batch.script.body"))
    cfg = state.model_cfg()
    c1, c2 = st.columns([1, 3])
    with c1:
        pattern = st.text_input(t("batch.script.pattern"), value="structures/*.vasp")
    code = generate_batch_script(
        pattern=pattern, model=state.resolved_model_id() or "medium", device=cfg["device"], dtype=cfg["dtype"],
        dispersion=bool(cfg["dispersion"]), optimizer=optimizer, fmax_coarse=fmax_coarse, fmax_fine=fmax_fine,
        relax_cell=relax_cell, pressure_gpa=pressure, loader=state.model_loader(),
    )
    with st.expander("run_batch.py", expanded=False):
        st.code(code, language="python", line_numbers=True)
    st.download_button(f"⬇ {t('batch.script.download')}", data=code.encode(), file_name="run_batch.py",
                       mime="text/x-python")
