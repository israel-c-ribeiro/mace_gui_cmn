"""Script Studio — live preview of run_mace.py / submit.slurm / README and a zipped bundle."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import config
from modules import state, ui
from modules.codegen import generate_readme, generate_script, generate_slurm, make_bundle
from modules.i18n import t
from modules.structure import export_structure, infer_format
from views.bind import bind, push
from views.params import task_params, task_selector

_CPU_PRESET = {"partition": "cpu", "use_gpu": False, "cpus_per_task": 16, "mem_gb": 32, "n_gpus": 1}
_GPU_PRESET = {"partition": "gpu", "use_gpu": True, "cpus_per_task": 8, "mem_gb": 32, "n_gpus": 1}


_P = "slurm_"


def _slurm_form(s: dict) -> None:
    hp1, hp2, _ = st.columns([1, 1, 4])
    if hp1.button(f"🖥 {t('scripts.slurm.preset.cpu')}", width="stretch"):
        push(s, _CPU_PRESET, _P)
    if hp2.button(f"🎮 {t('scripts.slurm.preset.gpu')}", width="stretch"):
        push(s, _GPU_PRESET, _P)

    c1, c2, c3 = st.columns(3)
    with c1:
        bind(st.text_input, s, "job_name", _P + "job_name", label=t("scripts.slurm.job_name"))
        bind(st.text_input, s, "partition", _P + "partition", label=t("scripts.slurm.partition"))
        bind(st.number_input, s, "time_hours", _P + "time_hours", cast=int, label=t("scripts.slurm.time"), min_value=1)
    with c2:
        bind(st.number_input, s, "nodes", _P + "nodes", cast=int, label=t("scripts.slurm.nodes"), min_value=1)
        bind(st.number_input, s, "ntasks", _P + "ntasks", cast=int, label=t("scripts.slurm.ntasks"), min_value=1)
        bind(st.number_input, s, "cpus_per_task", _P + "cpus_per_task", cast=int, label=t("scripts.slurm.cpus"),
             min_value=1)
        bind(st.number_input, s, "mem_gb", _P + "mem_gb", cast=int, label=t("scripts.slurm.mem"), min_value=1)
    with c3:
        bind(st.toggle, s, "use_gpu", _P + "use_gpu", cast=bool, label=t("scripts.slurm.gpu"))
        bind(st.number_input, s, "n_gpus", _P + "n_gpus", cast=int, label=t("scripts.slurm.n_gpus"),
             min_value=1, max_value=8, disabled=not s["use_gpu"])
        kinds = ["conda", "venv", "module"]
        if s["env_kind"] not in kinds:
            s["env_kind"] = kinds[0]
        bind(st.selectbox, s, "env_kind", _P + "env_kind", label=t("scripts.slurm.env_kind"), options=kinds)
        bind(st.text_input, s, "env_name", _P + "env_name", label=t("scripts.slurm.env_name"))
    c4, c5 = st.columns(2)
    with c4:
        bind(st.text_area, s, "extra_modules", _P + "extra_modules", label=t("scripts.slurm.modules"), height=80,
             placeholder="gcc/12.2\npython/3.11")
    with c5:
        bind(st.text_input, s, "email", _P + "email", label=t("scripts.slurm.email"), placeholder="name@umons.ac.be")


def render() -> None:
    ui.page_header(t("scripts.title"), t("scripts.subtitle"), "📜")

    p = state.sim()
    cfg = state.model_cfg()
    s = state.slurm()
    atoms = state.atoms()

    # ── Job ─────────────────────────────────────────────────────────────
    with st.container(border=True):
        st.markdown(f"**{t('scripts.job.title')}**")
        if atoms is None:
            st.info(t("scripts.no_structure"), icon="ℹ️")
        c1, c2 = st.columns([2, 3])
        with c1:
            default_name = st.session_state["structure_filename"] or "structure.vasp"
            fname = st.text_input(t("scripts.job.structure_filename"), value=default_name)
        with c2:
            st.markdown(
                "<div style='display:flex;gap:.4rem;flex-wrap:wrap;margin-top:1.9rem'>"
                + ui.pill(f"{t('scripts.job.model')}: {state.resolved_model_id() or '…'}", "primary")
                + ui.pill(f"{t('scripts.job.device')}: {cfg['device']}", "accent")
                + ui.pill(f"{t('scripts.job.dtype')}: {cfg['dtype']}", "violet")
                + (ui.pill("D3", "") if cfg["dispersion"] else "")
                + "</div>",
                unsafe_allow_html=True,
            )
        st.caption(t("scripts.job.sync"))
        mode = task_selector(p)
        task_params(p, mode)

    # ── SLURM ───────────────────────────────────────────────────────────
    with st.expander(f"🖥 {t('scripts.slurm.title')}", expanded=False):
        _slurm_form(s)

    # ── Generate ────────────────────────────────────────────────────────
    # The bundled structure is written in the format implied by the file name;
    # unknown extensions fall back to extxyz, and the script must read that name.
    fmt = infer_format(fname)
    if atoms is not None and fmt is None:
        fmt, fname = "extxyz", f"{Path(fname).stem or 'structure'}.extxyz"
    model_id = state.resolved_model_id() or "medium"
    loader = state.model_loader()
    py = generate_script(
        structure_filename=fname, model=model_id, device=cfg["device"], dtype=cfg["dtype"], mode=mode,
        dispersion=bool(cfg["dispersion"]), params=p, loader=loader,
    )
    slurm = generate_slurm(**{k: s[k] for k in config.DEFAULT_SLURM}, script_name="run_mace.py")
    readme = generate_readme(
        mode=mode, structure_filename=fname, model=model_id, device=cfg["device"], dtype=cfg["dtype"], params=p,
        dispersion=bool(cfg["dispersion"]), include_structure=atoms is not None,
    )

    tab_py, tab_sl, tab_rd = st.tabs([f"🐍 {t('scripts.tab.python')}", f"🖥 {t('scripts.tab.slurm')}",
                                      f"📖 {t('scripts.tab.readme')}"])
    with tab_py:
        st.code(py, language="python", line_numbers=True)
    with tab_sl:
        st.code(slurm, language="bash", line_numbers=True)
    with tab_rd:
        st.markdown(readme)
    st.caption(t("scripts.copy_hint"))

    # ── Downloads ───────────────────────────────────────────────────────
    bundle: dict[str, bytes | str] = {"run_mace.py": py, "submit.slurm": slurm, "README.md": readme}
    struct_note = ""
    if atoms is not None:
        try:
            bundle[fname] = export_structure(atoms, fmt or "extxyz")
            struct_note = t("scripts.bundle.with_structure", filename=fname)
        except Exception as exc:
            st.warning(t("common.error_export", error=exc))

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(f"⬇ {t('scripts.download.py')}", data=py.encode(), file_name="run_mace.py",
                           mime="text/x-python", width="stretch")
    with d2:
        st.download_button(f"⬇ {t('scripts.download.slurm')}", data=slurm.encode(), file_name="submit.slurm",
                           mime="text/plain", width="stretch")
    with d3:
        st.download_button(f"📦 {t('scripts.download.bundle')}", data=make_bundle(bundle),
                           file_name=f"{s['job_name']}_mace_bundle.zip", mime="application/zip",
                           type="primary", width="stretch")
    st.caption(t("scripts.bundle.hint", structure=struct_note))
