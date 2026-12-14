"""Run — configure a task once, run it in the browser, inspect results, export."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import config
from modules import state, ui
from modules.calculator import detect_device, get_calculator, is_mace_available
from modules.codegen import generate_script
from modules.i18n import t
from modules.simulation import run_eos, run_md, run_optimization, run_single_point
from modules.structure import export_structure
from modules.visualization import (
    plot_energy_vs_step,
    plot_eos,
    plot_forces_hist,
    plot_md_trajectory,
    plot_structure_3d,
)
from views import nav
from views.params import task_params, task_selector

_SANITY = pd.DataFrame(
    {"System": ["H₂O molecule", "Ice Ih", "NaCl bulk", "Si bulk", "Fe bulk (BCC)", "Cu bulk (FCC)"],
     "E/atom (eV)": [-4.7, -4.9, -3.4, -5.4, -8.2, -3.7]}
)


def _active_calculator():
    sig = st.session_state["calc_signature"]
    if sig is None:
        st.warning(t("run.no_calc"), icon="⚡")
        return None
    try:
        return get_calculator(*sig)
    except Exception as exc:
        st.error(t("sb.load.failed", error=exc))
        return None


def _script_preview(p: dict[str, Any]) -> None:
    cfg = state.model_cfg()
    with st.expander(f"📜 {t('run.script_preview')}", expanded=False):
        code = generate_script(
            structure_filename=st.session_state["structure_filename"] or "structure.vasp",
            model=state.resolved_model_id() or "medium",
            device=cfg["device"],
            dtype=cfg["dtype"],
            mode=p["mode"],
            dispersion=bool(cfg["dispersion"]),
            params=p,
            loader=state.model_loader(),
        )
        st.code(code, language="python", line_numbers=True)
        if st.button(f"🚀 {t('run.export_btn')}", key="run_export_script"):
            nav.go("scripts")


# ── Runners ────────────────────────────────────────────────────────────────


def _run_single_point(atoms, calc) -> None:
    with st.spinner(t("run.running")):
        res = run_single_point(atoms, calc)
    state.set_result("single_point", res)
    state.log_run("single_point", atoms.get_chemical_formula(), len(atoms), f"E = {res['energy']:.4f} eV")


def _run_optimization(atoms, calc, p) -> None:
    live = st.empty()
    prog = st.progress(0, text=t("run.running"))

    def cb(e: dict[str, Any]) -> None:
        live.markdown(
            f"<code>{t('run.live', step=e['step'], energy=e['energy'], fmax=e['max_force'])}</code>",
            unsafe_allow_html=True,
        )
        prog.progress(min(0.99, e["step"] / max(1, p["max_steps"])), text=t("run.running"))

    relaxed, history = run_optimization(
        atoms, calc, optimizer=p["optimizer"], fmax=p["fmax"], max_steps=p["max_steps"],
        relax_cell=p["relax_cell"], pressure_gpa=p["pressure_gpa"], step_callback=cb,
    )
    live.empty()
    prog.empty()
    state.set_result("optimization", {"history": history, "atoms": relaxed, "fmax": p["fmax"]})
    final = history[-1]
    state.log_run("optimization", atoms.get_chemical_formula(), len(atoms),
                  f"E = {final['energy']:.4f} eV · {len(history) - 1} {t('common.steps')}")


def _run_md(atoms, calc, p) -> None:
    prog = st.progress(0, text=t("run.running"))

    def cb(e: dict[str, Any]) -> None:
        frac = min(e["step"] / max(1, p["n_steps"]), 1.0)
        prog.progress(frac, text=t("run.live.md", step=e["step"], total=p["n_steps"], temp=e["temperature_k"]))

    final_atoms, history = run_md(
        atoms, calc, ensemble=p["ensemble"], temperature_k=p["temperature_k"], timestep_fs=p["timestep_fs"],
        n_steps=p["n_steps"], friction=p["friction"], log_interval=p.get("md_log_interval", 1), step_callback=cb,
    )
    prog.empty()
    state.set_result("md", {"history": history, "atoms": final_atoms})
    state.log_run("md", atoms.get_chemical_formula(), len(atoms),
                  f"T = {history[-1]['temperature_k']:.0f} K · {history[-1]['time_fs']:.0f} fs")


def _run_eos(atoms, calc, p) -> None:
    prog = st.progress(0, text=t("run.running"))

    def cb(i: int, n: int, vol: float) -> None:
        prog.progress(i / n, text=t("run.live.eos", i=i, n=n, vol=vol))

    res = run_eos(atoms, calc, strain=p["eos_strain"], n_points=p["eos_points"], eos=p["eos_type"], point_callback=cb)
    prog.empty()
    state.set_result("eos", res)
    head = f"B₀ = {res['b0_gpa']:.1f} GPa" if res["b0_gpa"] is not None else "fit failed"
    state.log_run("eos", atoms.get_chemical_formula(), len(atoms), head)


# ── Result panels ──────────────────────────────────────────────────────────


def _show_single_point(res: dict[str, Any]) -> None:
    epa = res["energy_per_atom"]
    ui.kpi_row([
        (t("run.sp.energy"), f"{res['energy']:.6f} eV"),
        (t("run.sp.epa"), f"{epa:.6f} eV"),
        (t("run.sp.fmax"), f"{res['max_force']:.4f} eV/Å"),
        (t("run.sp.atoms"), res["n_atoms"]),
    ])
    if res.get("stress_gpa"):
        s = res["stress_gpa"]
        st.caption("σ (GPa, Voigt xx yy zz yz xz xy): " + "  ".join(f"{x:+.3f}" for x in s))

    with st.expander(f"🔍 {t('run.sp.sanity')}"):
        st.markdown(t("run.sp.sanity.body"))
        st.dataframe(_SANITY, hide_index=True, width="stretch")
        st.markdown(t("run.sp.sanity.yours", epa=epa, n=res["n_atoms"], e=res["energy"]))
        if epa > 0:
            st.error(t("run.sp.sanity.positive"))
        elif epa < -15.0:
            st.warning(t("run.sp.sanity.verynegative"))
        else:
            st.success(t("run.sp.sanity.ok"))

    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(plot_forces_hist(res["forces"]), width="stretch", config={"displaylogo": False})
    with c2:
        with st.expander(t("run.sp.forces"), expanded=False):
            df = pd.DataFrame(res["forces"], columns=["Fx (eV/Å)", "Fy (eV/Å)", "Fz (eV/Å)"])
            df.index.name = "Atom"
            st.dataframe(df.style.format("{:.6f}"), width="stretch", height=320)


def _show_optimization(res: dict[str, Any]) -> None:
    history, relaxed, fmax = res["history"], res["atoms"], res["fmax"]
    final, first = history[-1], history[0]
    n_steps = len(history) - 1
    converged = final["max_force"] <= fmax
    if converged:
        st.success(t("run.opt.converged", n=n_steps), icon="✅")
    else:
        st.warning(t("run.opt.notconverged", n=n_steps, fmax=fmax), icon="⚠️")

    ui.kpi_row([
        (t("run.opt.final_energy"), f"{final['energy']:.6f} eV"),
        (t("run.opt.final_fmax"), f"{final['max_force']:.4f} eV/Å", None, "ok" if converged else "warn"),
        (t("run.opt.de"), f"{final['energy'] - first['energy']:+.4f} eV"),
        (t("run.opt.steps"), n_steps),
    ])

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.plotly_chart(plot_energy_vs_step(history, fmax), width="stretch", config={"displaylogo": False})
    with c2:
        st.plotly_chart(plot_structure_3d(relaxed, height=400), width="stretch", config={"displaylogo": False})

    d1, d2, d3 = st.columns([1, 1, 2])
    with d1:
        st.download_button(f"⬇ {t('run.opt.download_csv')}", data=pd.DataFrame(history).to_csv(index=False).encode(),
                           file_name="convergence.csv", mime="text/csv", width="stretch")
    with d2:
        fmt_key = st.selectbox(t("common.format"), list(config.EXPORT_FORMATS), format_func=str.upper,
                               label_visibility="collapsed", key="opt_fmt")
    with d3:
        fmt, _ = config.EXPORT_FORMATS[fmt_key]
        fname = f"relaxed.{fmt_key if fmt_key != 'vasp' else 'vasp'}"
        try:
            st.download_button(f"⬇ {t('run.opt.download_struct')} · {fname}", data=export_structure(relaxed, fmt),
                               file_name=fname, mime="text/plain", width="stretch")
        except Exception as exc:
            st.error(t("common.error_export", error=exc))


def _show_md(res: dict[str, Any]) -> None:
    history = res["history"]
    df = pd.DataFrame(history)
    last = history[-1]
    st.success(t("run.md.done", n=len(history)), icon="🔥")
    ui.kpi_row([
        (t("run.md.final_energy"), f"{last['energy']:.4f} eV"),
        (t("run.md.final_temp"), f"{last['temperature_k']:.1f} K"),
        (t("run.md.mean_temp"), f"{df['temperature_k'].iloc[len(df) // 2:].mean():.1f} K"),
        (t("run.md.time"), f"{last['time_fs']:.1f} fs"),
    ])
    st.plotly_chart(plot_md_trajectory(history), width="stretch", config={"displaylogo": False})
    d1, d2, _ = st.columns([1, 1, 2])
    with d1:
        st.download_button(f"⬇ {t('run.md.download_csv')}", data=df.to_csv(index=False).encode(),
                           file_name="md_trajectory.csv", mime="text/csv", width="stretch")
    with d2:
        try:
            st.download_button("⬇ final.extxyz", data=export_structure(res["atoms"], "extxyz"),
                               file_name="final.extxyz", mime="text/plain", width="stretch")
        except Exception as exc:
            st.error(t("common.error_export", error=exc))


def _show_eos(res: dict[str, Any]) -> None:
    if res["b0_gpa"] is None:
        st.warning(t("run.eos.failed_fit"), icon="⚠️")
    else:
        st.success(t("run.eos.done"), icon="📐")
        a0 = res["v0"] ** (1 / 3)
        ui.kpi_row([
            (t("run.eos.v0"), f"{res['v0']:.4f} Å³", f"{res['v0'] / res['n_atoms']:.4f} Å³/atom"),
            (t("run.eos.e0"), f"{res['e0']:.6f} eV", f"{res['e0'] / res['n_atoms']:.6f} eV/atom"),
            (t("run.eos.b0"), f"{res['b0_gpa']:.2f} GPa", None, "ok"),
            (t("run.eos.a0"), f"{a0:.4f} Å"),
        ])
    st.plotly_chart(plot_eos(res), width="stretch", config={"displaylogo": False})
    df = pd.DataFrame({"volume_A3": res["volumes"], "energy_eV": res["energies"]})
    st.download_button(f"⬇ {t('run.eos.download_csv')}", data=df.to_csv(index=False).encode(),
                       file_name="eos_scan.csv", mime="text/csv")


_SHOW = {"single_point": _show_single_point, "optimization": _show_optimization, "md": _show_md, "eos": _show_eos}


# ── Page ───────────────────────────────────────────────────────────────────


def render() -> None:
    ui.page_header(t("run.title"), t("run.subtitle"), "▶")

    atoms = state.atoms()
    if atoms is None:
        ui.empty_state(t("run.need_structure"), t("struct.empty.body"), "🧬")
        if st.button(f"➜ {t('run.go_structure')}", type="primary"):
            nav.go("structure")
        return

    p = state.sim()
    mode = task_selector(p)

    with st.container(border=True):
        st.markdown(f"**{t('run.params')}**")
        task_params(p, mode)

        if len(atoms) > config.MAX_ATOMS_LIVE_RUN:
            st.warning(t("run.big_system", n=len(atoms)), icon="🐢")

        b1, b2, _ = st.columns([1.3, 1.2, 2.5])
        with b1:
            run_clicked = st.button(
                f"▶ {t(f'run.button.{mode}')}", type="primary", width="stretch",
                disabled=not is_mace_available(),
            )
        with b2:
            if st.button(f"🚀 {t('run.export_btn')}", width="stretch"):
                nav.go("scripts")

    if run_clicked:
        calc = _active_calculator()
        if calc is not None:
            try:
                if mode == "single_point":
                    _run_single_point(atoms, calc)
                elif mode == "optimization":
                    _run_optimization(atoms, calc, p)
                elif mode == "md":
                    _run_md(atoms, calc, p)
                elif mode == "eos":
                    _run_eos(atoms, calc, p)
            except Exception as exc:
                st.error(t("run.failed", error=exc))

    res = state.get_result(mode)
    if res is not None:
        ui.section(t("run.results"))
        _SHOW[mode](res)

    _script_preview(p)
