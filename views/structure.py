"""Structure — load (upload / examples / paste), inspect, edit and export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
from modules import state, ui
from modules.i18n import t
from modules.structure import (
    EXAMPLES,
    add_vacuum,
    apply_constraints,
    build_example,
    classify_structure,
    clear_constraints,
    export_structure,
    fix_atoms_below,
    get_structure_summary,
    load_structure,
    make_supercell,
    parse_structure_text,
    suggest_parameters,
)
from modules import viewer3d
from views import nav


def _load_from_atoms(atoms, filename: str) -> None:
    atoms = apply_constraints(atoms)
    kind = classify_structure(atoms)
    state.set_structure(atoms, filename, kind)
    st.toast(t("struct.loaded", formula=atoms.get_chemical_formula(), n=len(atoms)).replace("**", ""), icon="🧬")


def _loaders() -> None:
    tab_up, tab_ex, tab_paste = st.tabs([f"📁 {t('struct.tab.upload')}", f"✨ {t('struct.tab.examples')}",
                                         f"📋 {t('struct.tab.paste')}"])

    with tab_up:
        # type=None: Streamlit's extension filter would reject bare POSCAR / CONTCAR files.
        up = st.file_uploader(t("struct.upload.label"), type=None, help=t("struct.upload.help"))
        st.caption(t("struct.upload.hint"))
        if up is not None:
            marker = (up.name, up.size)
            if st.session_state.get("_last_upload") != marker:
                try:
                    atoms = load_structure(up.getvalue(), up.name)
                    _load_from_atoms(atoms, up.name)
                    st.session_state["_last_upload"] = marker
                except Exception as exc:
                    st.error(t("struct.error", error=exc))

    with tab_ex:
        st.caption(t("struct.examples.hint"))
        keys = list(EXAMPLES)
        cols = st.columns(3)
        for i, key in enumerate(keys):
            meta = EXAMPLES[key]
            with cols[i % 3]:
                if st.button(f"{meta['icon']}  {t('ex.' + key)}", key=f"ex_{key}", width="stretch"):
                    try:
                        atoms = build_example(key)
                        _load_from_atoms(atoms, f"{key}.vasp")
                        st.session_state["_last_upload"] = None
                    except Exception as exc:
                        st.error(t("struct.error", error=exc))

    with tab_paste:
        c1, c2 = st.columns([4, 1])
        with c1:
            text = st.text_area(t("struct.paste.label"), height=180, placeholder=t("struct.paste.placeholder"))
        with c2:
            fmt = st.selectbox(t("struct.paste.format"), ["vasp", "xyz", "extxyz", "cif"])
            if st.button(t("struct.paste.load"), type="primary", width="stretch") and text.strip():
                try:
                    atoms = parse_structure_text(text, fmt)
                    _load_from_atoms(atoms, f"pasted.{fmt}")
                    st.session_state["_last_upload"] = None
                except Exception as exc:
                    st.error(t("struct.error", error=exc))


def _tools(atoms) -> None:
    with st.expander(f"🛠️ {t('struct.tools')}", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**{t('struct.tools.supercell')}**")
            r1, r2, r3 = st.columns(3)
            nx = int(r1.number_input("nx", value=1, min_value=1, max_value=10, step=1))
            ny = int(r2.number_input("ny", value=1, min_value=1, max_value=10, step=1))
            nz = int(r3.number_input("nz", value=1, min_value=1, max_value=10, step=1))
            if st.button(t("struct.tools.supercell.apply"), width="stretch"):
                new = make_supercell(atoms, (nx, ny, nz))
                state.update_structure(new, classify_structure(new))
                st.toast(t("struct.tools.done", formula=new.get_chemical_formula(), n=len(new)), icon="🧱")
                st.rerun()
        with c2:
            z = atoms.get_positions()[:, 2]
            zmin, zmax = float(z.min()), float(z.max())
            default = zmin + 0.4 * (zmax - zmin) if zmax > zmin else zmin
            z_cut = st.number_input(
                t("struct.tools.fix"), value=round(default, 2), step=0.5, format="%.2f", help=t("struct.tools.fix.help"),
            )
            if st.button(t("struct.tools.fix.apply"), width="stretch"):
                new = fix_atoms_below(atoms, float(z_cut))
                state.update_structure(new, classify_structure(new))
                st.rerun()
            if st.button(t("struct.tools.clear"), width="stretch"):
                state.update_structure(clear_constraints(atoms), state.structure_type() or "bulk")
                st.rerun()
        with c3:
            vac = st.number_input(t("struct.tools.vacuum"), value=10.0, min_value=0.0, step=1.0, format="%.1f")
            if st.button(t("struct.tools.vacuum.apply"), width="stretch"):
                new = add_vacuum(atoms, float(vac))
                state.update_structure(new, classify_structure(new))
                st.rerun()
            if st.button(f"↺ {t('struct.tools.reset')}", width="stretch"):
                state.reset_structure()
                st.rerun()


def render() -> None:
    ui.page_header(t("struct.title"), t("struct.subtitle"), "🧬")
    _loaders()

    atoms = state.atoms()
    if atoms is None:
        st.write("")
        ui.empty_state(t("struct.empty.title"), t("struct.empty.body"), "🧬")
        return

    kind = state.structure_type() or classify_structure(atoms)
    s = get_structure_summary(atoms)

    st.write("")
    ui.kpi_row([
        (t("struct.metric.formula"), s["formula"]),
        (t("struct.metric.atoms"), s["n_atoms"]),
        (t("struct.metric.type"), t(f"struct.type.{kind}")),
        (t("struct.metric.species"), ", ".join(s["species"])),
        (t("struct.metric.volume"), f"{s['volume']:.2f}" if s["volume"] else "—", "Å³"),
        (t("struct.metric.density"), f"{s['density']:.3f}" if s["density"] else "—", "g/cm³"),
    ], columns=6)

    col_view, col_info = st.columns([1.35, 1])
    with col_view:
        ui.section(t("struct.view"))
        v1, v2, _ = st.columns([1.3, 1, 2])
        rep = v1.selectbox(t("struct.view.supercell"), ["1×1×1", "2×2×1", "2×2×2", "3×3×1", "3×3×3"],
                           key="view_rep", label_visibility="collapsed")
        show_cell = v2.toggle(t("struct.view.cell"), value=True, key="view_cell")
        reps = tuple(int(x) for x in rep.split("×"))
        shown = atoms.repeat(reps) if reps != (1, 1, 1) else atoms
        viewer3d.show(shown, height=440, show_cell=show_cell)
        st.caption(t("struct.view.hint"))

    with col_info:
        ui.section(t("struct.cell"))
        cell = np.array(s["cell"])
        df_cell = pd.DataFrame(cell, index=["a", "b", "c"], columns=["x", "y", "z"])
        st.dataframe(df_cell.style.format("{:.4f}"), width="stretch")
        la, lb, lc = s["lengths"]
        al, be, ga = s["angles"]
        st.markdown(
            f"<div style='display:flex;gap:.4rem;flex-wrap:wrap;margin:.3rem 0'>"
            f"{ui.pill(f'|a| {la:.4f}', 'accent')}{ui.pill(f'|b| {lb:.4f}', 'accent')}{ui.pill(f'|c| {lc:.4f}', 'accent')}"
            f"{ui.pill(f'α {al:.2f}°', 'violet')}{ui.pill(f'β {be:.2f}°', 'violet')}{ui.pill(f'γ {ga:.2f}°', 'violet')}"
            f"{ui.pill('PBC ' + ''.join('T' if x else 'F' for x in s['pbc']), '')}"
            f"</div>",
            unsafe_allow_html=True,
        )
        if s["n_fixed"]:
            st.info(t("struct.constraints", n=s["n_fixed"]), icon="🔒")

        # Suggestions
        sug = suggest_parameters(kind)
        with st.container(border=True):
            st.markdown(f"**💡 {t('struct.suggest.title')}**")
            st.markdown(t("struct.suggest.body",
                          kind=t(f"struct.type.{kind}").lower(),
                          relax=t("yes") if sug["relax_cell"] else t("no"),
                          coarse=sug["fmax_coarse"], fine=sug["fmax_fine"]))
            if st.button(f"➜ {t('struct.suggest.apply')}", width="stretch"):
                state.apply_sim_params({
                    "mode": "optimization",
                    "relax_cell": bool(sug["relax_cell"]),
                    "fmax": float(sug["fmax_fine"]),
                    "pressure_gpa": float(sug["pressure_gpa"]),
                })
                st.toast(t("struct.suggest.applied"), icon="✨")
                nav.go("run")

        # Download
        fmt_keys = list(config.EXPORT_FORMATS)
        d1, d2 = st.columns([1, 2])
        with d1:
            fmt_key = st.selectbox(t("struct.download.format"), fmt_keys, format_func=lambda k: k.upper(),
                                   label_visibility="collapsed")
        with d2:
            fmt, fname = config.EXPORT_FORMATS[fmt_key]
            try:
                st.download_button(f"⬇ {t('struct.download')} · {fname}", data=export_structure(atoms, fmt),
                                   file_name=fname, mime="text/plain", width="stretch")
            except Exception as exc:
                st.error(t("common.error_export", error=exc))

    _tools(atoms)
