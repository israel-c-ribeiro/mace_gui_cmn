"""
Sidebar: brand, language & theme switches, MACE model / compute settings,
calculator loading and workspace status.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import config
from modules import state, ui
from modules.calculator import detect_device, get_calculator, is_mace_available
from modules.i18n import get_language, set_language, t
from views import nav
from views.bind import bind


def _on_lang_change() -> None:
    lang = st.session_state.get("_lang_control")
    if lang:
        set_language(lang)


def _model_label(key: str) -> str:
    meta = config.MACE_MODELS[key]
    tag = t(f"common.{meta['tag']}")
    return f"{meta['family']} · {key}  ({tag})" if key != "custom" else f"{meta['family']} .model"


def render() -> None:
    cfg = state.model_cfg()

    with st.sidebar:
        ui.logo_block("MACE Studio")

        # ── Language + theme ────────────────────────────────────────────
        c_lang, c_theme = st.columns([3, 1])
        with c_lang:
            st.segmented_control(
                t("sb.language"),
                options=list(config.LANGUAGES),
                format_func=lambda c: c.upper(),
                default=get_language(),
                key="_lang_control",
                on_change=_on_lang_change,
                label_visibility="collapsed",
                width="stretch",
            )
        with c_theme:
            st.button(
                "☀️" if ui.is_dark() else "🌙",
                help=t("sb.theme.tooltip"),
                on_click=ui.toggle_theme,
                width="stretch",
            )

        # ── Navigation ──────────────────────────────────────────────────
        pages = nav.pages()
        if pages:
            for section_key, names in nav.SECTIONS:
                st.markdown(f"<div class='cmn-navsec'>{t(section_key)}</div>", unsafe_allow_html=True)
                for name in names:
                    if name in pages:
                        st.page_link(pages[name])

        st.divider()

        # ── Model ────────────────────────────────────────────────────────
        st.markdown(f"**{t('sb.model.title')}**")
        if cfg["model_key"] not in config.MACE_MODELS:
            cfg["model_key"] = config.DEFAULT_MODEL
        bind(st.selectbox, cfg, "model_key", "cfg_model_key",
             label=t("sb.model.select"), options=list(config.MACE_MODELS), format_func=_model_label,
             label_visibility="collapsed")
        if cfg["model_key"] == "custom":
            bind(st.text_input, cfg, "custom_path", "cfg_custom_path",
                 label=t("sb.model.custom_path"), placeholder=t("sb.model.custom_placeholder"))
        is_off = state.model_loader() == "mace_off"
        bind(st.toggle, cfg, "dispersion", "cfg_dispersion", cast=bool,
             label=t("sb.model.dispersion"), disabled=is_off,
             help=t("sb.model.dispersion_off") if is_off else t("sb.model.dispersion_help"))

        # ── Compute ─────────────────────────────────────────────────────
        st.markdown(f"**{t('sb.compute.title')}**")
        detected = detect_device()
        c1, c2 = st.columns(2)
        with c1:
            bind(st.selectbox, cfg, "device", "cfg_device",
                 label=t("sb.compute.device"), options=config.DEVICES,
                 help=t("sb.compute.detected", device=detected))
        with c2:
            bind(st.selectbox, cfg, "dtype", "cfg_dtype",
                 label=t("sb.compute.dtype"), options=config.DTYPES, help=t("sb.compute.dtype_help"))

        # ── Load calculator ─────────────────────────────────────────────
        model_id = state.resolved_model_id()
        signature = state.calc_signature()

        if not is_mace_available():
            st.markdown(ui.pill(t("sb.status.nomace"), "bad"), unsafe_allow_html=True)
            with st.expander(t("sb.nomace.title"), expanded=False):
                st.markdown(t("sb.nomace.body"))
        else:
            size = config.MACE_MODELS[cfg["model_key"]]["size"]
            if cfg["model_key"] != "custom":
                st.caption(t("sb.load.first_time", size=size))

            if st.button(f"⚡ {t('sb.load')}", type="primary", width="stretch"):
                if cfg["model_key"] == "custom" and not model_id:
                    st.error(t("sb.load.custom_missing"))
                else:
                    try:
                        with st.spinner(t("sb.load.spinner")):
                            get_calculator(*signature)
                        st.session_state["calc_signature"] = signature
                        st.toast(t("common.ready"), icon="✅")
                    except Exception as exc:
                        st.session_state["calc_signature"] = None
                        st.error(t("sb.load.failed", error=exc))

            sig = st.session_state["calc_signature"]
            if sig is not None:
                m, _, d, p, _ = sig
                st.markdown(
                    ui.pill(t("sb.status.ready", model=Path(m).name or m, device=d, dtype=p), "ok"),
                    unsafe_allow_html=True,
                )
                if sig != signature:
                    st.caption(f"↻ {t('sb.status.stale')}")
            else:
                st.markdown(ui.pill(t("sb.status.none"), "warn"), unsafe_allow_html=True)

        # ── Structure status ────────────────────────────────────────────
        st.divider()
        atoms = state.atoms()
        if atoms is None:
            st.markdown(ui.pill(t("sb.structure.none"), ""), unsafe_allow_html=True)
        else:
            st.markdown(
                ui.pill(t("sb.structure.loaded", formula=atoms.get_chemical_formula(), n=len(atoms)), "accent"),
                unsafe_allow_html=True,
            )

        st.caption(t("sb.footer", version=config.APP_VERSION, lab=config.LAB_NAME))
