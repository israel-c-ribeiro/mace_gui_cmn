"""Home — hero, workspace status, how-it-works, recipes, features, recent runs."""

from __future__ import annotations

import streamlit as st

import config
from modules import jobs, state, ui
from modules.calculator import detect_device, gpu_name, is_mace_available, mace_version
from modules.i18n import t
from views import nav


def render() -> None:
    mace_ok = is_mace_available()
    device = detect_device()
    calc_ok = state.calc_ready()
    atoms = state.atoms()

    badges = [
        (f"{t('home.status.mace')}: {t('home.status.mace.ok') if mace_ok else t('home.status.mace.missing')}"
         + (f" · v{mace_version()}" if mace_ok and mace_version() else ""), "ok" if mace_ok else "bad"),
        (f"{t('home.status.device')}: {device.upper()}" + (f" · {gpu_name()}" if gpu_name() else ""),
         "accent" if device == "cuda" else ""),
        (f"{t('home.status.calc')}: {t('home.status.calc.ready') if calc_ok else t('home.status.calc.none')}",
         "ok" if calc_ok else "warn"),
        (f"{t('home.status.structure')}: "
         + (f"{atoms.get_chemical_formula()} · {len(atoms)}" if atoms is not None else t('home.status.structure.none')),
         "violet" if atoms is not None else ""),
    ]

    ui.hero(
        eyebrow=t("home.eyebrow"),
        title=t("home.title"),
        accent=t("home.title_accent"),
        subtitle=t("home.subtitle"),
        badges=badges,
    )

    c1, c2, _ = st.columns([1.2, 1.2, 3])
    with c1:
        if st.button(f"🧬 {t('home.cta.start')}", type="primary", width="stretch"):
            nav.go("structure")
    with c2:
        if st.button(f"📜 {t('home.cta.scripts')}", width="stretch"):
            nav.go("scripts")

    # ── How it works ────────────────────────────────────────────────────
    ui.section(t("home.how.title"))
    s1, s2, s3 = st.columns(3)
    s1.markdown(ui.step(1, t("home.how.1.title"), t("home.how.1.body")), unsafe_allow_html=True)
    s2.markdown(ui.step(2, t("home.how.2.title"), t("home.how.2.body")), unsafe_allow_html=True)
    s3.markdown(ui.step(3, t("home.how.3.title"), t("home.how.3.body")), unsafe_allow_html=True)

    # ── Recipes ─────────────────────────────────────────────────────────
    ui.section(t("home.recipes.title"), t("home.recipes.subtitle"))
    cols = st.columns(len(config.RECIPES))
    for col, recipe in zip(cols, config.RECIPES):
        rid = recipe["id"]
        with col:
            with st.container(border=True):
                st.markdown(
                    f"<div style='font-size:1.6rem'>{recipe['icon']}</div>"
                    f"<div style='font-family:var(--cmn-font-display);font-weight:700;margin:.2rem 0'>"
                    f"{t(f'home.recipes.{rid}.title')}</div>"
                    f"<div style='color:var(--cmn-muted);font-size:.85rem;min-height:2.6em'>"
                    f"{t(f'home.recipes.{rid}.body')}</div>",
                    unsafe_allow_html=True,
                )
                if st.button(t("home.recipes.use"), key=f"recipe_{rid}", width="stretch"):
                    state.apply_sim_params(recipe["params"])
                    st.toast(t("home.recipes.applied"), icon="✨")
                    nav.go("run")

    # ── Features ────────────────────────────────────────────────────────
    ui.section(t("home.features.title"))
    ui.card_grid(
        [
            ("🧠", t("home.features.models"), t("home.features.models.body")),
            ("🗂️", t("home.features.jobs"), t("home.features.jobs.body")),
            ("🔮", t("home.features.viewer"), t("home.features.viewer.body")),
            ("🤖", t("home.features.assistant"), t("home.features.assistant.body")),
            ("🏁", t("home.features.batch"), t("home.features.batch.body")),
            ("🚀", t("home.features.hpc"), t("home.features.hpc.body")),
        ],
        columns=3,
    )

    # ── Recent jobs (persistent workspace) ─────────────────────────────
    ui.section(t("home.recent.title"))
    recent = jobs.list_jobs()
    if not recent:
        st.caption(t("home.recent.empty"))
    else:
        for m in recent[:8]:
            when = (m.get("finished") or m.get("created") or "")[11:19]
            head = m.get("headline") or m.get("message") or t(f"jobs.status.{m['status']}")
            st.markdown(
                ui.run_row(when, t(f"common.mode.{m['mode']}"), m["formula"], m["n_atoms"], head),
                unsafe_allow_html=True,
            )
        if st.button(f"🗂️ {t('home.recent.all')}"):
            nav.go("jobs")
