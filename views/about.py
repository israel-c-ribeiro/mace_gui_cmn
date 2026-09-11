"""Help & About — install guide, model catalogue, tips, citation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from modules import ui
from modules.i18n import t

_INSTALL = """\
# 1. clone
git clone {repo}.git
cd mace_gui_cmn

# 2. environment (conda for Python, pip for MACE — Windows, Linux, macOS)
conda env create -f environment.yml
conda activate mace

# 3. launch
streamlit run app.py
"""

_BIBTEX = """\
@inproceedings{batatia2022mace,
  title     = {MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author    = {Batatia, Ilyes and Kov{\\'a}cs, D{\\'a}vid P{\\'e}ter and Simm, Gregor N. C. and Ortner, Christoph and Cs{\\'a}nyi, G{\\'a}bor},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}

@article{batatia2024foundation,
  title   = {A foundation model for atomistic materials chemistry},
  author  = {Batatia, Ilyes and Benner, Philipp and Chiang, Yuan and others},
  journal = {arXiv preprint arXiv:2401.00096},
  year    = {2024}
}
"""


def render() -> None:
    ui.page_header(t("about.title"), t("about.subtitle"), "💡")

    c1, c2 = st.columns([1.1, 1])
    with c1:
        ui.section(t("about.install.title"))
        st.markdown(t("about.install.body"))
        st.code(_INSTALL.format(repo=config.APP_REPO), language="bash")

        ui.section(t("about.tips.title"))
        for i in range(1, 6):
            st.markdown(f"- {t(f'about.tips.{i}')}")

    with c2:
        ui.section(t("about.models.title"))
        rows = [
            {
                t("about.models.col.key"): k,
                t("about.models.col.family"): m["family"],
                t("about.models.col.train"): m["train"],
                t("about.models.col.size"): m["size"],
            }
            for k, m in config.MACE_MODELS.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(t("about.models.note"))

        ui.section(t("about.theme.title"))
        st.markdown(t("about.theme.body"))

    ui.section(t("about.cite.title"))
    st.markdown(t("about.cite.body"))
    st.code(_BIBTEX, language="bibtex")

    st.caption(t("about.license", lab=config.LAB_NAME))
