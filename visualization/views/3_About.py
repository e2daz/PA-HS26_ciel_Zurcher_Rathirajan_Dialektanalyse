"""About: what the tool does, which data it uses and how to read the results (DIAL-37).

The figures in the dataset table were checked against the data the app loads (sentences with alignments, after the
usability filter). Re-check them when the transcripts or alignments are rebuilt.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from i18n import number, t

REPO_URL = "https://github.com/e2daz/PA-HS26_ciel_Zurcher_Rathirajan_Dialektanalyse"
BA_REPO_URL = "https://github.com/michamettler/BA-FS26_ciel_Mettler_Dialektanalyse"
CONTACT = "ciel@zhaw.ch"
# Transparent PNGs from experiments/regions/export_region_map.py; they differ only in the legend text colour.
REGION_MAPS = Path(__file__).resolve().parents[1] / "assets"

# Input -> two transcripts -> alignment with the reference -> comparison. The labels are `about.graph_<node>`.
def _how_it_works() -> str:
    label = {node: t(f"about.graph_{node}").replace("\n", "\\n")
             for node in ("audio", "dat", "dit", "ref", "align", "compare")}
    return f"""
digraph {{
  rankdir=LR;
  node [shape=box, style="rounded,filled", fillcolor="#f4f6fa", color="#9aa5b8", fontname="Helvetica", fontsize=11];
  edge [color="#9aa5b8"];
  audio [label="{label['audio']}"];
  dat [label="{label['dat']}", fillcolor="#e3eaf5"];
  dit [label="{label['dit']}", fillcolor="#fbeadf"];
  ref [label="{label['ref']}"];
  align [label="{label['align']}"];
  compare [label="{label['compare']}"];
  audio -> dat; audio -> dit;
  dat -> align; dit -> align; ref -> align;
  align -> compare;
}}
"""


def _datasets() -> pd.DataFrame:
    """The figures were checked against the data the app loads (see the module docstring)."""
    return pd.DataFrame(
        {
            "STT4SG-350": [number(198274), number(136526), number(219), "7", t("about.ds_balanced_yes", n=number(25000))],
            "SDS-200": [number(95203), number(64966), number(1026), "7", t("about.ds_balanced_no")],
        },
        index=[t(f"about.ds_row_{row}") for row in ("sentences", "no_preterite", "speakers", "regions", "balanced")],
    )


# The page cards: page file, title key, description key.
PAGES = [
    ("views/1_Dialect_Word_Analysis.py", "nav.word_analysis", "about.page_word_analysis"),
    ("views/4_Corpus_Explorer.py", "nav.corpus_explorer", "about.page_corpus_explorer"),
    ("views/2_Regional_Distance.py", "nav.regional_distance", "about.page_regional_distance"),
]

st.title(t("about.title"))
st.markdown(t("about.intro"))
st.info(t("about.audio_access", contact=CONTACT), icon=":material/lock:")

# --- How it works ---
st.header(t("about.how_title"))
st.graphviz_chart(_how_it_works(), width="stretch")
st.markdown(t("about.how_body"))

# --- Datasets ---
st.header(t("about.datasets_title"))
st.markdown(t("about.datasets_intro"))
st.table(_datasets())
st.caption(t("about.datasets_caption"))

st.subheader(t("about.left_out_title"))
st.markdown(t("about.left_out_body", stt=number(250), sds=number(6700)))

# --- Regions ---
st.header(t("about.regions_title"))
st.markdown(t("about.regions_intro"))
# One image for both themes: st.context.theme can be wrong on first load and after a theme switch, so the map
# is drawn to read on either background (see experiments/regions/export_region_map.py).
st.image(str(REGION_MAPS / "dialect_regions.png"), width=820)
st.caption(t("about.regions_caption"))

# --- Normalization ---
st.header(t("about.normalization_title"))
st.markdown(t("about.normalization_body"))

# --- Pages ---
st.header(t("about.pages_title"))
for path, title_key, description_key in PAGES:
    with st.container(border=True):
        st.page_link(path, label=t(title_key), icon=":material/arrow_forward:")
        st.markdown(t(description_key))

# --- Limitations ---
st.header(t("about.limitations_title"))
st.markdown(t("about.limitations_body"))

with st.expander(t("about.methodology_title"), icon=":material/science:"):
    st.markdown(t("about.methodology_body", repo=REPO_URL))

# --- Credits ---
st.divider()
st.subheader(t("about.credits_title"))
st.markdown(t("about.credits_body", repo=REPO_URL, ba_repo=BA_REPO_URL, contact=CONTACT))
