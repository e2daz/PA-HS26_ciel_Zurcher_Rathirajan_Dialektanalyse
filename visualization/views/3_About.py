"""About: what the tool does, which data it uses and how to read the results (DIAL-37).

The figures in the dataset table were checked against the data the app loads (sentences with alignments, after the
usability filter). Re-check them when the transcripts or alignments are rebuilt.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_URL = "https://github.com/e2daz/PA-HS26_ciel_Zurcher_Rathirajan_Dialektanalyse"
BA_REPO_URL = "https://github.com/michamettler/BA-FS26_ciel_Mettler_Dialektanalyse"
CONTACT = "ciel@zhaw.ch"
# Transparent PNGs from experiments/regions/export_region_map.py; they differ only in the legend text colour.
REGION_MAPS = Path(__file__).resolve().parents[1] / "assets"

# Input -> two transcripts -> alignment with the reference -> comparison.
HOW_IT_WORKS = """
digraph {
  rankdir=LR;
  node [shape=box, style="rounded,filled", fillcolor="#f4f6fa", color="#9aa5b8", fontname="Helvetica", fontsize=11];
  edge [color="#9aa5b8"];
  audio [label="Swiss German\\naudio clip"];
  dat [label="DAT\\nFHNW STT4SG model", fillcolor="#e3eaf5"];
  dit [label="DIT\\nWhisper large-v2", fillcolor="#fbeadf"];
  ref [label="Standard German\\nreference sentence"];
  align [label="Word alignment\\nwith the reference"];
  compare [label="Comparison:\\nwhere DIT differs\\nand DAT does not"];
  audio -> dat; audio -> dit;
  dat -> align; dit -> align; ref -> align;
  align -> compare;
}
"""

DATASETS = pd.DataFrame(
    {
        "STT4SG-350": ["198,274", "136,526", "219", "7", "Yes, about 25,000 sentences per region"],
        "SDS-200": ["95,203", "64,966", "1,026", "7", "No"],
    },
    index=["Sentences", "Without preterite sentences", "Speakers", "Dialect regions", "Balanced subset"],
)

PAGES = [
    ("views/1_Dialect_Word_Analysis.py", "Dialect Word Analysis",
     "Look up one word and see what DIT and DAT wrote for it. Search by a Standard German reference word, or by a "
     "word DIT wrote to see which reference words it stood for. The tabs: **Overview** (all variants and how often "
     "they occur), **Levenshtein** (variants arranged by how many letters they differ), **Regions** (which "
     "variant appears in which dialect region) and **Occurrences** (every sentence with audio and word "
     "alignment)."),
    ("views/4_Corpus_Explorer.py", "Corpus Explorer",
     "Free-text search over every sentence of the corpora: the reference and both transcripts. Filter by canton, "
     "gender and age, and open a sentence to hear it and see its alignment."),
    ("views/2_Regional_Distance.py", "Regional Distance",
     "Which dialect region is furthest from Standard German. For every region it compares how far DIT and DAT "
     "are from the reference per word; the bigger the gap between the two, the stronger the dialect."),
]

st.title("About")

st.markdown(
    "This tool looks for dialect words in Swiss German speech. It compares two speech recognition systems on the "
    "same recordings: one trained on Swiss German and one that has never heard it. Where the second one gets a "
    "word wrong and the first one doesn't, the speaker probably used a dialect form."
)

st.info(
    "**Audio access.** The recordings come from the STT4SG-350 and SDS-200 corpora, which are licensed. That is "
    "why audio playback needs a password and why downloading or crawling the clips is not allowed. To get "
    f"access, write to **{CONTACT}**. Everything except the audio works without a password.",
    icon=":material/lock:",
)

# --- How it works ---
st.header("How it works")
st.graphviz_chart(HOW_IT_WORKS, width="stretch")
st.markdown(
    """
Every clip is transcribed twice into Standard German:

- **DAT (Dialect-Aware Transcript)** comes from the FHNW STT4SG model, which was trained on Swiss German. It
  usually writes the sentence the speaker meant.
- **DIT (Dialect-Ignorant Transcript)** comes from Whisper large-v2, a general-purpose model. It doesn't know
  Swiss German, so it writes the Standard German words that *sound* closest to what it heard.

Both transcripts are aligned word by word with the reference sentence the speaker read out. If DAT matches the
reference but DIT wrote something else, that difference is most likely caused by the dialect.

An example from Basel: the reference says *"Am **Abend** wurde die Polizistin …"*. DAT writes *Abend*, but DIT
writes *"Am **oben** wurde die Polizistin …"*. Basel German says something close to *Oobe* for *Abend*, and that
is what Whisper heard. So *oben* shows up in the tool as a dialect variant of *Abend*, and almost only in Basel.
"""
)

# --- Datasets ---
st.header("Datasets")
st.markdown("Two Swiss German speech corpora feed the analysis. On the analysis pages, use **Dataset** in the "
            "sidebar to switch between them or combine both.")
st.table(DATASETS)
st.caption(
    "Counts after the usability filter below. Regional Distance uses the balanced subset of STT4SG-350, so every "
    "region weighs the same. SDS-200 has no such subset, so the page uses all its sentences and shows a note."
)

st.subheader("Which sentences are left out")
st.markdown(
    """
The **usability filter** drops clips that can't be compared fairly: silent files, clips marked as not
transcribable, clips spoken at an unrealistic speed (words per second) and, in SDS-200, clips the corpus
itself marks as invalid. Clips where a transcription failed are dropped too. This removes about 250 clips from
STT4SG-350 and about 6,700 from SDS-200.

**Preterite sentences** are hidden by default (toggle *Include Preterite sentences* in the sidebar of the
analysis pages). Swiss German
has no simple past: where the reference reads *"Er war krank"*, a speaker says *"Er isch chrank gsi"* (he has
been ill). The speaker then says a different sentence than the reference, and the resulting differences come
from grammar, not from dialect vocabulary or pronunciation. About a third of all sentences are in the preterite.
"""
)

# --- Regions ---
st.header("Dialect regions")
st.markdown(
    "The corpora group speakers into seven regions: **Basel**, **Bern**, **Graubünden**, **Innerschweiz**, "
    "**Ostschweiz**, **Wallis** and **Zürich**. The colours are the same as in the charts of the app."
)
# One image for both themes: st.context.theme can be wrong on first load and after a theme switch, so the map
# is drawn to read on either background (see experiments/regions/export_region_map.py).
st.image(str(REGION_MAPS / "dialect_regions.png"), width=820)
st.caption(
    "Aargau is hatched because its speakers belong to different regions depending on where they live. The grey "
    "cantons (Geneva, Vaud, Neuchâtel, Jura and Ticino) are French- or Italian-speaking and not part of the corpora."
)

# --- Normalization ---
st.header("Text normalization")
st.markdown(
    """
Before the words are compared, every sentence is cleaned up the same way:

- everything is lowercased, and *ß* becomes *ss*;
- numbers written as words become digits (*zwanzig* → *20*, *ersten* → *1*);
- symbols and units are spelled the same way (*%* → *prozent*, *Franken* → *fr*, *Kilometer* → *km*);
- punctuation is removed.

The reference, DAT and DIT don't format text the same way. Whisper writes *51%* where the reference has *51
Prozent*, for example. Without this step, such formatting differences would be counted as dialect differences.
"""
)

# --- Pages ---
st.header("Pages")
for path, title, description in PAGES:
    with st.container(border=True):
        st.page_link(path, label=title, icon=":material/arrow_forward:")
        st.markdown(description)

# --- Limitations ---
st.header("Limitations")
st.markdown(
    """
- Not every DIT error comes from the dialect. Background noise, Whisper inventing words that weren't said
  (hallucinations) and proper names also lead to differences.
- The word alignments are computed automatically and can be wrong, especially when a transcript is very
  different from the reference.
- DAT isn't perfect either. Where DAT also differs from the reference, the tool can't tell which model is right.
- The normalization covers the common cases (numbers, units, symbols) but not every spelling variant.
"""
)

with st.expander("Methodology (technical details)", icon=":material/science:"):
    st.markdown(
        f"""
The alignments are computed offline by `experiments/analysis/build_alignment_table.py` and loaded by the app
as parquet files. For each sentence pair (reference → DIT, reference → DAT and DAT → DIT), the words of both
sides form a weighted bipartite graph. A matching solver then picks the cheapest one-to-one assignment, where a
word can also stay unmatched (a deletion or an insertion, shown as ε).

The similarity of a word pair mixes how alike the two words are (Levenshtein ratio) with how close their positions
in the sentence are; α = 0.85 is the weight of the lexical part. A matched pair costs 1 − similarity, and every
unmatched word costs λ = 0.45. Both values were calibrated against a hand-annotated sample.
The Occurrences tab shows this matching for a single sentence under *Show technical alignment*.

Regional Distance adds up these costs per sentence, divides the sum by the number of reference words and
averages it per region, separately for DIT and DAT. The difference DIT − DAT is the dialect signal.

The code, the pipeline and the calibration are in the [repository]({REPO_URL}).
"""
    )

# --- Credits ---
st.divider()
st.subheader("Credits and citation")
st.markdown(
    f"""
Built by **Vibishek Rathirajan** and **Eric Zürcher** as a project thesis (PA) at ZHAW, autumn semester 2026,
supervised by **Mark Cieliebak**. It extends the bachelor's thesis of **Micha Mettler** (ZHAW, spring 2026),
which built the alignment pipeline and the first version of the app. The dialect-aware STT4SG model (DAT) comes
from **FHNW**.

**Citing the tool**

> Rathirajan, V., & Zürcher, E. (2026). *Dialektanalyse: dialect words in Swiss German speech recognition*.
> Project thesis, ZHAW School of Engineering. {REPO_URL}

> Mettler, M. (2026). *Word Alignment for Swiss German ASR-Based Dialect Analysis: A Weighted Bipartite Matching
> Approach*. Bachelor's thesis, ZHAW School of Engineering. {BA_REPO_URL}

**Citing the datasets**

> Plüss, M., et al. (2023). STT4SG-350: A Speech Corpus for All Swiss German Dialect Regions. In *Proceedings
> of the 61st Annual Meeting of the Association for Computational Linguistics (ACL 2023)*.

> Plüss, M., et al. (2022). SDS-200: A Swiss German Speech to Standard German Text Corpus. In *Proceedings of
> the 13th Language Resources and Evaluation Conference (LREC 2022)*.

Questions or audio access: **{CONTACT}**
"""
)
