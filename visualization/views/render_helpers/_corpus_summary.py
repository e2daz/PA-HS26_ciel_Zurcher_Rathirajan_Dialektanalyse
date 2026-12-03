"""Summary panel of the Corpus Explorer: what the current search and filters match, beside the search (DIAL-36)."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

_VIS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_VIS_DIR.parent / "scripts" / "domain"))
sys.path.insert(0, str(_VIS_DIR))
from _data import REGION_COLORS, REGIONS  # noqa: E402
from corpus_search import region_breakdown, term_counts  # noqa: E402

_TERM_LABELS = {"reference": "In reference", "dit_hypothesis": "In DIT", "dat_hypothesis": "In DAT"}
_TERM_HELP = {
    "reference": "How often the search text occurs in the reference sentences, inside words too.",
    "dit_hypothesis": "How often Whisper (DIT) wrote the search text, inside words too. Compare it with the "
                      "reference to see how often DIT keeps or replaces it.",
    "dat_hypothesis": "How often the FHNW model (DAT) wrote the search text, inside words too.",
}


def _percent(value: float) -> str:
    return "< 0.1 %" if 0 < value < 0.1 else f"{value:.1f} %"


def render_hit_summary(matches: pd.DataFrame, sentences: pd.DataFrame, search: str,
                       term_rows: pd.DataFrame) -> None:
    """Hit counts in tiles like the word analysis Overview, then the matches per region.

    `matches` are the listed sentences, `sentences` every sentence of the sidebar selection. `term_rows` are the
    sentences the search-text counts run over: the filtered sentences with the text in any of the three texts, so
    the counts compare the reference, DIT and DAT whichever text the search is limited to.
    """
    col_sentences, col_share, col_speakers = st.columns(3)
    col_sentences.metric("Sentences", f"{len(matches):,}",
                         help="Sentences that match the search and filters, of every sentence in the sidebar "
                              "selection.")
    col_share.metric("Share", _percent(len(matches) / len(sentences) * 100 if len(sentences) else 0.0),
                     help=f"The matching sentences' share of the {len(sentences):,} sentences in the sidebar "
                          "selection.")
    col_speakers.metric("Speakers", f"{matches['client_id'].nunique():,}",
                        help="Different speakers of the matching sentences.")

    if search.strip():
        counts = term_counts(term_rows, search)
        for col, (column, value) in zip(st.columns(3), counts.items()):
            col.metric(_TERM_LABELS[column], f"{value:,}", help=_TERM_HELP[column])

    if matches["dataset"].nunique() > 1 or sentences["dataset"].nunique() > 1:
        per_corpus = matches["dataset"].value_counts()
        st.caption(" · ".join(f"{name}: {per_corpus.get(name, 0):,} sentences"
                              for name in sorted(sentences["dataset"].unique())))

    _render_region_chart(matches, sentences)


def _render_region_chart(matches: pd.DataFrame, sentences: pd.DataFrame) -> None:
    """Matching sentences per region, one bar per region of the selection (also those without a match)."""
    breakdown = region_breakdown(matches, sentences)
    if breakdown.empty:
        return
    regions = [r for r in REGIONS if r in set(breakdown["dialect_region"])]

    base = alt.Chart(breakdown).encode(
        # No x-axis: every bar carries its count, and leaving it out keeps the panel no taller than the filters
        # beside it. The domain leaves room after the longest bar so its label is not cut off.
        x=alt.X("matches:Q", axis=None,
                scale=alt.Scale(domain=[0, max(int(breakdown["matches"].max()), 1) * 1.15])),
        # Every region named: Vega-Lite would otherwise drop labels it considers too close together.
        y=alt.Y("dialect_region:N", sort=regions, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=0)),
        tooltip=[
            alt.Tooltip("dialect_region:N", title="Region"),
            alt.Tooltip("matches:Q", title="Matching sentences", format=",d"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=16).encode(
        # The app's region colours, so a region looks the same on every page.
        color=alt.Color("dialect_region:N", legend=None,
                        scale=alt.Scale(domain=regions, range=[REGION_COLORS[r] for r in regions])),
    )
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("matches:Q", format=",d"))
    st.altair_chart((bars + labels).properties(height=26 * len(regions)), width="stretch")
