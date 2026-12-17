"""Word-cloud overview for the Dialect Word Analysis page."""
from collections.abc import Callable

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_echarts import JsCode, st_echarts

from _data import REGION_COLORS, CloudMode, SearchSide, pair_region_counts, tfidf_matrix_pairs
from _help import chart_help

_TABLE_COLUMNS = ["pair", "TF-IDF", "peak region", "count"]
_TOP_N = 200
WORD_CLOUD_KEY = "word_cloud"

# The pairs the word cloud shows for each search side.
CLOUD_MODES: dict[SearchSide, CloudMode] = {"reference": "ref_dit", "dat": "dat_dit"}

_MODE_PAIR_LABEL: dict[CloudMode, str] = {
    "ref_dit": "(ref, DIT-hyp)",
    "dat_dit": "(DAT-hyp, DIT-hyp)",
}


def render_caption(mode: CloudMode = "ref_dit") -> None:
    """Help text under the word cloud."""
    pair = "reference word → what Whisper (DIT) wrote" if mode == "ref_dit" else \
        "what the FHNW model (DAT) wrote → what Whisper (DIT) wrote"
    opens = "the reference word" if mode == "ref_dit" else "the DAT word"
    chart_help(
        f"Word pairs ({pair}) that are typical for one region. Bigger = more typical (TF-IDF), "
        "colour = the region where the pair is most typical.",
        f"Hover a pair for its numbers and click it to analyse {opens}. "
        "Switch 'Search by' in the sidebar to see the pairs of the other search.",
    )


def compute_top_table(selected_regions: list[str], include_preterite: bool,
                      mode: CloudMode, dataset: str) -> pd.DataFrame:
    """Top-N pairs ranked by max TF-IDF across the selected regions, for the chosen mode."""
    matrix, vocab, _word_to_idx, region_order = tfidf_matrix_pairs(include_preterite, mode, dataset)

    selected_idx = [i for i, r in enumerate(region_order) if r in selected_regions]

    if not selected_idx:
        return pd.DataFrame(columns=_TABLE_COLUMNS)

    sub_matrix = matrix[selected_idx, :]
    scores = sub_matrix.max(axis=0)

    nonzero = np.flatnonzero(scores > 0)
    if nonzero.size == 0:
        return pd.DataFrame(columns=_TABLE_COLUMNS)

    order = nonzero[np.argsort(-scores[nonzero])][:_TOP_N]

    peak_region_indices = sub_matrix.argmax(axis=0)
    selected_region_names = [region_order[i] for i in selected_idx]

    counts_by_pair_region = pair_region_counts(dataset, tuple(selected_regions), include_preterite, mode)

    def peak_over_total(pair_str: str, peak_region: str) -> str:
        if pair_str not in counts_by_pair_region.index:
            return "0/0"
        row = counts_by_pair_region.loc[pair_str]
        return f"{int(row.get(peak_region, 0))}/{int(row.sum())}"

    return pd.DataFrame({
        "pair": [_decode_pair(vocab[i]) for i in order],
        "TF-IDF": scores[order],
        "peak region": [selected_region_names[int(peak_region_indices[i])] for i in order],
        "count": [
            peak_over_total(vocab[i], selected_region_names[int(peak_region_indices[i])])
            for i in order
        ],
    })


def render_word_cloud(table: pd.DataFrame, on_click: Callable[[], None]) -> None:
    """Word cloud sized by TF-IDF, colored by peak region; hover shows score and count.

    `on_click` runs when a pair is clicked; the pair is in the `WORD_CLOUD_KEY` session state entry.
    """
    cloud_data = [
        {
            "name": str(row["pair"]),
            "value": float(row["TF-IDF"]),
            "peak": str(row["peak region"]),
            "count": str(row["count"]),
            "textStyle": {"color": REGION_COLORS.get(row["peak region"], "#333")},
        }
        for _, row in table.iterrows()
    ]
    option = {
        "tooltip": {
            "show": True,
            "formatter": JsCode(
                "function(p){return p.name + '<br/>TF-IDF: ' + p.value.toFixed(5) + "
                "'<br/>peak: ' + (p.data.peak || '—') + "
                "'<br/>count: ' + p.data.count;}"
            ),
        },
        "series": [{
            "type": "wordCloud",
            "shape": "circle",
            "left": "center",
            "top": "center",
            "width": "100%",
            "height": "100%",
            "sizeRange": [14, 80],
            "rotationRange": [-30, 30],
            "rotationStep": 15,
            "gridSize": 8,
            "drawOutOfBound": False,
            "emphasis": {
                "focus": "self",
                "textStyle": {"shadowBlur": 8, "shadowColor": "#999"},
            },
            "data": cloud_data,
        }],
    }
    # The timestamp makes every click a new value, so the same pair can be opened again after going back.
    st_echarts(
        options=option,
        height="400px",
        key=WORD_CLOUD_KEY,
        events={"click": "function(params) { return {name: params.name, at: Date.now()}; }"},
        on_change=on_click,
    )
    _render_region_legend(table)


def render_top_candidates_expander(table: pd.DataFrame, mode: CloudMode = "ref_dit") -> None:
    """Collapsible table listing the top regionally distinctive substitution pairs."""
    pair_label = _MODE_PAIR_LABEL[mode]
    pair_help = (
        "(ref, DIT-hyp) pair: Standard German reference word -> DIT (Whisper) hypothesis."
        if mode == "ref_dit"
        else "(DAT-hyp, DIT-hyp) pair: DAT (FHNW) hypothesis word -> DIT (Whisper) hypothesis."
    )
    column_config = {
        "pair": st.column_config.TextColumn(help=pair_help),
        "TF-IDF": st.column_config.NumberColumn(
            help=f"For each pair, the highest TF-IDF across the selected regions is shown. "
                 f"Documents = all 7 dialect regions; terms = {pair_label} pairs. "
                 "Higher = pair is more distinct to its specific region.",
            format="%.5f",
        ),
        "peak region": st.column_config.TextColumn(
            help="The selected region where this pair's TF-IDF is highest.",
        ),
        "count": st.column_config.TextColumn(
            help="Count in highest TF-IDF region / total count across the selected regions.",
        ),
    }
    with st.expander("Top Dialect Specific Candidates"):
        st.dataframe(table, width="stretch", hide_index=True, column_config=column_config)
        chart_help("The pairs from the word cloud as a list, most region-typical first.",
                   "Click a column header to sort; hover it to see what the column means.")


def _decode_pair(p: str) -> str:
    """'ref+hyp' (internal) → 'ref → hyp' (display)."""
    ref, hyp = p.split("+", 1)
    return f"{ref} → {hyp}"


def _render_region_legend(table: pd.DataFrame) -> None:
    """Inline color legend below the cloud, listing only regions that appear as peaks."""
    peaks_in_view = [r for r in REGION_COLORS if (table["peak region"] == r).any()]

    if not peaks_in_view:
        return

    swatches = " &nbsp; ".join(
        f'<span style="display:inline-block;width:12px;height:12px;background:{REGION_COLORS[r]};'
        f'margin-right:4px;vertical-align:middle;border-radius:2px;"></span>{r}'
        for r in peaks_in_view
    )
    st.markdown(
        f'<div style="text-align:center;font-size:0.9em;">{swatches}</div>',
        unsafe_allow_html=True,
    )
