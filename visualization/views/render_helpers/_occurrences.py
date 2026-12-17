"""The Occurrences component: search and filter controls, a selectable table and the details of a selected sentence.

Shared by the Occurrences tab of the word analysis and the Corpus Explorer (DIAL-36), so both search, filter and show
a sentence the same way. Each caller lays the pieces out and builds its own table; the widget keys are the caller's.
"""
import html
import io
import sys
from collections.abc import Collection, Hashable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

_VIS_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _VIS_DIR.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "domain"))
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "utils"))
sys.path.insert(0, str(_VIS_DIR))
from _auth import audio_unlocked  # noqa: E402
from _help import chart_help  # noqa: E402
from _data import (  # noqa: E402
    ALPHA, LAMBDA, REGIONS, USE_GLOBAL_LEXICAL_NORMALIZATION, USE_SQUARED_POSITIONAL, SearchSide,
    resolve_audio_path,
)
from bipartite_matching import build_full_bipartite_graph, solve_matching  # noqa: E402
from i18n import localized, number, t  # noqa: E402
from occurrence_table import DELETION_LABEL, INSERTION_LABEL  # noqa: E402
from plot_helpers import plot_reduced_bipartite_graph_with_matching  # noqa: E402
from preprocessing import tokenize  # noqa: E402
from word_similarity_calculator import WordSimilarityCalculator  # noqa: E402

TABLE_HEIGHT = 380


def word_label(word: object) -> str:
    """A word as shown in a table or filter: the deletion/insertion labels in the current language."""
    if word == DELETION_LABEL:
        return t("labels.deleted")
    if word == INSERTION_LABEL:
        return t("labels.inserted")
    return word


# --- Filter controls ---

def search_input(container, key: str, help: str) -> str:
    """The free-text search box; matching is case-insensitive "contains" (see `corpus_search.contains_mask`)."""
    return container.text_input(t("occurrences.search"), key=f"{key}_search", persist_state="session",
                                placeholder=t("occurrences.search_placeholder"), help=help)


def show_radio(container, key: str, options: Collection[str], help: str) -> str:
    """Which rows to show (`occurrence_table.SHOW_*`): all of them, or only those where two transcripts differ."""
    return container.radio(t("occurrences.show"), options=list(options),
                           format_func=lambda option: t(f"occurrences.show_{option}"), horizontal=True,
                           key=localized(f"{key}_show"), persist_state="session", help=help)


def region_filter(container, key: str, regions_present: Collection[str]) -> list[str]:
    """Regions to narrow the table to, offering only the regions it has rows for."""
    return container.multiselect(t("occurrences.filter_region"), [r for r in REGIONS if r in set(regions_present)],
                                 key=f"{key}_regions", persist_state="session", placeholder=t("occurrences.all"),
                                 help=t("occurrences.filter_region_help"))


# --- Table ---

def selectable_table(rows: pd.DataFrame, total: int, *, key: str, column_config: dict, filter_state: Hashable,
                     count_key: str, show_dataset: bool, max_rows: int | None = None) -> pd.Series | None:
    """The filtered rows as a single-row-select table; returns the selected row of `rows`, or None.

    The table shows the `column_config` columns, plus "dataset" when `show_dataset`. Above it a caption counts the
    rows with the text `count_key`, e.g. "12 of 340 occurrences". The deletion/insertion labels in the word columns
    are shown in the current language. With `max_rows`, only the first rows are sent to the browser; the caption
    then says so. `filter_state` is part of the widget key, so a filter change clears the selection, which would
    otherwise point at another row.
    """
    shown = rows if max_rows is None else rows.head(max_rows)
    caption = t(count_key, shown=number(len(rows)), total=number(total))
    if len(shown) < len(rows):
        caption += t("occurrences.showing_first", n=number(len(shown)))
    st.caption(caption)

    columns = [c for c in column_config if c != "dataset"] + (["dataset"] if show_dataset else [])
    display = shown[columns].copy()
    for word_column in ("ref_word", "dit_word", "dat_word"):
        if word_column in display:
            display[word_column] = display[word_column].map(word_label)
    event = st.dataframe(display, width="stretch", height=TABLE_HEIGHT, hide_index=True,
                         column_config=column_config, on_select="rerun", selection_mode="single-row",
                         key=f"{key}_table_{hash(filter_state)}")
    if not event.selection.rows:
        return None
    return shown.iloc[event.selection.rows[0]]


# --- Selected sentence ---

def sentence_header(row: pd.Series) -> str:
    """Region, demographics and the end of the clip ID, e.g. '**ZH** · f · 30-39 · …a1b2c3.flac'."""
    # SDS-200 demographics are sparse; only show gender/age when present (else they render as "nan").
    demographics = " · ".join(str(v) for v in (row["gender"], row["age"]) if pd.notna(v))
    return f"**{row['dialect_region']}**" + (f" · {demographics}" if demographics else "") + f" · …{row['path'][-12:]}"


def render_sentence_details(row: pd.Series, sentence_rows: pd.DataFrame, word: str | None, dataset: str,
                            side: SearchSide = "reference", show_technical: bool = False) -> None:
    """Clip ID, audio player, reference + hypotheses, alignment HTML, and an optional technical alignment graph.

    `sentence_rows` are the sentence's alignments (REF -> DIT, REF -> DAT and DAT -> DIT). `word` is highlighted in
    the alignment as a `side` word; None highlights nothing. `show_technical` is whether the graph starts shown.
    """
    path = row["path"]
    st.markdown(f"**{t('details.clip_id')}** `{path}`")

    audio_file = resolve_audio_path(path, dataset)
    if audio_file is None:
        st.caption(t("details.audio_missing", path=path))
    elif not audio_unlocked():
        # Audio is the only gated feature: without the session unlock we never call st.audio,
        # so no media URL is minted and the clips can't be crawled.
        st.caption(t("details.audio_locked"))
    else:
        audio_key = f"audio_loaded_{path}"
        loaded = st.session_state.get(audio_key, False)
        if not loaded and st.button(t("details.load_audio"), key=f"load_{path}", help=t("details.load_audio_help")):
            st.session_state[audio_key] = True
            loaded = True
        if loaded:
            st.audio(str(audio_file))

    st.markdown(
        f"**{t('details.reference')}:** {row['reference']}  \n"
        f"**{t('details.hypothesis_dit')}:** {row['dit_hypothesis']}  \n"
        f"**{t('details.hypothesis_dat')}:** {row['dat_hypothesis']}"
    )

    dat_cols = _alignment_columns(sentence_rows[sentence_rows["model"] == "dialect-aware"])
    dit_cols = _alignment_columns(sentence_rows[sentence_rows["model"] == "dialect-ignorant"])
    dat_dit_cols = _alignment_columns(sentence_rows[sentence_rows["model"] == "dat-dit"])

    # A reference word is on the reference row of REF -> DIT and REF -> DAT; a DAT word is on the DAT row of
    # REF -> DAT (its hypothesis) and DAT -> DIT (its source).
    is_dat = side == "dat"
    st.markdown(_render_alignment_html(dit_cols, t("details.hypothesis_dit"), searched_word=None if is_dat else word),
                unsafe_allow_html=True)
    st.markdown(_render_alignment_html(dat_cols, t("details.hypothesis_dat"), searched_word=word,
                                       searched_row="hyp" if is_dat else "ref"),
                unsafe_allow_html=True)
    st.markdown(_render_alignment_html(dat_dit_cols, t("details.hypothesis_dit"), searched_word=word if is_dat else None,
                                       ref_label=t("details.hypothesis_dat")),
                unsafe_allow_html=True)
    chart_help(t("details.alignment_shows") if word is not None else t("details.alignment_shows_plain"),
               t("details.alignment_use"))

    if st.checkbox(t("details.technical"), value=show_technical, key=f"graph_{path}",
                   help=t("details.technical_help")):
        png_dit = _reduced_graph_png(row["reference"], row["dit_hypothesis"])

        if png_dit is not None:
            st.markdown(f"**REF → DIT: {t('details.matching')}**")
            st.image(png_dit)
        png_dat = _reduced_graph_png(row["reference"], row["dat_hypothesis"])

        if png_dat is not None:
            st.markdown(f"**REF → DAT: {t('details.matching')}**")
            st.image(png_dat)
        png_dat_dit = _reduced_graph_png(row["dat_hypothesis"], row["dit_hypothesis"])

        if png_dat_dit is not None:
            st.markdown(f"**DAT → DIT: {t('details.matching')}**")
            st.image(png_dat_dit)


# --- Alignment helpers ---

_LABEL_STYLE = (
    "padding: 4px 12px; font-weight: 600; text-align: center; color: #888; "
    "white-space: nowrap; border-bottom: 1px solid #eee;"
)


@st.cache_data(max_entries=64, show_spinner=True)
def _reduced_graph_png(reference: str, hypothesis: str) -> bytes | None:
    """Run the bipartite solver and return the rendered matching as PNG bytes."""
    ref_words = tokenize(reference)
    hyp_words = tokenize(hypothesis)

    if not ref_words and not hyp_words:
        return None

    calc = WordSimilarityCalculator(
        sent_len=max(len(ref_words), len(hyp_words)),
        alpha=ALPHA, lambda_=LAMBDA,
        use_global_lexical_normalization=USE_GLOBAL_LEXICAL_NORMALIZATION,
        use_squared_positional=USE_SQUARED_POSITIONAL,
    )
    G = build_full_bipartite_graph(ref_words, hyp_words, calc)
    matching = solve_matching(G)

    fig = plot_reduced_bipartite_graph_with_matching(G, matching)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)

    return buf.getvalue()


def _alignment_columns(rows: pd.DataFrame) -> list[dict]:
    """Convert per-(path, model) alignment rows into ordered display columns.

    Substitutions and deletions are placed in reference-index order; insertions
    are interleaved by their hypothesis index relative to surrounding substitutions.
    """
    records = rows.to_dict("records")
    substitutions_deletions = sorted(
        [r for r in records if pd.notna(r["reference_index"])],
        key=lambda r: r["reference_index"],
    )
    insertions = sorted(
        [r for r in records if pd.isna(r["reference_index"])],
        key=lambda r: r["hypothesis_index"],
    )

    columns: list[dict] = []
    insertion_iter = iter(insertions)
    next_insertion = next(insertion_iter, None)

    for row in substitutions_deletions:
        if pd.isna(row["hypothesis_index"]):
            columns.append({"ref": row["reference_word"], "hyp": "ε", "kind": "deletion"})
            continue
        while next_insertion is not None and next_insertion["hypothesis_index"] < row["hypothesis_index"]:
            columns.append({"ref": "ε", "hyp": next_insertion["hypothesis_word"], "kind": "insertion"})
            next_insertion = next(insertion_iter, None)
        kind = "match" if row["reference_word"] == row["hypothesis_word"] else "substitution"
        columns.append({"ref": row["reference_word"], "hyp": row["hypothesis_word"], "kind": kind})

    while next_insertion is not None:
        columns.append({"ref": "ε", "hyp": next_insertion["hypothesis_word"], "kind": "insertion"})
        next_insertion = next(insertion_iter, None)

    return columns


def _render_alignment_html(columns: list[dict], hyp_label: str,
                           searched_word: str | None = None,
                           ref_label: str | None = None, searched_row: str = "ref") -> str:
    """Build a 2-row HTML alignment table; highlights the columns whose `searched_row` ("ref" or "hyp") word
    == searched_word. The top row is labelled `ref_label`, by default the reference."""
    ref_label = t("details.reference") if ref_label is None else ref_label
    ref_cells = [f'<td style="{_LABEL_STYLE}">{html.escape(ref_label)}</td>']
    hyp_cells = [f'<td style="{_LABEL_STYLE}">{html.escape(hyp_label)}</td>']
    for col in columns:
        is_searched = searched_word is not None and col[searched_row] == searched_word
        bg = " background-color: rgba(247, 181, 0, 0.4);" if is_searched else ""
        base = f"padding: 4px 10px;{bg} border-bottom: 1px solid #eee;"
        ref_style = base + (" color: #999; font-style: italic;" if col["kind"] == "insertion" else "")
        hyp_style = base + (" color: #999; font-style: italic;" if col["kind"] == "deletion" else "")
        ref_cells.append(f'<td style="{ref_style}">{html.escape(str(col["ref"]))}</td>')
        hyp_cells.append(f'<td style="{hyp_style}">{html.escape(str(col["hyp"]))}</td>')

    table_style = "border-collapse: collapse; font-family: ui-monospace, monospace; font-size: 0.95em;"
    return (
        f'<div style="overflow-x: auto; margin-bottom: 6px;">'
        f'<table style="{table_style}">'
        f'<tr>{"".join(ref_cells)}</tr>'
        f'<tr>{"".join(hyp_cells)}</tr>'
        f'</table></div>'
    )
