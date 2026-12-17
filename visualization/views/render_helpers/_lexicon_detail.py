"""Detail view for the Dialect Word Analysis page."""
import html
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

_VIS_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _VIS_DIR.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "domain"))
sys.path.insert(0, str(_VIS_DIR))
from _auth import render_audio_gate  # noqa: E402
from _help import chart_help  # noqa: E402
from _layout import control_stack  # noqa: E402
from _data import CloudMode, SearchSide, tfidf_matrix_pairs  # noqa: E402
from i18n import localized, number, t  # noqa: E402
from views.render_helpers import _levenshtein_graph, _occurrences as occurrences  # noqa: E402
from lexicon_graph import build_levenshtein_ring_graph  # noqa: E402
from occurrence_table import (  # noqa: E402
    INSERTION_LABEL, SHOW_ALL, SHOW_DIT_DIFFERS, SHOW_MODELS_DIFFER, build_occurrence_table,
    filter_occurrences, words_by_frequency,
)

def _hypothesis_table_columns() -> dict:
    """Columns of the reference Overview's variant tables (the word column is set by `_hypothesis_column_config`)."""
    return {
        "count": st.column_config.NumberColumn(t("overview.col_count"), help=t("overview.col_count_help")),
        "mean sim": st.column_config.NumberColumn(t("overview.col_sim"), help=t("overview.col_sim_help")),
        "TF-IDF": st.column_config.NumberColumn(help=t("overview.col_tfidf_help"), format="%.5f"),
    }

# All of these go to the graph at once, so the variant count can change there without a rerun.
_GRAPH_MAX_VARIANTS = 100

# Overview tables of a searched DAT word (DIAL-38): the DIT words aligned to it and the reference words behind it.
def _dat_variant_table_columns() -> dict:
    return {
        "hypothesis_word": st.column_config.TextColumn(
            t("overview.col_word", model="DIT"), help=t("overview.dat_col_dit_help", deleted=t("labels.deleted"))),
        "count": st.column_config.NumberColumn(t("overview.col_count"), help=t("overview.dat_col_count_help")),
        "mean sim": st.column_config.NumberColumn(t("overview.col_sim"), help=t("overview.dat_col_sim_help")),
        "TF-IDF": st.column_config.NumberColumn(help=t("overview.dat_col_tfidf_help"), format="%.5f"),
    }


def _dat_reference_table_columns() -> dict:
    return {
        "reference_word": st.column_config.TextColumn(
            t("overview.dat_ref_word"), help=t("overview.dat_ref_word_help", inserted=t("labels.inserted"))),
        "count": st.column_config.NumberColumn(t("overview.col_count"), help=t("overview.dat_ref_count_help")),
        "mean sim": st.column_config.NumberColumn(t("overview.col_sim"), help=t("overview.dat_ref_sim_help")),
    }

# Rankings of the ring graph; their labels are `levenshtein.rank_<ranking>`.
_GRAPH_RANKINGS = ("tfidf", "count", "similarity")

_VARIANT_TABLE_HEIGHT = 350

# Words that open another analysis get an arrow in their own cell, e.g. "abends →" (DIAL-35). The column title
# names the view the arrow opens, so a reader sees whether it is the reference or the DAT view (DIAL-38).
_OPEN_ARROW = " →"
_OPEN_CLICKS_KEY = "_overview_open_clicks"

# Streamlit groups both step buttons right of the field; this matches the ring graph's "− n +" steppers.
_REGION_VARIANTS_CSS = """
<style>
  .st-key-region_dist_top_n [data-testid="stNumberInputContainer"] {
    width: auto; height: auto; gap: 4px; align-items: center; background: transparent; border: none; overflow: visible;
  }
  .st-key-region_dist_top_n [data-testid="stNumberInputContainer"] > div { display: contents; }
  .st-key-region_dist_top_n input, .st-key-region_dist_top_n button[data-testid^="stNumberInputStep"] {
    height: 28px; border: 1px solid rgba(128, 128, 128, 0.45); border-radius: 4px;
  }
  .st-key-region_dist_top_n input { flex: none; width: 3.2em; padding: 3px; text-align: center; }
  .st-key-region_dist_top_n button[data-testid^="stNumberInputStep"] { width: 30px; }
  .st-key-region_dist_top_n [data-testid="stNumberInputStepDown"] { order: -1; }
  /* Streamlit pushes a number input's (?) to the far end of the field; keep it next to the label instead. */
  .st-key-region_dist_top_n [data-testid="stWidgetLabel"] > div { flex: none; margin-left: 0.5rem; }
</style>
"""

def _occurrence_columns(is_dat: bool) -> dict:
    """Columns of the Occurrences table, also its column order; "dataset" is appended when both corpora are shown.
    A reference word's table pairs it with the DIT and DAT word; a DAT word's table (DIAL-38) with the DIT word and
    the reference word."""
    if is_dat:
        words = {
            "dit_word": st.column_config.TextColumn("DIT", help=t("occurrences.col_dit_of_dat_help")),
            "ref_word": st.column_config.TextColumn(t("occurrences.col_reference"),
                                                    help=t("occurrences.col_reference_of_dat_help")),
            "dit_similarity": st.column_config.NumberColumn(t("occurrences.col_dit_sim"), format="%.2f",
                                                            help=t("occurrences.col_dit_sim_of_dat_help")),
            "ref_similarity": st.column_config.NumberColumn(t("occurrences.col_ref_sim"), format="%.2f",
                                                            help=t("occurrences.col_ref_sim_of_dat_help")),
        }
        position_help = t("occurrences.col_position_dat_help")
    else:
        words = {
            "dit_word": st.column_config.TextColumn("DIT", help=t("occurrences.col_dit_help")),
            "dat_word": st.column_config.TextColumn("DAT", help=t("occurrences.col_dat_help")),
            "dit_similarity": st.column_config.NumberColumn(t("occurrences.col_dit_sim"), format="%.2f",
                                                            help=t("occurrences.col_dit_sim_help")),
            "dat_similarity": st.column_config.NumberColumn(t("occurrences.col_dat_sim"), format="%.2f",
                                                            help=t("occurrences.col_dat_sim_help")),
        }
        position_help = t("occurrences.col_position_help")
    return {
        "dialect_region": st.column_config.TextColumn(t("occurrences.col_region")),
        **words,
        "reference": st.column_config.TextColumn(t("occurrences.col_reference_sentence"), width="large"),
        "dit_hypothesis": st.column_config.TextColumn(t("occurrences.col_dit_transcript"), width="large"),
        "dat_hypothesis": st.column_config.TextColumn(t("occurrences.col_dat_transcript"), width="large"),
        "position": st.column_config.NumberColumn(t("occurrences.col_position"), help=position_help),
        "dataset": st.column_config.TextColumn(t("occurrences.col_dataset")),
    }


@dataclass(frozen=True)
class WordContext:
    """Everything an analysis tab needs to render one searched word."""
    word: str
    # Alignments of the word itself: REF -> DIT and REF -> DAT for a reference word, REF -> DAT and DAT -> DIT
    # for a DAT word (see `_data.word_alignments`).
    word_rows: pd.DataFrame
    sentence_rows: pd.DataFrame  # every alignment of the sentences containing the word
    regions: list[str]
    include_preterite: bool
    dataset: str
    side: SearchSide = "reference"
    # Opens another word's analysis, called as open_word(word, side) from a table click; None disables the clicks.
    open_word: Callable[[object, SearchSide], None] | None = None

    @property
    def is_dat(self) -> bool:
        return self.side == "dat"

    def rows_of(self, model: str) -> pd.DataFrame:
        return self.word_rows[self.word_rows["model"] == model]

    @property
    def dit_rows(self) -> pd.DataFrame:
        """What DIT wrote for the searched word, with the DIT word in `hypothesis_word`: REF -> DIT for a reference
        word, DAT -> DIT for a DAT word. The Levenshtein and Regions tabs show these variants either way."""
        return self.rows_of("dat-dit" if self.is_dat else "dialect-ignorant")

    @property
    def tfidf_mode(self) -> CloudMode:
        """The word cloud pairs whose TF-IDF scores the DIT variants: (reference, DIT) or (DAT, DIT)."""
        return "dat_dit" if self.is_dat else "ref_dit"


def _hypothesis_column_config(model: str) -> dict:
    """The reference Overview's column config for the table of what `model` ("DIT" or "DAT") wrote, with a
    readable title for the word column instead of the internal name `hypothesis_word`."""
    return {**_hypothesis_table_columns(), "hypothesis_word": st.column_config.TextColumn(
        t("overview.col_word", model=model), help=t("overview.col_word_help", model=model),
    )}


def _clamp_region_variants() -> None:
    """Snap the Regions variant count into range, like the ring graph's controls."""
    st.session_state["region_dist_top_n"] = min(30, max(5, st.session_state["region_dist_top_n"]))


def _word_table(table: pd.DataFrame, word_column: str, ctx: WordContext, open_side: SearchSide | None, key: str,
                column_config: dict) -> None:
    """A word table of the Overview tab. Every word that can be opened carries an arrow ("abends →"); clicking it
    opens that word as a `open_side` word (DIAL-35, DIAL-38). With `open_side=None` the table has no arrows, e.g.
    for DIT words, which can't be searched.

    Row selection would show a checkbox, which reads as "select this row" rather than "go to this word", so the
    table selects single cells instead and only reacts to the word column.
    """
    # The words as shown: deletion/insertion labels in the current language; clicks still use `table`.
    labelled = table.assign(**{word_column: table[word_column].map(occurrences.word_label)})
    if ctx.open_word is None or open_side is None:
        st.dataframe(labelled, width="stretch", height=_VARIANT_TABLE_HEIGHT, hide_index=True,
                     column_config=column_config)
        return

    # Deletion/insertion rows have no word to open (NaN, or a label in brackets such as "(inserted)").
    openable = table[word_column].map(lambda word: isinstance(word, str) and not word.startswith("("))
    shown = labelled.assign(**{word_column: labelled[word_column].where(~openable, table[word_column] + _OPEN_ARROW)})
    # The word column's title says where the arrow leads, e.g. "Reference word · → opens reference view".
    word_config = dict(column_config.get(word_column) or {})
    title = word_config.get("label") or word_column
    word_config["label"] = f"{title} · → {t(f'overview.open_title_{open_side}')}"
    word_config["help"] = " ".join(filter(None, [word_config.get("help"), t(f"overview.open_help_{open_side}")]))
    # A new key after every click clears the selection, so the same word can be clicked again later.
    key = f"{key}_{st.session_state.get(_OPEN_CLICKS_KEY, 0)}"

    def open_clicked_word() -> None:
        cells = st.session_state[key].selection.cells
        if not cells or cells[0][1] != word_column:
            return
        row = cells[0][0]
        st.session_state[_OPEN_CLICKS_KEY] = st.session_state.get(_OPEN_CLICKS_KEY, 0) + 1
        if openable.iloc[row]:
            ctx.open_word(table.iloc[row][word_column], open_side)

    st.dataframe(shown, width="stretch", height=_VARIANT_TABLE_HEIGHT, hide_index=True,
                 column_config={**column_config, word_column: word_config},
                 on_select=open_clicked_word, selection_mode="single-cell", key=key)


def render_overview(ctx: WordContext) -> None:
    """General figures for the word and its most frequent variants, for a reference word or a DAT word."""
    if ctx.is_dat:
        _render_dat_overview(ctx)
        return

    dit_rows = ctx.rows_of("dialect-ignorant")
    dat_rows = ctx.rows_of("dialect-aware")

    def variant_count(rows: pd.DataFrame) -> int:
        hypotheses = rows["hypothesis_word"].dropna()
        return hypotheses[hypotheses != ctx.word].nunique()

    col_occurrences, col_sentences, col_dit, col_dat = st.columns(4)
    col_occurrences.metric(t("overview.occurrences"), number(len(dit_rows)),
                           help=t("overview.occurrences_help", n=len(ctx.regions)))
    col_sentences.metric(t("overview.sentences"), number(ctx.word_rows["path"].nunique()))
    col_dit.metric(t("overview.dit_variants"), number(variant_count(dit_rows)), help=t("overview.dit_variants_help"))
    col_dat.metric(t("overview.dat_variants"), number(variant_count(dat_rows)), help=t("overview.dat_variants_help"))

    col_dit_table, col_dat_table = st.columns(2)
    with col_dit_table:
        st.markdown(f"**{t('overview.dit_table')}**")
        # No arrows: DIT words can't be searched (DIAL-38).
        _word_table(
            _hypothesis_table(dit_rows, ctx, "ref_dit").sort_values("count", ascending=False).reset_index(drop=True),
            "hypothesis_word", ctx, None, f"overview_dit_table_{ctx.word}", _hypothesis_column_config("DIT"),
        )
    with col_dat_table:
        st.markdown(f"**{t('overview.dat_table')}**")
        _word_table(
            _hypothesis_table(dat_rows, ctx, None).reset_index(drop=True),
            "hypothesis_word", ctx, "dat", f"overview_dat_table_{ctx.word}", _hypothesis_column_config("DAT"),
        )
    chart_help(t("overview.shows"), t("overview.use"))


def _render_dat_overview(ctx: WordContext) -> None:
    """Overview of a searched DAT word (DIAL-38): which DIT words are aligned to it, like the DIT table of a
    reference word, and which reference words DAT wrote it for."""
    dit_rows = ctx.dit_rows
    ref_rows = ctx.rows_of("dialect-aware")

    def distinct_other(words: pd.Series) -> int:
        words = words.dropna()
        return words[words != ctx.word].nunique()

    col_occurrences, col_sentences, col_dit, col_ref = st.columns(4)
    col_occurrences.metric(t("overview.occurrences"), number(len(dit_rows)),
                           help=t("overview.dat_occurrences_help", n=len(ctx.regions)))
    col_sentences.metric(t("overview.sentences"), number(dit_rows["path"].nunique()))
    col_dit.metric(t("overview.dit_variants"), number(distinct_other(dit_rows["hypothesis_word"])),
                   help=t("overview.dat_dit_variants_help"))
    col_ref.metric(t("overview.reference_variants"), number(distinct_other(ref_rows["reference_word"])),
                   help=t("overview.reference_variants_help"))

    col_dit_table, col_ref_table = st.columns(2)
    with col_dit_table:
        st.markdown(f"**{t('overview.dit_table')}**")
        _word_table(
            _hypothesis_table(dit_rows, ctx, "dat_dit").sort_values("count", ascending=False).reset_index(drop=True),
            "hypothesis_word", ctx, None, f"overview_dit_table_dat_{ctx.word}", _dat_variant_table_columns(),
        )
    with col_ref_table:
        st.markdown(f"**{t('overview.ref_table')}**")
        _word_table(_reference_table(ref_rows), "reference_word", ctx, "reference",
                    f"overview_ref_table_dat_{ctx.word}", _dat_reference_table_columns())
    chart_help(t("overview.dat_shows"), t("overview.dat_use"))


def _reference_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Reference words behind a searched DAT word (REF -> DAT rows) with count and mean similarity, most frequent
    first. A DAT word where the reference has none is one row labelled `INSERTION_LABEL`."""
    out = (
        rows.groupby("reference_word", dropna=False)
        .agg(count=("path", "size"), mean_sim=("similarity", "mean"))
        .reset_index()
    )
    out["mean sim"] = out["mean_sim"].round(3)
    out["reference_word"] = out["reference_word"].fillna(INSERTION_LABEL)
    return out[["reference_word", "count", "mean sim"]].sort_values("count", ascending=False).reset_index(drop=True)


def render_levenshtein_graph(ctx: WordContext) -> None:
    """Render the top DIT variants of the searched reference or DAT word on rings by edit distance."""
    word = ctx.word
    dit_rows = ctx.dit_rows
    lookup = _pair_tfidf_lookup(ctx.regions, ctx.include_preterite, ctx.dataset, ctx.tfidf_mode)
    variant_column = "hypothesis_word"
    labels = {"center_label": "DAT" if ctx.is_dat else t("levenshtein.center_reference"),
              "variant_label": t("levenshtein.variants_reference")}
    tfidf = {hyp: lookup(word, hyp) for hyp in dit_rows[variant_column].dropna().unique()}
    what = t("levenshtein.what_dat") if ctx.is_dat else t("levenshtein.what_reference")

    # One graph per ranking, so the ranking can be switched in the graph's own controls without a rerun.
    graphs = {
        rank_by: build_levenshtein_ring_graph(dit_rows, word, top_n=_GRAPH_MAX_VARIANTS, rank_by=rank_by,
                                              tfidf_by_hypothesis=tfidf, variant_column=variant_column, **labels)
        for rank_by in _GRAPH_RANKINGS
    }
    rank_labels = {rank_by: t(f"levenshtein.rank_{rank_by}") for rank_by in _GRAPH_RANKINGS}
    _levenshtein_graph.render(graphs, rank_labels, dark=st.context.theme.type == "dark")
    chart_help(t("levenshtein.shows", what=what), t("levenshtein.use"))


def render_regional_distribution(ctx: WordContext) -> None:
    """Heatmap of where the searched word and its DIT variants occur across the dialect regions.
    The exact match (hypothesis == searched word) is the first row, so each variant can be compared
    against how often DIT simply wrote the searched word.

    For a DAT word the variants are what DIT wrote where DAT has the word (DAT -> DIT); the heatmap is the same."""
    word, selected_regions = ctx.word, ctx.regions
    dit_rows = ctx.dit_rows
    dit_rows = dit_rows[dit_rows["hypothesis_word"].notna()]
    variant_noun, axis_title = t("regions.noun_reference"), t("regions.axis_reference")
    if dit_rows.empty:
        st.caption(t("regions.empty"))
        return

    counts = (
        dit_rows.groupby(["hypothesis_word", "dialect_region"], observed=True)
        .size().reset_index(name="count")
    )
    # `dialect_region` is categorical; make it a plain string so the share division below works.
    counts["dialect_region"] = counts["dialect_region"].astype(str)

    with control_stack():
        normalize = st.radio(
            t("regions.values"),
            options=["count", "share"],
            format_func=lambda option: t(f"regions.values_{option}"),
            horizontal=True,
            key=localized("region_dist_values"),
            help=t("regions.values_help", variants=variant_noun),
        )
        st.html(_REGION_VARIANTS_CSS)
        # No min/max here: Streamlit would keep an out-of-range entry in the field and silently ignore it.
        top_n = st.number_input(t("regions.top_n"), value=12, step=1, key="region_dist_top_n",
                                on_change=_clamp_region_variants, help=t("regions.top_n_help", variants=variant_noun))

    # Exact match first, then the most frequent variants so the heatmap stays readable.
    variant_counts = counts[counts["hypothesis_word"] != word]
    top_variants = (
        variant_counts.groupby("hypothesis_word")["count"].sum()
        .sort_values(ascending=False).head(top_n).index.tolist()
    )
    rows = [word] + top_variants
    regions_present = [r for r in selected_regions if r in set(counts["dialect_region"])]

    # Complete the word x region grid so empty combinations show as 0 (lightest), not a dark gap.
    grid = pd.MultiIndex.from_product([rows, regions_present],
                                      names=["hypothesis_word", "dialect_region"])
    shown = (
        counts.set_index(["hypothesis_word", "dialect_region"])["count"]
        .reindex(grid, fill_value=0).reset_index()
    )
    exact_label = t("regions.exact_match", word=word)
    shown["row"] = shown["hypothesis_word"].where(shown["hypothesis_word"] != word, exact_label)
    row_order = [exact_label] + top_variants

    if normalize == "share":
        # Denominator = all DIT transcriptions of the word in the region, so columns are comparable.
        region_totals = counts.groupby("dialect_region")["count"].sum()
        shown["value"] = (shown["count"] / shown["dialect_region"].map(region_totals) * 100).round(1)
        value_title, value_format = t("regions.share_title"), ".1f"
    else:
        shown["value"] = shown["count"]
        value_title, value_format = t("regions.count_title"), "d"

    # The exact match usually dwarfs every variant; scale colours to the variants and clamp, so the
    # variant rows keep their contrast. The saturated exact-match row is labelled with its values.
    is_exact = shown["hypothesis_word"] == word
    color_max = shown.loc[~is_exact, "value"].max() if top_variants else shown["value"].max()
    color_scale = alt.Scale(scheme="blues", domain=[0, max(float(color_max), 1e-9)], clamp=True)

    base = alt.Chart(shown).encode(
        x=alt.X("dialect_region:N", sort=regions_present, title=None,
                axis=alt.Axis(labelAngle=0, labelOverlap=False)),
        y=alt.Y("row:N", sort=row_order, title=axis_title),
    )
    cells = base.mark_rect().encode(
        color=alt.Color("value:Q", scale=color_scale, legend=alt.Legend(title=value_title)),
        tooltip=[
            alt.Tooltip("row:N", title=t("regions.tooltip_reference")),
            alt.Tooltip("dialect_region:N", title=t("regions.tooltip_region")),
            alt.Tooltip("count:Q", title=t("regions.count_title")),
            alt.Tooltip("value:Q", title=value_title, format=value_format),
        ],
    )
    # Label every non-zero cell so it is easy to spot where a variant occurs. The cell colours come
    # from the same "blues" scale in light and dark mode, so the text colour only depends on the cell:
    # white on dark cells (upper half of the scale; clamped exact-match cells land there too), dark
    # otherwise.
    labels = base.transform_filter(alt.datum.count > 0).mark_text(fontSize=11).encode(
        text=alt.Text("value:Q", format=value_format),
        color=alt.condition(alt.datum.value >= float(color_max) / 2,
                            alt.value("white"), alt.value("#1f2937")),
    )

    st.altair_chart((cells + labels).properties(height=min(486, 26 * len(row_order) + 40)),
                    width="stretch")
    what = t("regions.what_dat") if ctx.is_dat else t("regions.what_reference")
    chart_help(t("regions.shows", what=what), t("regions.use"))


def render_occurrences(ctx: WordContext) -> None:
    """Occurrences tab: every occurrence of the word with what the other transcripts have there; selecting a
    row shows its audio and word alignment below the table."""
    controls = control_stack()
    table = build_occurrence_table(ctx.word_rows, ctx.word, anchor=ctx.side)
    # Per word and side, so filter values never refer to another word's transcriptions.
    key = f"occurrences_dat_{ctx.word}" if ctx.is_dat else f"occurrences_{ctx.word}"

    search = occurrences.search_input(
        controls, key,
        help=t("occurrences.search_help"),
    )
    show = occurrences.show_radio(controls, key, [SHOW_ALL, SHOW_DIT_DIFFERS, SHOW_MODELS_DIFFER],
                                  help=t("occurrences.show_help"))
    # Three short filters fit side by side in the half-width stack, which keeps the table higher up.
    col_dit, col_other, col_region = controls.columns(3)
    dit_words = col_dit.multiselect(t("occurrences.filter_dit"), words_by_frequency(table, "dit_word"),
                                    format_func=occurrences.word_label, key=localized(f"{key}_dit"),
                                    persist_state="session", placeholder=t("occurrences.all"),
                                    help=t("occurrences.frequent_first"))
    # The second filter is the transcript that isn't searched: DAT for a reference word, the reference for a DAT word.
    other_column, other_label = (("ref_word", t("occurrences.filter_reference")) if ctx.is_dat
                                 else ("dat_word", t("occurrences.filter_dat")))
    other_words = col_other.multiselect(other_label, words_by_frequency(table, other_column),
                                        format_func=occurrences.word_label,
                                        key=localized(f"{key}_{'ref' if ctx.is_dat else 'dat'}"),
                                        persist_state="session", placeholder=t("occurrences.all"),
                                        help=t("occurrences.frequent_first"))
    regions = occurrences.region_filter(col_region, key, table["dialect_region"])

    other_filter = {"ref_words": other_words} if ctx.is_dat else {"dat_words": other_words}
    filtered = filter_occurrences(table, search, dit_words=dit_words, regions=regions, show=show, **other_filter)

    index_column = "dat_index" if ctx.is_dat else "reference_index"
    row = occurrences.selectable_table(
        filtered.assign(position=filtered[index_column] + 1), len(table), key=key,
        column_config=_occurrence_columns(ctx.is_dat),
        filter_state=(search, show, tuple(dit_words), tuple(other_words), tuple(regions)),
        count_key="occurrences.count", show_dataset=table["dataset"].nunique() > 1,
    )
    what = (t("occurrences.what_dat", deleted=t("labels.deleted"), inserted=t("labels.inserted")) if ctx.is_dat
            else t("occurrences.what_reference"))
    chart_help(what, t("occurrences.use"))

    if row is None:
        return
    # Keyed, so the scroll below can find the heading.
    st.container(key="selected_occurrence").markdown(
        f"#### {t('occurrences.selected')} {occurrences.sentence_header(row)}")
    # The details open below the table, out of view; bring them up when a row is selected.
    _scroll_to_selected_occurrence(row["path"])
    render_audio_gate()
    sentence_rows = ctx.sentence_rows[ctx.sentence_rows["path"] == row["path"]]
    occurrences.render_sentence_details(row, sentence_rows, ctx.word, ctx.dataset, ctx.side)


def _scroll_to_selected_occurrence(path: str) -> None:
    """Scroll the page to the selected-occurrence heading.

    Streamlit has no scroll command, so an invisible frame does it; it shares the app's origin and can reach
    the page. Streamlit only reloads the frame when its content changes, and the content holds the path, so
    the page scrolls once per newly selected row and not on every rerun (e.g. loading the audio).
    """
    st.iframe(f"""<!-- {html.escape(path)} -->
<script>
const heading = parent.document.querySelector(".st-key-selected_occurrence");
if (heading) {{
  // Stay clear of the analysis tabs pinned to the top of the page.
  heading.style.scrollMarginTop = "80px";
  heading.scrollIntoView({{behavior: "smooth", block: "start"}});
}}
</script>""", height=1)


def _pair_tfidf_lookup(selected_regions: list[str], include_preterite: bool, dataset: str,
                       mode: CloudMode = "ref_dit") -> Callable[[object, object], float]:
    """Return (source, DIT word) -> highest TF-IDF of that pair across the selected regions, where the source is
    the reference word (mode="ref_dit") or the DAT word (mode="dat_dit"); 0 for an identical pair, a missing word
    or a pair the matrix doesn't have."""
    matrix, _vocab, word_to_idx, region_order = tfidf_matrix_pairs(include_preterite, mode, dataset)
    selected_idx = [i for i, r in enumerate(region_order) if r in selected_regions]

    def lookup(source, hyp):
        if pd.isna(source) or pd.isna(hyp) or source == hyp or not selected_idx:
            return 0.0
        col = word_to_idx.get(f"{source}+{hyp}")
        return float(matrix[selected_idx, col].max()) if col is not None else 0.0

    return lookup


def _hypothesis_table(slice_df: pd.DataFrame, ctx: WordContext, tfidf_mode: CloudMode | None) -> pd.DataFrame:
    """Hypothesis variants of the searched word with count and per-variant mean similarity. With `tfidf_mode`
    (DIT variants only) also the TF-IDF of the (searched word, variant) pair, sorted by it; else by count."""
    out = (
        slice_df.groupby("hypothesis_word", dropna=False)
        .agg(count=("path", "size"), mean_sim=("similarity", "mean"))
        .reset_index()
    )
    out["mean sim"] = out["mean_sim"].round(3)

    if tfidf_mode is None:
        return (
            out[["hypothesis_word", "count", "mean sim"]]
            .sort_values("count", ascending=False)
        )

    lookup = _pair_tfidf_lookup(ctx.regions, ctx.include_preterite, ctx.dataset, tfidf_mode)
    out["TF-IDF"] = out["hypothesis_word"].apply(lambda hyp: lookup(ctx.word, hyp)).round(5)
    return (
        out[["hypothesis_word", "count", "mean sim", "TF-IDF"]]
        .sort_values("TF-IDF", ascending=False)
    )
