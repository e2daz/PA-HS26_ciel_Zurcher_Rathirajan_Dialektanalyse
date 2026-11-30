"""Export the dialect region map for the About page (DIAL-37).

The same map as regions.ipynb, drawn in the app's region colours (`REGION_COLORS`) so a region looks the same on the
map as in the charts, and saved as a PNG under visualization/assets. The app only shows that image: the canton
borders (swissBOUNDARIES3D, ~70 MB) are too large to load at run time.

Run from the repository root: python experiments/regions/export_region_map.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "visualization"))
from _data import REGION_COLORS, REGIONS  # noqa: E402

GPKG = Path(__file__).resolve().parent / "swissBOUNDARIES3D_1_5_LV95_LN02.gpkg"
OUTPUT = ROOT / "visualization" / "assets" / "dialect_regions.png"
MIXED = "Multiple subregions"

REGION_OF_CANTON = {
    "Basel-Stadt": "Basel", "Basel-Landschaft": "Basel",
    "Bern": "Bern", "Fribourg": "Bern", "Solothurn": "Bern",
    "Luzern": "Innerschweiz", "Schwyz": "Innerschweiz", "Obwalden": "Innerschweiz",
    "Nidwalden": "Innerschweiz", "Uri": "Innerschweiz", "Glarus": "Innerschweiz", "Zug": "Innerschweiz",
    "St. Gallen": "Ostschweiz", "Thurgau": "Ostschweiz", "Schaffhausen": "Ostschweiz",
    "Appenzell Innerrhoden": "Ostschweiz", "Appenzell Ausserrhoden": "Ostschweiz",
    "Graubünden": "Graubünden",
    "Valais": "Wallis",
    "Zürich": "Zürich",
    "Aargau": MIXED,
    # French- and Italian-speaking cantons: not in the corpora.
    "Genève": None, "Vaud": None, "Neuchâtel": None, "Jura": None, "Ticino": None,
}
OTHER_COLOR = "#cfcfcf"
MIXED_COLOR = "#e8e8e8"


def main() -> None:
    cantons = gpd.read_file(GPKG, layer="tlm_kantonsgebiet")
    unmapped = sorted(set(cantons["name"]) - set(REGION_OF_CANTON))
    if unmapped:
        raise SystemExit(f"Cantons without a region: {unmapped}")
    cantons["region"] = cantons["name"].map(REGION_OF_CANTON)

    fig, ax = plt.subplots(figsize=(10, 6))
    cantons[cantons["region"].isna()].plot(ax=ax, color=OTHER_COLOR, edgecolor="none")
    for region in REGIONS:
        cantons[cantons["region"] == region].dissolve().plot(ax=ax, color=REGION_COLORS[region], edgecolor="none")
    # Aargau is hatched so it reads as "split between regions" rather than as one more grey.
    cantons[cantons["region"] == MIXED].dissolve().plot(ax=ax, facecolor=MIXED_COLOR, edgecolor="black",
                                                        linewidth=0.3, hatch="///")
    cantons.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=0.3)
    for region in [*REGIONS, MIXED]:
        cantons[cantons["region"] == region].dissolve().plot(ax=ax, facecolor="none", edgecolor="black",
                                                             linewidth=1.0)

    handles = [mpatches.Patch(facecolor=REGION_COLORS[r], edgecolor="black", label=r) for r in REGIONS]
    handles.append(mpatches.Patch(facecolor=MIXED_COLOR, edgecolor="black", hatch="///", label="Aargau (split)"))
    handles.append(mpatches.Patch(facecolor=OTHER_COLOR, edgecolor="black", label="Not in the corpora"))
    # Beside the map, so it covers no canton.
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10, title="Dialect region",
              title_fontsize=11, frameon=False)
    ax.set_axis_off()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", dpi=150, facecolor="white")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
