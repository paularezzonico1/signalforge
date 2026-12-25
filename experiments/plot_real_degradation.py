"""Render the headline figure: stale prices manufacture a reversal signal.

Reads the cached real panel (data/real_panel.parquet, produced by
real_signal_degradation.py), recomputes the clean reversal IC with its bootstrap
confidence band and the measured IC at rising stale fractions, and writes a
self-contained SVG to reports/assets/. No plotting dependency: the SVG is emitted
directly, so it regenerates anywhere the project installs.

Run (after real_signal_degradation.py has cached the panel):
    python experiments/plot_real_degradation.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from signalforge.corruption import StalePriceInjector
from signalforge.features import add_features
from signalforge.research import block_bootstrap_ci, information_coefficient

PANEL = Path(__file__).resolve().parent.parent / "data" / "real_panel.parquet"
OUT = Path(__file__).resolve().parent.parent / "reports" / "assets" / "real_stale_degradation.svg"
FRACS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
INJECT_SEED = 7

# Canvas and plot geometry.
W, H = 760, 430
L, R, T, B = 74, 170, 60, 66
PX0, PX1 = L, W - R
PY0, PY1 = T, H - B
XMAX = 0.40
YMIN, YMAX = -0.012, 0.072

# Palette (dataviz skill, light surface).
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, BASE, SERIES, BAND = "#e7e7e7", "#c2c2c2", "#257de0", "#eef1f4"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _ic(frame: pl.DataFrame) -> object:
    return information_coefficient(add_features(frame), "rev_1")


def _px(f: float) -> float:
    return PX0 + (f / XMAX) * (PX1 - PX0)


def _py(v: float) -> float:
    return PY0 + (YMAX - v) / (YMAX - YMIN) * (PY1 - PY0)


def compute() -> dict:
    panel = pl.read_parquet(PANEL)
    clean = _ic(panel)
    lo, hi = block_bootstrap_ci(clean.daily_ic, np.random.default_rng(0))
    curve = []
    for f in FRACS:
        if f == 0.0:
            val = clean.mean_ic
        else:
            corr = StalePriceInjector(f).inject(panel, np.random.default_rng(INJECT_SEED)).corrupted
            val = _ic(corr).mean_ic
        curve.append((f, val))
    return {"clean": clean.mean_ic, "lo": lo, "hi": hi, "curve": curve}


def render(data: dict) -> str:
    s: list[str] = []
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'font-family=\'{FONT}\' width="{W}" height="{H}">')
    s.append(f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>')

    # Title and subtitle.
    s.append(f'<text x="{L}" y="28" font-size="19" font-weight="700" fill="{INK}">'
             "Stale prices don&#8217;t weaken the signal &#8212; they invent one</text>")
    s.append(f'<text x="{L}" y="47" font-size="12.5" fill="{INK2}">'
             "Daily reversal skill (rank IC) vs. share of stale prices "
             "&#183; 30 US large caps, 2016&#8211;2024</text>")

    # Clean confidence band (the "no real edge" zone).
    yb_hi, yb_lo = _py(data["hi"]), _py(data["lo"])
    s.append(f'<rect x="{PX0}" y="{yb_hi:.1f}" width="{PX1 - PX0}" height="{yb_lo - yb_hi:.1f}" '
             f'fill="{BAND}"/>')
    s.append(f'<text x="{PX0 + 8}" y="{(yb_hi + yb_lo) / 2 + 4:.1f}" font-size="11.5" '
             f'fill="{INK2}">Clean signal: no edge you can trust (95% CI straddles 0)</text>')

    # Horizontal gridlines + y ticks.
    for v in (0.00, 0.02, 0.04, 0.06):
        y = _py(v)
        stroke = BASE if v == 0.0 else GRID
        s.append(f'<line x1="{PX0}" y1="{y:.1f}" x2="{PX1}" y2="{y:.1f}" stroke="{stroke}"/>')
        s.append(f'<text x="{PX0 - 10}" y="{y + 4:.1f}" font-size="11" fill="{INK2}" '
                 f'text-anchor="end" font-variant-numeric="tabular-nums">{v:+.2f}</text>')

    # X ticks.
    for f in (0.0, 0.10, 0.20, 0.30, 0.40):
        x = _px(f)
        s.append(f'<line x1="{x:.1f}" y1="{PY1}" x2="{x:.1f}" y2="{PY1 + 5}" stroke="{BASE}"/>')
        s.append(f'<text x="{x:.1f}" y="{PY1 + 20}" font-size="11" fill="{INK2}" '
                 f'text-anchor="middle" font-variant-numeric="tabular-nums">{f:.0%}</text>')

    # Axis titles.
    s.append(f'<text x="{(PX0 + PX1) / 2:.1f}" y="{H - 16}" font-size="12" fill="{INK2}" '
             'text-anchor="middle">Share of prices made stale</text>')
    s.append(f'<text transform="translate(20,{(PY0 + PY1) / 2:.1f}) rotate(-90)" font-size="12" '
             f'fill="{INK2}" text-anchor="middle">Reversal skill (rank IC)</text>')

    # The series line + markers.
    pts = [(_px(f), _py(v)) for f, v in data["curve"]]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    s.append(f'<path d="{path}" fill="none" stroke="{SERIES}" stroke-width="2.5" '
             'stroke-linejoin="round" stroke-linecap="round"/>')
    for x, y in pts:
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{SURFACE}" '
                 f'stroke="{SERIES}" stroke-width="2"/>')

    # End annotation (identity carried by the blue line; text stays in ink).
    ex, ey = pts[-1]
    mult = data["curve"][-1][1] / data["clean"] if data["clean"] else float("nan")
    s.append(f'<text x="{ex + 10:.1f}" y="{ey - 4:.1f}" font-size="12.5" font-weight="600" '
             f'fill="{INK}">Measured skill</text>')
    s.append(f'<text x="{ex + 10:.1f}" y="{ey + 12:.1f}" font-size="11.5" fill="{INK2}">'
             f'&#8776;{mult:.0f}&#215; the clean value</text>')

    s.append("</svg>")
    return "\n".join(s)


def main() -> None:
    if not PANEL.exists():
        raise SystemExit("Run experiments/real_signal_degradation.py first to cache the panel.")
    data = compute()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(data))
    print(f"wrote {OUT} (clean IC {data['clean']:+.4f}, "
          f"95% CI [{data['lo']:+.4f}, {data['hi']:+.4f}])")


if __name__ == "__main__":
    main()
