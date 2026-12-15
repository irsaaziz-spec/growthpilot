"""Static charts for the README and reports, rendered as light and dark PNG pairs.

The rules here are shared with the dashboard:

* the chart form is chosen before the colours;
* categorical hues come in a fixed order and follow the entity (the men's e-mail is
  always slot 1 and the women's e-mail slot 2, in every chart);
* marks are thin: 2px lines, bars at most 24px thick with 4px rounded data ends that
  are square at the baseline, confidence bands as 10% washes;
* gridlines and axes are solid hairlines; reference lines are dashed and named;
* one y-axis per chart; a legend for two or more series, plus a few direct labels;
* text uses the ink colours, never a series colour;
* the dark theme has its own colour steps instead of an automatic inversion.

Figures are laid out in logical pixels and written at 2x for sharp README images.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

DPI = 100  # logical pixels per inch
SCALE = 2  # PNGs are written at 2x
PT = 72 / DPI  # points per logical pixel

LINE = 2 * PT
HAIRLINE = 1 * PT
REFERENCE = 1.5 * PT
BAR_MAX = 24
RADIUS = 4
MARGIN = 32

ARM_SLOT = {"mens_email": 0, "womens_email": 1}
ARM_NAME = {"mens_email": "Men's e-mail", "womens_email": "Women's e-mail"}
PROFILE_NAME = {
    "mens_only": "Bought men's only",
    "womens_only": "Bought women's only",
    "both": "Bought both lines",
}


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink_secondary: str
    grid: str
    axis: str
    series: tuple[str, ...]
    wash: float


LIGHT = Theme(
    name="light",
    surface="#ffffff",
    ink="#191919",
    ink_secondary="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    series=("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"),
    wash=0.10,
)
DARK = Theme(
    name="dark",
    surface="#191919",
    ink="#efefef",
    ink_secondary="#9c9c9c",
    grid="#303030",
    axis="#474747",
    series=("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"),
    wash=0.16,
)
THEMES = (LIGHT, DARK)

#: Inter ships with the package (SIL OFL 1.1, see fonts/OFL.txt), so charts render
#: byte-identically on every machine. Unchanged results then produce unchanged PNGs, and
#: the weekly autopilot commits images only when the numbers move.
FONT_DIR = Path(__file__).with_name("fonts")


_BUNDLED_FONTS = (("Inter-Regular.otf", 400), ("Inter-SemiBold.otf", 600))


@cache
def _font_stack() -> list[str]:
    manager = font_manager.fontManager
    for filename, weight in _BUNDLED_FONTS:
        # Registered explicitly as family "Inter" with its true weight (the SemiBold file's
        # legacy name table says "Inter SemiBold", weight 400). findfont keeps the first of
        # equally good matches, so the bundled copies go ahead of any system-installed Inter.
        entry = font_manager.FontEntry(
            fname=str(FONT_DIR / filename),
            name="Inter",
            style="normal",
            variant="normal",
            weight=weight,
            stretch="normal",
            size="scalable",
        )
        manager.ttflist.insert(0, entry)
    clear = getattr(getattr(manager, "_findfont_cached", None), "cache_clear", None)
    if clear is not None:
        clear()
    return ["Inter", "DejaVu Sans"]


def _rc() -> Any:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": _font_stack(),
        "font.size": 12 * PT,
        "axes.unicode_minus": True,
        "savefig.pad_inches": 0,
    }


# --------------------------------------------------------------------------------------
# Number formatting
# --------------------------------------------------------------------------------------


def _num(x: float, nd: int = 1, *, sign: bool = False) -> str:
    text = f"{abs(x):,.{nd}f}"
    if x < 0 and float(text.replace(",", "")) != 0:
        return "−" + text
    return ("+" if sign else "") + text


def _pp(x: float, nd: int = 1) -> str:
    return f"{_num(x * 100, nd, sign=True)} pp"


def _usd(x: float, nd: int = 2) -> str:
    text = f"${abs(x):,.{nd}f}"
    return ("−" if x < 0 else "+") + text


def _p_value(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# --------------------------------------------------------------------------------------
# Canvas: a figure laid out in logical pixels (origin at the top left)
# --------------------------------------------------------------------------------------


class Canvas:
    def __init__(self, theme: Theme, width: int, height: int) -> None:
        self.theme, self.width, self.height = theme, width, height
        self.fig = Figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=theme.surface)

    def axes(self, *, left: float, top: float, right: float, bottom: float) -> Axes:
        """Add axes whose plot area sits at the given pixel margins from each edge."""
        w, h = self.width - left - right, self.height - top - bottom
        ax = self.fig.add_axes(
            (left / self.width, bottom / self.height, w / self.width, h / self.height)
        )
        ax.set_facecolor(self.theme.surface)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(
            colors=self.theme.ink_secondary,
            labelcolor=self.theme.ink_secondary,
            labelsize=12 * PT,
            length=0,
            pad=6,
        )
        ax.set_axisbelow(True)
        return ax

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float = 12,
        color: str | None = None,
        weight: str = "normal",
        ha: str = "left",
        va: str = "top",
    ) -> None:
        self.fig.text(
            x / self.width,
            1 - y / self.height,
            s,
            fontsize=size * PT,
            color=color or self.theme.ink,
            fontweight=weight,
            ha=ha,
            va=va,
        )

    def header(self, title: str, subtitle: str, *, wrap: int = 118) -> float:
        """Title and subtitle at the top left; returns the y just below them."""
        self.text(MARGIN, 24, title, size=19, weight="semibold")
        y = 56.0
        for line in textwrap.wrap(subtitle, wrap):
            self.text(MARGIN, y, line, size=13, color=self.theme.ink_secondary)
            y += 19
        return y + 6

    def footer(self, note: str, *, wrap: int = 165) -> None:
        lines = textwrap.wrap(note, wrap)
        for i, line in enumerate(reversed(lines)):
            self.text(
                MARGIN,
                self.height - 14 - 16 * i,
                line,
                size=11,
                color=self.theme.ink_secondary,
                va="bottom",
            )

    def legend(self, y: float, items: Sequence[tuple[Artist, str]], *, x: float = MARGIN) -> None:
        handles, labels = zip(*items, strict=True)
        self.fig.legend(
            list(handles),
            list(labels),
            loc="upper left",
            bbox_to_anchor=(x / self.width, 1 - y / self.height),
            bbox_transform=self.fig.transFigure,
            ncol=len(items),
            frameon=False,
            fontsize=12 * PT,
            labelcolor=self.theme.ink,
            handlelength=1.6,
            handleheight=0.8,
            handletextpad=0.5,
            columnspacing=1.8,
            borderpad=0,
            borderaxespad=0,
        )

    def y_px(self, ax: Axes, y: float) -> float:
        """Pixel distance from the top of the figure for data value ``y`` on ``ax``."""
        _, disp = ax.transData.transform((ax.get_xlim()[0], y))
        return float(self.height - disp)

    def px(self, ax: Axes) -> tuple[float, float]:
        """Data units per logical pixel along x and y (call after setting limits)."""
        pos = ax.get_position()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        return abs(x1 - x0) / (pos.width * self.width), abs(y1 - y0) / (pos.height * self.height)


# --------------------------------------------------------------------------------------
# Marks
# --------------------------------------------------------------------------------------


def _line_key(color: str) -> Line2D:
    return Line2D([0], [0], color=color, lw=LINE, solid_capstyle="round")


def _swatch(color: str, alpha: float = 1.0) -> Patch:
    return Patch(facecolor=color, alpha=alpha, linewidth=0)


def _dashed_key(theme: Theme) -> Line2D:
    return Line2D([0], [0], color=theme.ink_secondary, lw=REFERENCE, dashes=(4, 2.7))


def _hbar(
    canvas: Canvas,
    ax: Axes,
    *,
    y: float,
    end: float,
    thickness: float,
    color: str,
    start: float = 0.0,
) -> None:
    """Horizontal bar, square at the baseline and with 4px rounded data-end corners."""
    dx, dy = canvas.px(ax)
    h = thickness * dy
    left, width = min(start, end), abs(end - start)
    bottom = y - h / 2
    rx, ry = RADIUS * dx, RADIUS * dy
    style: dict[str, Any] = {"facecolor": color, "linewidth": 0, "zorder": 2}
    if width <= 2 * rx:
        ax.add_patch(Rectangle((left, bottom), width, h, **style))
        return
    ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            h,
            boxstyle=f"round,pad=0,rounding_size={rx}",
            mutation_aspect=ry / rx,
            **style,
        )
    )
    square_left = start if end >= start else end + rx
    ax.add_patch(Rectangle((square_left, bottom), width - rx, h, **style))


def _whisker(canvas: Canvas, ax: Axes, *, y: float, low: float, high: float) -> None:
    """95% CI whisker drawn over a bar, in the primary ink."""
    _, dy = canvas.px(ax)
    color = canvas.theme.ink
    kw: dict[str, Any] = {
        "color": color,
        "lw": REFERENCE,
        "alpha": 0.8,
        "zorder": 4,
        "solid_capstyle": "butt",
    }
    ax.plot([low, high], [y, y], **kw)
    for x in (low, high):
        ax.plot([x, x], [y - 4 * dy, y + 4 * dy], **kw)


def _bar_label(canvas: Canvas, ax: Axes, *, y: float, tip: float, text: str) -> None:
    dx, _ = canvas.px(ax)
    right = tip >= 0
    ax.text(
        tip + (8 if right else -8) * dx,
        y,
        text,
        ha="left" if right else "right",
        va="center",
        fontsize=12 * PT,
        color=canvas.theme.ink,
        zorder=5,
    )


def _dot(ax: Axes, theme: Theme, x: float, y: float, color: str) -> None:
    ax.plot(
        [x],
        [y],
        marker="o",
        markersize=8 * PT * 1.25,
        color=color,
        markeredgecolor=theme.surface,
        markeredgewidth=2 * PT,
        zorder=6,
        clip_on=False,
    )


def _vertical_grid(ax: Axes, theme: Theme) -> None:
    ax.grid(axis="x", color=theme.grid, linewidth=HAIRLINE, linestyle="-")
    ax.axvline(0, color=theme.axis, linewidth=HAIRLINE, zorder=1)
    ax.set_yticks([])


def _source(results: dict[str, Any]) -> str:
    # No run id or timestamp here: unchanged results must render byte-identical PNGs, so
    # the weekly autopilot only commits images when the numbers actually move.
    return (
        f"Data: Hillstrom e-mail experiment ({results['meta']['dataset']['customers']:,} "
        f"customers) · GrowthPilot {results['meta']['version']}"
    )


# --------------------------------------------------------------------------------------
# 1. Budget curve: incremental visits by contact budget
# --------------------------------------------------------------------------------------

STRATEGIES = (
    ("segments", "GrowthPilot segments"),
    ("cate", "Per-customer uplift ranking"),
    ("response", "Response model"),
    ("random", "Random targeting"),
)


def _curve_point(curve: dict[str, Any], budget: float) -> dict[str, Any]:
    point: dict[str, Any] = next(p for p in curve["points"] if abs(p["budget"] - budget) < 1e-9)
    return point


def _comparison(policy: dict[str, Any], other: str, budget: float | None) -> dict[str, Any] | None:
    for comp in policy["comparisons"]:
        if comp["b"] == other and comp["budget"] == budget and comp["outcome"] == "visit":
            found: dict[str, Any] = comp
            return found
    return None


def budget_curve(results: dict[str, Any], theme: Theme) -> Figure:
    policy = results["policy"]
    curves = {c["key"]: c for c in policy["curves"]}
    budget = policy["budgets"][0]
    seg = _curve_point(curves["segments"], budget)["visit"]
    rnd = _curve_point(curves["random"], budget)["visit"]
    comp = _comparison(policy, "random", budget)
    ratio = seg["value"] / rnd["value"] if rnd["value"] > 0 else float("nan")
    if comp is not None and comp["significant"] and ratio >= 1.2:
        title = (
            f"At a {budget:.0%} send, causal segments earn {ratio:.1f}× "
            "the visits of random targeting"
        )
    else:
        title = "Incremental visits by contact budget"

    c = Canvas(theme, 960, 580)
    y = c.header(
        title,
        "Extra site visits per 1,000 customers compared with e-mailing nobody, by the share of "
        f"customers e-mailed · {results['meta']['dataset']['test']:,} held-out customers, "
        "doubly-robust estimates",
    )
    items: list[tuple[Artist, str]] = [
        (_line_key(theme.series[i]), label) for i, (_, label) in enumerate(STRATEGIES)
    ]
    items.append((_swatch(theme.series[0], theme.wash * 2), "95% CI (GrowthPilot)"))
    c.legend(y + 4, items)
    c.text(MARGIN, y + 36, "Incremental visits per 1,000 customers", color=theme.ink_secondary)
    ax = c.axes(left=76, top=y + 60, right=48, bottom=92)

    lows: list[float] = []
    highs: list[float] = []
    for slot, (key, _) in enumerate(STRATEGIES):
        pts = curves[key]["points"]
        xs = np.array([p["budget"] for p in pts]) * 100
        ys = np.array([p["visit"]["value"] for p in pts]) * 1000
        color = theme.series[slot]
        if key == "segments":
            lo = np.array([p["visit"]["ci_low"] for p in pts]) * 1000
            hi = np.array([p["visit"]["ci_high"] for p in pts]) * 1000
            ax.fill_between(xs, lo, hi, color=color, alpha=theme.wash, linewidth=0, zorder=1)
            lows.extend(lo)
            highs.extend(hi)
        ax.plot(
            xs,
            ys,
            color=color,
            lw=LINE,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=5 if key == "segments" else 3,
            clip_on=False,
        )
        lows.extend(ys)
        highs.extend(ys)

    ax.set_xlim(0, 100)
    ax.set_ylim(min(0.0, min(lows)) * 1.05, max(highs) * 1.06)
    ax.grid(axis="y", color=theme.grid, linewidth=HAIRLINE, linestyle="-")
    ax.axhline(0, color=theme.axis, linewidth=HAIRLINE, zorder=1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xticks([0, 10, 25, 50, 75, 100])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v, 0)))

    dx, dy = c.px(ax)
    xb = budget * 100
    for value, color, offset in (
        (seg["value"] * 1000, theme.series[0], 14),
        (rnd["value"] * 1000, theme.series[3], -14),
    ):
        _dot(ax, theme, xb, value, color)
        ax.text(
            xb - 10 * dx,
            value + offset * dy,
            _num(value, 1),
            ha="right",
            va="center",
            fontsize=12 * PT,
            color=theme.ink,
            fontweight="semibold",
            zorder=7,
        )
    c.text(
        c.width / 2,
        c.height - 58,
        "Share of customers e-mailed (contact budget)",
        color=theme.ink_secondary,
        ha="center",
    )
    c.footer(_source(results))
    return c.fig


# --------------------------------------------------------------------------------------
# 2. Experiment readout: did each campaign work? (small multiples, one per outcome)
# --------------------------------------------------------------------------------------


def experiment_readout(results: dict[str, Any], theme: Theme) -> Figure:
    rows = {(r["outcome"], r["arm"]): r for r in results["readout"]}
    panels: tuple[tuple[str, str, Callable[[float], str]], ...] = (
        ("visit", "Site visits", _pp),
        ("conversion", "Purchases", lambda v: _pp(v, 2)),
        ("spend", "Spend per customer", _usd),
    )
    arms = ("mens_email", "womens_email")
    significant = sum(r["p_value_holm"] < 0.05 for r in results["readout"])
    all_up = significant == len(results["readout"]) and all(
        r["effect"]["value"] > 0 for r in results["readout"]
    )
    mens_ahead = all(
        rows[(o, "mens_email")]["effect"]["value"] > rows[(o, "womens_email")]["effect"]["value"]
        for o, _, _ in panels
    )
    if all_up and mens_ahead:
        title = "Both campaigns lift every outcome; the men's e-mail lifts each one more"
    elif all_up:
        title = "Both campaigns lift every outcome"
    else:
        title = "Campaign lift by outcome"

    c = Canvas(theme, 960, 370)
    y = c.header(
        title,
        "Two-week lift compared with the no-e-mail control group · all "
        f"{results['meta']['dataset']['customers']:,} customers · whiskers show 95% CIs",
    )
    label_w, gap = 150, 28
    panel_w = (c.width - MARGIN - label_w - 2 * gap - 40) / 3
    top = y + 48
    for i, (outcome, name, fmt) in enumerate(panels):
        left = MARGIN + label_w + i * (panel_w + gap)
        ax = c.axes(left=left, top=top, right=c.width - left - panel_w, bottom=80)
        control = rows[(outcome, "mens_email")]["control_mean"]
        base = {"visit": f"{control:.1%}", "conversion": f"{control:.2%}"}.get(
            outcome, f"${control:.2f}"
        )
        c.text(left, top - 34, name, weight="semibold")
        c.text(left, top - 16, f"No e-mail: {base}", size=11, color=theme.ink_secondary)
        effects = [rows[(outcome, a)]["effect"] for a in arms]
        lo = min(0.0, *(e["ci_low"] for e in effects))
        hi = max(e["ci_high"] for e in effects)
        ax.set_xlim(lo - 0.02 * (hi - lo), hi * 1.55)
        ax.set_ylim(1.6, -0.6)
        _vertical_grid(ax, theme)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        if outcome == "spend":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.2f}"))
        else:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g} pp"))
        for row, arm in enumerate(arms):
            est = rows[(outcome, arm)]["effect"]
            _hbar(c, ax, y=row, end=est["value"], thickness=22, color=theme.series[ARM_SLOT[arm]])
            _whisker(c, ax, y=row, low=est["ci_low"], high=est["ci_high"])
            _bar_label(c, ax, y=row, tip=est["ci_high"], text=fmt(est["value"]))
            if i == 0:
                c.text(MARGIN, c.y_px(ax, row), ARM_NAME[arm], va="center")
    c.footer(
        f"{significant} of {len(results['readout'])} lifts are significant after Holm correction "
        "(α = 0.05) · " + _source(results)
    )
    return c.fig


# --------------------------------------------------------------------------------------
# 3. Heterogeneity: who does each campaign move? (model-free, from the RCT)
# --------------------------------------------------------------------------------------


def heterogeneity(results: dict[str, Any], theme: Theme) -> Figure:
    dim = next(d for d in results["heterogeneity"] if d["dimension"] == "purchase_profile")
    by_seg = {s["segment"]: s for s in dim["segments"]}
    order = [k for k in ("mens_only", "womens_only", "both") if k in by_seg]
    arms = ("mens_email", "womens_email")
    q = dim["q_test_p"]

    c = Canvas(theme, 960, 400)
    y = c.header(
        "Who each campaign moves, by what customers bought last year",
        "Visit lift compared with no e-mail, straight from the randomised experiment · whiskers "
        "show 95% CIs · the effect differs by profile for the women's e-mail "
        f"({_p_value(q['womens_email'])}) and the men's e-mail ({_p_value(q['mens_email'])}, "
        "Cochran's Q)",
    )
    c.legend(y + 4, [(_swatch(theme.series[ARM_SLOT[a]]), ARM_NAME[a]) for a in arms])
    ax = c.axes(left=MARGIN + 190, top=y + 44, right=90, bottom=74)
    hi = max(by_seg[s][a]["ci_high"] for s in order for a in arms)
    lo = min(0.0, *(by_seg[s][a]["ci_low"] for s in order for a in arms))
    ax.set_xlim(lo - 0.02 * (hi - lo), hi * 1.12)
    ax.set_ylim(len(order) - 0.45, -0.55)
    _vertical_grid(ax, theme)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g} pp"))
    _, dy = c.px(ax)
    thick = 20
    offset = (thick / 2 + 1) * dy  # 2px surface gap between the paired bars
    for g, seg in enumerate(order):
        for k, arm in enumerate(arms):
            est = by_seg[seg][arm]
            yy = g + (-offset if k == 0 else offset)
            _hbar(c, ax, y=yy, end=est["value"], thickness=thick, color=theme.series[ARM_SLOT[arm]])
            _whisker(c, ax, y=yy, low=est["ci_low"], high=est["ci_high"])
            _bar_label(c, ax, y=yy, tip=max(est["ci_high"], est["value"]), text=_pp(est["value"]))
        ypx = c.y_px(ax, g)
        c.text(MARGIN, ypx - 9, PROFILE_NAME.get(seg, seg), va="center")
        c.text(
            MARGIN,
            ypx + 9,
            f"{by_seg[seg]['size']:,} customers",
            size=11,
            color=theme.ink_secondary,
            va="center",
        )
    c.footer(_source(results))
    return c.fig


# --------------------------------------------------------------------------------------
# 4. Segment playbook: the policy tree's leaves and the break-even line
# --------------------------------------------------------------------------------------


def segment_playbook(results: dict[str, Any], theme: Theme) -> Figure:
    segments = results["segments"]
    econ = results["policy"]["economics"]
    break_even = econ["break_even_uplift"]
    row_h = 66
    height = 236 + row_h * len(segments)

    c = Canvas(theme, 960, height)
    y = c.header(
        f"The targeting rulebook: {len(segments)} segments, each with its best campaign",
        "Visit lift of each segment's recommended campaign, estimated honestly from "
        "cross-fitted doubly-robust scores · whiskers show 95% CIs · segments past the dashed "
        "line cover the cost of the e-mail",
    )
    arms_used = [
        a
        for a in ("mens_email", "womens_email")
        if any(s["recommended_arm"] == a for s in segments)
    ]
    c.legend(
        y + 4,
        [(_swatch(theme.series[ARM_SLOT[a]]), f"Send the {ARM_NAME[a].lower()}") for a in arms_used]
        + [(_dashed_key(theme), "Break-even lift")],
    )
    ax = c.axes(left=MARGIN + 350, top=y + 44, right=90, bottom=84)
    values = [s["uplift"][s["recommended_arm"]] for s in segments]
    hi = max(max(v["ci_high"] for v in values), break_even)
    lo = min(0.0, *(v["ci_low"] for v in values))
    n = len(segments)
    ax.set_xlim(lo - 0.03 * (hi - lo), hi * 1.12)
    ax.set_ylim(n - 0.5, -0.85)
    _vertical_grid(ax, theme)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g} pp"))
    ax.axvline(break_even, color=theme.ink_secondary, lw=REFERENCE, dashes=(4, 2.7), zorder=3)
    dx, dy = c.px(ax)
    ax.text(
        break_even + 6 * dx,
        -0.85 + 2 * dy,
        f"Break-even {_num(break_even * 100, 1)} pp",
        ha="left",
        va="top",
        fontsize=11 * PT,
        color=theme.ink_secondary,
        zorder=5,
    )
    for i, seg in enumerate(segments):
        est = seg["uplift"][seg["recommended_arm"]]
        color = theme.series[ARM_SLOT[seg["recommended_arm"]]]
        _hbar(c, ax, y=i, end=est["value"], thickness=22, color=color)
        _whisker(c, ax, y=i, low=est["ci_low"], high=est["ci_high"])
        _bar_label(c, ax, y=i, tip=max(est["ci_high"], est["value"]), text=_pp(est["value"]))
        ypx = c.y_px(ax, i)
        rule = textwrap.wrap(seg["rule"], 54)[:2]
        top_line = ypx - 9 * len(rule)
        c.text(
            MARGIN,
            top_line,
            f"{seg['code']} · {seg['share']:.0%} of customers",
            weight="semibold",
            va="center",
        )
        for k, line in enumerate(rule):
            c.text(
                MARGIN,
                top_line + 18 * (k + 1),
                line,
                size=11,
                color=theme.ink_secondary,
                va="center",
            )
    c.footer(
        f"Break-even = e-mail cost ${econ['cost_per_email']:.2f} ÷ value of a visit "
        f"${econ['value_per_visit']:.2f} ({econ['gross_margin']:.0%} margin × "
        f"${econ['revenue_per_visit']:.2f} revenue per visit) · " + _source(results)
    )
    return c.fig


# --------------------------------------------------------------------------------------
# 5. Always-on learning: Thompson sampling vs a uniform A/B/n test (replay)
# --------------------------------------------------------------------------------------

BANDIT_LINES = (
    ("ts_global", "Thompson sampling"),
    ("ts_contextual", "Thompson sampling per purchase profile"),
    ("ab_test", "Uniform A/B/n test"),
)


def bandit_learning(results: dict[str, Any], theme: Theme) -> Figure:
    bandit = results["bandit"]
    policies = {p["key"]: p for p in bandit["policies"]}
    hindsight = policies["hindsight_best_campaign"]
    recovered = bandit["regret_recovered_vs_ab_test"]
    replays = results["meta"].get("bandit_replays")

    c = Canvas(theme, 960, 560)
    y = c.header(
        f"Thompson sampling recovers {recovered:.0%} of what a fixed A/B/n test gives up",
        "Net visits per 1,000 decisions (visits minus the cost of each e-mail, counted in "
        "visits) as decisions accumulate · unbiased replay on the real experiment log"
        + (f", averaged over {replays} random orderings" if replays else ""),
    )
    items: list[tuple[Artist, str]] = [
        (_line_key(theme.series[i]), label) for i, (_, label) in enumerate(BANDIT_LINES)
    ]
    items.append((_dashed_key(theme), "Best single campaign in hindsight"))
    c.legend(y + 4, items)
    c.text(MARGIN, y + 40, "Net visits per 1,000 decisions", color=theme.ink_secondary)
    ax = c.axes(left=76, top=y + 66, right=70, bottom=92)

    start = 300
    lo: list[float] = []
    hi: list[float] = []
    for slot, (key, _) in enumerate(BANDIT_LINES):
        p = policies[key]
        xs = np.array(p["checkpoints"], dtype=float)
        keep = xs >= start
        ys = np.array(p["mean_reward"])[keep] * 1000
        color = theme.series[slot]
        if key != "ts_contextual":
            band_lo = np.array(p["band_low"])[keep] * 1000
            band_hi = np.array(p["band_high"])[keep] * 1000
            ax.fill_between(xs[keep], band_lo, band_hi, color=color, alpha=theme.wash, lw=0)
            lo.extend(band_lo)
            hi.extend(band_hi)
        ax.plot(xs[keep], ys, color=color, lw=LINE, solid_capstyle="round", zorder=4 - slot)
        lo.extend(ys)
        hi.extend(ys)
        if key != "ts_contextual":
            ax.text(
                xs[keep][-1] * 1.04,
                ys[-1],
                _num(p["final"] * 1000, 1),
                va="center",
                ha="left",
                fontsize=12 * PT,
                color=theme.ink,
                fontweight="semibold",
            )
    ref = hindsight["final"] * 1000
    ax.axhline(ref, color=theme.ink_secondary, lw=REFERENCE, dashes=(4, 2.7), zorder=2)
    ax.set_xscale("log")
    xmax = max(max(policies[k]["checkpoints"]) for k, _ in BANDIT_LINES)
    ax.set_xlim(start, xmax)
    span = max([*hi, ref]) - min(lo)
    ax.set_ylim(min(lo) - 0.05 * span, max([*hi, ref]) + 0.08 * span)
    _, dy = c.px(ax)
    ax.text(
        start * 1.05,
        ref + 6 * dy,
        f"Best single campaign in hindsight · {_num(ref, 1)}",
        va="bottom",
        ha="left",
        fontsize=11 * PT,
        color=theme.ink_secondary,
    )
    ax.grid(axis="y", color=theme.grid, linewidth=HAIRLINE, linestyle="-")
    ax.grid(axis="x", which="major", color=theme.grid, linewidth=HAIRLINE, linestyle="-")
    ax.xaxis.set_major_locator(
        FixedLocator([t for t in (300, 1000, 3000, 10000, 20000) if t <= xmax])
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v, 0)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v, 0)))
    c.text(
        c.width / 2,
        c.height - 58,
        "Decisions made (log scale)",
        color=theme.ink_secondary,
        ha="center",
    )
    c.footer("Bands: 10th–90th percentile across orderings · " + _source(results))
    return c.fig


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------

ChartFn = Callable[[dict[str, Any], Theme], Figure]

CHARTS: dict[str, ChartFn] = {
    "budget_curve": budget_curve,
    "experiment_readout": experiment_readout,
    "heterogeneity": heterogeneity,
    "segments": segment_playbook,
    "bandit": bandit_learning,
}


def _stable(obj: Any) -> Any:
    """Drop volatile fields (timings) so equal numbers give an equal hash."""
    if isinstance(obj, dict):
        return {k: _stable(v) for k, v in obj.items() if k != "seconds"}
    if isinstance(obj, list):
        return [_stable(v) for v in obj]
    return obj


def _inputs_digest(payload: Any) -> str:
    blob = json.dumps(_stable(payload), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _up_to_date(stamp: Path, digest: str, paths: list[Path]) -> bool:
    return stamp.exists() and stamp.read_text().strip() == digest and all(p.exists() for p in paths)


def render_all(results: dict[str, Any], out_dir: Path, *, force: bool = False) -> list[Path]:
    """Write ``<name>.png`` (light) and ``<name>-dark.png`` for every chart.

    A hash of the numbers the charts show is stored beside them; if it is unchanged, the
    existing images are kept. Text rendering can differ by a pixel between machines, so
    this, not byte-identical output, is what keeps the weekly run from committing
    images whose content did not change.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / f"{name}{'' if theme is LIGHT else '-dark'}.png"
        for name in CHARTS
        for theme in THEMES
    ]
    meta = results["meta"]
    digest = _inputs_digest(
        {
            **{k: results[k] for k in ("readout", "heterogeneity", "segments", "policy", "bandit")},
            "dataset": meta["dataset"],
            "version": meta["version"],
            "bandit_replays": meta.get("bandit_replays"),
        }
    )
    stamp = out_dir / ".charts.sha256"
    if not force and _up_to_date(stamp, digest, paths):
        return paths
    with mpl.rc_context(_rc()):
        for path in paths:
            name, dark = path.stem.removesuffix("-dark"), path.stem.endswith("-dark")
            theme = DARK if dark else LIGHT
            CHARTS[name](results, theme).savefig(
                path, dpi=DPI * SCALE, facecolor=theme.surface, metadata={"Software": None}
            )
    stamp.write_text(digest + "\n")
    return paths


# --------------------------------------------------------------------------------------
# Robustness: the gains across many random splits (strip plot)
# --------------------------------------------------------------------------------------

ROBUSTNESS_LABEL = {
    "0.10_random": "10% send vs random",
    "0.25_random": "25% send vs random",
    "0.50_random": "50% send vs random",
    "all_random": "All budgets vs random",
    "0.10_response": "10% send vs response model",
    "0.50_response": "50% send vs response model",
    "0.10_cate": "10% send vs per-customer uplift",
    "everyone_blast": "Everyone: vs best single campaign",
}
ROBUSTNESS_ROWS = tuple(ROBUSTNESS_LABEL)


def _reference_value(reference: dict[str, Any] | None, key: str) -> float | None:
    if reference is None:
        return None
    if key == "everyone_blast":
        return float(reference["email_everyone"]["difference"]["value"])
    scope, base = key.split("_", 1)
    block = reference["all_budgets"] if scope == "all" else reference["budgets"][scope]
    return float(block[base]["difference"]["value"])


def robustness_chart(report: dict[str, Any], theme: Theme) -> Figure:
    rows = {r["key"]: r for r in report["summary"]}
    keys = [k for k in ROBUSTNESS_ROWS if k in rows]
    n = report["n_splits"]
    head = rows["0.10_random"]
    wins = round(head["difference_per_1000"]["share_positive"] * n)
    label_w, right_w = 236, 178

    c = Canvas(theme, 960, 226 + 46 * len(keys))
    y = c.header(
        f"GrowthPilot beats random targeting at a 10% send in {wins} of {n} random splits",
        "Extra visits per 1,000 held-out customers compared with each baseline · each dot is "
        "one random 70/30 split with its own model selection, segmentation and evaluation",
    )
    c.legend(
        y + 4,
        [
            (_swatch(theme.series[0]), "One random split"),
            (_swatch(theme.series[1]), "Published split (seed 42)"),
            (_line_key(theme.ink), "Median"),
        ],
    )
    ax = c.axes(left=MARGIN + label_w, top=y + 44, right=right_w, bottom=86)
    values = [v for k in keys for v in rows[k]["values"]]
    lo, hi = min(0.0, *values), max(0.0, *values)
    pad = 0.06 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    _vertical_grid(ax, theme)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v, 0)))
    _, dy = c.px(ax)
    jitter = np.linspace(-1, 1, n) * 12 * dy
    order = np.random.default_rng(0).permutation(n)
    for i, key in enumerate(keys):
        row = rows[key]
        ax.scatter(
            np.asarray(row["values"]),
            i + jitter[order],
            s=(8 * PT) ** 2,
            color=theme.series[0],
            alpha=0.85,
            edgecolors=theme.surface,
            linewidths=1.5 * PT,
            zorder=3,
        )
        med = row["difference_per_1000"]["median"]
        ax.plot(
            [med, med],
            [i - 18 * dy, i + 18 * dy],
            color=theme.ink,
            lw=LINE,
            zorder=4,
            solid_capstyle="round",
        )
        ref = _reference_value(report.get("reference"), key)
        if ref is not None:
            ax.scatter(
                [ref],
                [i],
                s=(9 * PT) ** 2,
                color=theme.series[1],
                edgecolors=theme.surface,
                linewidths=2 * PT,
                zorder=5,
            )
        c.text(MARGIN, c.y_px(ax, i), ROBUSTNESS_LABEL[key], va="center")
        positive = round(row["difference_per_1000"]["share_positive"] * n)
        c.text(
            c.width - right_w + 12,
            c.y_px(ax, i),
            f"{positive}/{n} above 0 · median {_num(med, 1, sign=True)}",
            size=11,
            color=theme.ink_secondary,
            va="center",
        )
    c.text(
        MARGIN + label_w + (c.width - MARGIN - label_w - right_w) / 2,
        c.height - 58,
        "Extra visits per 1,000 customers (GrowthPilot minus baseline)",
        color=theme.ink_secondary,
        ha="center",
    )
    c.footer(
        f"{n} random splits · champion learner re-selected on each split's validation data · "
        f"Data: Hillstrom e-mail experiment · GrowthPilot {report.get('version', '')}".rstrip()
    )
    return c.fig


def render_robustness(report: dict[str, Any], out_dir: Path, *, force: bool = False) -> list[Path]:
    """Write the robustness strip plot (light and dark); skipped if its numbers are unchanged."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "robustness.png", out_dir / "robustness-dark.png"]
    digest = _inputs_digest(
        {k: report.get(k) for k in ("n_splits", "summary", "reference", "version")}
    )
    stamp = out_dir / ".robustness.sha256"
    if not force and _up_to_date(stamp, digest, paths):
        return paths
    with mpl.rc_context(_rc()):
        for path, theme in zip(paths, THEMES, strict=True):
            robustness_chart(report, theme).savefig(
                path, dpi=DPI * SCALE, facecolor=theme.surface, metadata={"Software": None}
            )
    stamp.write_text(digest + "\n")
    return paths
