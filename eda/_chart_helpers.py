"""Shared chart primitives and theming for every eda/ notebook (the one copy).

Imported by each notebook's own sibling helper file (_eda_helpers.py, _data_statistics_helpers.py,
_hpo_helpers.py, _worker_analysis_helpers.py) and directly by the HPO/worker notebooks: the
Okabe-Ito colour-blind-safe palette, the shared font sizes, the light/dark `Palette` with per-chart theming
(`apply_chart_theme`/`palette`/`status_color_scale`), the declutter Altair theme and the
dark-mode switch (`theme_switch`). The charts themselves are drawn with the five forms of
eda/_chart_forms.py; notebook-specific compositions stay in that notebook's own helper file.

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair; first-party src.schema.display_names.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import altair as alt

from src.schema.display_names import FAMILY_COLOURS, FAMILY_LABELS, FAMILY_ORDER

# --------------------------------------------------------------------------------------
# Colour/theme constants
# --------------------------------------------------------------------------------------

OKABE_ITO: list[str] = [
    "#000000", "#E69F00", "#56B4E9", "#009E73",
    "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
]
# Okabe-Ito's black is reserved for ink/text/axes, so data series start at index 1.
CATEGORICAL: list[str] = OKABE_ITO[1:]
STATUS_COLORS: dict[str, str] = {
    "ok": "#4C9A73", "warn": "#D9A441", "danger": "#C0392B", "unknown": "#9AA0A6",
}
STATUS_COLORS_DARK: dict[str, str] = {
    "ok": "#6FCF97", "warn": "#F2C14E", "danger": "#EB5757", "unknown": "#9AA0A6",
}

# The chart's own background per theme (dark=False/True): marimo draws Vega on a dark canvas in
# dark mode, so a chart themed for one mode without its background loses its text.
BACKGROUND: dict[bool, str] = {False: "#FFFFFF", True: "#1C1D21"}

# --------------------------------------------------------------------------------------
# Chart sizes (pixels)
# --------------------------------------------------------------------------------------

FONT_SIZE_LABEL = 9  # text marks on the data: bar counts, shares, stars
FONT_SIZE_NOTE = 10  # an annotation beside a mark
FONT_SIZE_BODY = 11  # axis and legend labels, and bold value labels
FONT_SIZE_AXIS_TITLE = 12
FONT_SIZE_TITLE = 14
# Category axis labels are cut at these widths.
LABEL_LIMIT = 220


def hex_to_rgb01(value: str) -> tuple[float, float, float]:
    """`#rrggbb` -> (r, g, b) floats in [0, 1] (a fill's brightness, a lighter shade)."""
    value = value.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (r, g, b)




# --------------------------------------------------------------------------------------
# Light/dark palette + per-chart-call theming
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Palette:
    """Theme colours for one light/dark mode."""

    axis_domain: str
    axis_grid: str
    axis_label: str
    title_color: str
    ink: str
    point_cloud: str
    status_colors: dict[str, str] = field(default_factory=dict)


LIGHT_PALETTE = Palette(
    axis_domain="#B0B0B0", axis_grid="#EAEAEA", axis_label="#333333", title_color="#1A2540",
    ink="#1A1A1A", point_cloud="#9AA0A6", status_colors=STATUS_COLORS,
)
DARK_PALETTE = Palette(
    axis_domain="#5A5F66", axis_grid="#333842", axis_label="#D6D9DE", title_color="#EDEFF2",
    ink="#F2F3F5", point_cloud="#8A9099", status_colors=STATUS_COLORS_DARK,
)


def palette(dark: bool = False) -> Palette:
    """The light or dark Palette."""
    return DARK_PALETTE if dark else LIGHT_PALETTE


def apply_chart_theme(chart: alt.Chart, dark: bool = False) -> alt.Chart:
    """The one chart theme -- call this as the LAST step of every chart-building function, on the
    fully-assembled chart object: axis, title and legend colours and sizes, and the background."""
    p = palette(dark)
    return (
        chart.properties(background=BACKGROUND[bool(dark)])
        .configure_view(stroke=None)
        .configure_axis(
            domainColor=p.axis_domain, gridColor=p.axis_grid, tickColor=p.axis_domain,
            labelFontSize=FONT_SIZE_BODY, titleFontSize=FONT_SIZE_AXIS_TITLE,
            labelColor=p.axis_label, titleColor=p.axis_label,
        )
        .configure_title(fontSize=FONT_SIZE_TITLE, fontWeight="bold", color=p.title_color)
        .configure_legend(
            labelFontSize=FONT_SIZE_BODY, titleFontSize=FONT_SIZE_AXIS_TITLE,
            labelColor=p.axis_label, titleColor=p.axis_label,
        )
    )


def family_scale() -> alt.Scale:
    """Colour scale over the family labels, one hue per family in every notebook."""
    return alt.Scale(domain=[FAMILY_LABELS[f] for f in FAMILY_ORDER], range=[FAMILY_COLOURS[f] for f in FAMILY_ORDER])


def status_color_scale(
    dark: bool = False, domain: list | None = None, key_map: dict | None = None,
) -> alt.Scale:
    """Altair colour scale mapping status keys (ok/warn/danger/unknown, or `key_map`-renamed
    domain values) onto the palette's status colours."""
    p = palette(dark)
    order = domain or ["ok", "warn", "danger", "unknown"]
    km = key_map or {k: k for k in order}
    return alt.Scale(domain=order, range=[p.status_colors[km[k]] for k in order])


# `alt.theme.register` (singular, decorator-based) is altair>=5.5's API, but the altair
# micropip resolves in Pyodide (confirmed by an actual browser run) doesn't have it, only the
# older `alt.themes.register`/`alt.themes.enable` (plural) API. Both local altair and
# Pyodide's altair support the old API, but using it unconditionally raises
# AltairDeprecationWarning locally -- so try the new API first (silent) and only fall back
# where the new one isn't there.
_THEME_NAME = "itsm_declutter"
_THEME_CONFIG = {
    "config": {
        "view": {"stroke": None},
        "axis": {
            "domainColor": "#B0B0B0", "gridColor": "#EAEAEA", "tickColor": "#B0B0B0",
            "labelFontSize": FONT_SIZE_BODY, "titleFontSize": FONT_SIZE_AXIS_TITLE,
            "labelColor": "#333333", "titleColor": "#333333",
        },
        "title": {"fontSize": FONT_SIZE_TITLE, "fontWeight": "bold", "color": "#1A2540"},
        "legend": {"labelFontSize": FONT_SIZE_BODY, "titleFontSize": FONT_SIZE_AXIS_TITLE},
        "range": {"category": CATEGORICAL},
        "bar": {"binSpacing": 1},
    }
}
if hasattr(alt, "theme") and hasattr(alt.theme, "register"):
    alt.theme.register(_THEME_NAME, enable=True)(lambda: alt.theme.ThemeConfig(_THEME_CONFIG))

    def register_altair_theme() -> None:
        """Re-enable the theme."""
        alt.theme.enable(_THEME_NAME)
else:
    alt.themes.register(_THEME_NAME, lambda: _THEME_CONFIG)

    def register_altair_theme() -> None:
        alt.themes.enable(_THEME_NAME)


register_altair_theme()


def theme_switch(mo, *, label: str = "Dark mode charts"):
    """`dark_mode = theme_switch(mo)` in a notebook's setup cell; every downstream chart cell
    then passes `dark=dark_mode.value` through.

    Seeded from `mo.app_meta().theme`, but that alone is not enough: it is NOT reactive (a
    cell reading it does not re-run when the app theme changes) and "system" always resolves
    to "light" server-side (the frontend never reports the OS preference back to the kernel).
    A `mo.ui` element IS reactive, so this switch lets a user fix an initially-wrong guess
    with one click. `mo` is passed in, so this module itself never imports marimo.
    """
    return mo.ui.switch(value=mo.app_meta().theme == "dark", label=label)
