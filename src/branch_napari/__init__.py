"""Napari plugin for BRANCH SEG + TRACK, BUD, AGE and TOT movie inference.

Four dock widgets: one per module (SEG + TRACK, BUD, AGE) and BRANCH.TOT, which
runs the chosen stages on one movie and draws the overall-dynamics picture of
supplementary Movie S9. The plugin layer is thin: it orchestrates ``branch.seg``,
``branch.track``, ``branch.bud``, ``branch.age`` and ``branch.presentation`` and
never reimplements scientific logic.
Napari is an optional extra of this repository, never a runtime dependency of the
science packages -- ``src/branch/**`` imports nothing from here.

Package-level convenience factories stay lazy so importing this package costs
no Qt import. The npe2 manifest points directly to the widget classes because
Napari inspects their ``napari_viewer`` constructor parameter before injecting
the active viewer.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"
__all__ = ["make_seg_widget", "make_bud_widget", "make_age_widget", "make_tot_widget"]


def make_seg_widget(napari_viewer: Any = None):
    """Construct the BRANCH SEG + TRACK widget."""
    from ._seg_widget import SegInferenceWidget

    return SegInferenceWidget(napari_viewer)


def make_bud_widget(napari_viewer: Any = None):
    """Construct the BRANCH.BUD inference widget."""
    from ._bud_widget import BudInferenceWidget

    return BudInferenceWidget(napari_viewer)


def make_age_widget(napari_viewer: Any = None):
    """Construct the BRANCH.AGE inference widget."""
    from ._age_widget import AgeInferenceWidget

    return AgeInferenceWidget(napari_viewer)


def make_tot_widget(napari_viewer: Any = None):
    """Construct the BRANCH.TOT overall-dynamics widget."""
    from ._tot_widget import TotInferenceWidget

    return TotInferenceWidget(napari_viewer)
