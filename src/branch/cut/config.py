"""Configuration of Branch.Cut.

Every default is the delivered run script's own value
(``neuron_structure_run_script.py``, 2025-06-04 version). A test asserts the
whole table, because a silently drifted threshold is the failure this package
exists to avoid. Changing a value leaves the reproduced behavior; the run
manifest records the configuration that was used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping

from .contracts import CutError


class CutConfigError(CutError):
    """An invalid configuration."""


@dataclass(frozen=True)
class CutConfig:
    """Algorithmic parameters. Defaults are the delivered code's, verbatim."""

    #: Temporal window of the age maps (``--age_max``). Forward plane ``i`` is
    #: frame ``i + age_window - 1``; persistence plane ``i`` is frame ``i``.
    age_window: int = 64
    #: Stability passes before the tip-to-tip pass (``--n_pass``).
    stability_passes: int = 3
    #: Radius of the disk that dilates the soma, and then erodes the dilation
    #: to clear the skeleton inside it.
    soma_disk: int = 5
    #: ``remove_small_holes(area_threshold=...)`` on the first skeleton.
    hole_area: int = 10
    #: ``remove_small_objects(min_size=..., connectivity=2)`` on the first skeleton.
    min_object_size: int = 200
    #: A graph node inside the soma becomes a soma node only if it lies more
    #: than this many pixels from every soma node already kept.
    soma_node_spacing: float = 3.5
    #: Iteration cap of one cut search (the delivered loop's ``num_iter < 1000``).
    max_iterations: int = 1000
    #: The tip-to-tip second pass. Without it the result is not guaranteed to
    #: be a tree: the stability passes skip every cycle whose values are flat.
    tip_pass: bool = True

    def __post_init__(self) -> None:
        for name in ("age_window", "stability_passes", "soma_disk", "hole_area",
                     "min_object_size", "max_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CutConfigError(f"{name} must be an integer, got {value!r}")
        if self.age_window < 2:
            raise CutConfigError("age_window must be at least 2")
        if self.stability_passes < 0:
            raise CutConfigError("stability_passes must not be negative")
        if self.soma_disk < 0 or self.hole_area < 0 or self.min_object_size < 0:
            raise CutConfigError("soma_disk, hole_area and min_object_size must not be negative")
        if self.max_iterations < 1:
            raise CutConfigError("max_iterations must be at least 1")
        if isinstance(self.soma_node_spacing, bool) or not isinstance(
                self.soma_node_spacing, (int, float)):
            raise CutConfigError("soma_node_spacing must be a number")
        if not self.soma_node_spacing >= 0:
            raise CutConfigError("soma_node_spacing must not be negative")
        if not isinstance(self.tip_pass, bool):
            raise CutConfigError("tip_pass must be true or false")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CutConfig":
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise CutConfigError(f"Unknown CutConfig fields: {', '.join(unknown)}")
        return cls(**dict(values))

    @property
    def is_legacy(self) -> bool:
        """Whether every value is the delivered code's."""
        return self == CutConfig()
