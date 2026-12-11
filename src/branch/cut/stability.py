"""Stability of Branch.Cut: the minimum of forward age and persistence.

A port of the delivered run script, ``neuron_structure_run_script.py:77-85``.
The stability of a pixel is ``min(forward age, persistence)``, where a value of
exactly 0 is read as "no value" and replaced by ``+inf``. It is the minimum,
not the average.

**Alignment.** Both maps have ``age_window - 1`` planes fewer than the movie.
Forward plane ``i`` belongs to frame ``i + age_window - 1``; persistence plane
``i`` belongs to frame ``i``. The frames a map does not cover are padded with
zeros, hence with ``+inf``: in the first ``age_window - 1`` frames stability is
the persistence alone, and in the last ``age_window - 1`` frames it is the
forward age alone.

**What the maps are.** The delivered maps are raw network output, unmasked,
with negative values and no exact zeros. So "0 means no value" applies in
practice to the padded frames only, and a negative value is a low stability,
not a missing one. Maps that are masked or clipped to zero do not have this
meaning, and this module does not accept them: see the package README, Limits.

The delivered script builds the three full float64 stacks in memory. Here one
frame is built at a time, with the same values.
"""

from __future__ import annotations

import numpy as np

from .contracts import CutError


class LegacyStability:
    """Per-frame stability from a forward-age map and a persistence map.

    ``forward`` and ``persistence`` are ``[N, Y, X]`` arrays of the same shape,
    as written by the delivered AGE scripts (``age_64_forward.tif`` and
    ``age_64_backward.tif``). They are read, never modified.
    """

    def __init__(self, forward: np.ndarray, persistence: np.ndarray,
                 age_window: int = 64) -> None:
        if isinstance(age_window, bool) or not isinstance(age_window, (int, np.integer)):
            raise CutError(f"age_window must be an integer, got {age_window!r}")
        if age_window < 2:
            raise CutError("age_window must be at least 2")
        for name, array in (("forward", forward), ("persistence", persistence)):
            if getattr(array, "ndim", None) != 3:
                raise CutError(
                    f"the {name} map must have shape [N, Y, X], got "
                    f"{getattr(array, 'shape', None)}")
            if array.shape[0] < 1:
                raise CutError(f"the {name} map has no plane")
        if tuple(forward.shape) != tuple(persistence.shape):
            raise CutError(
                "the forward and persistence maps must have the same shape, got "
                f"{tuple(forward.shape)} and {tuple(persistence.shape)}")
        self._forward = forward
        self._persistence = persistence
        self.age_window = int(age_window)

    @property
    def frame_count(self) -> int:
        """Movie frames covered: the map planes plus ``age_window - 1``."""
        return int(self._forward.shape[0]) + self.age_window - 1

    @property
    def frame_shape(self):
        return tuple(int(item) for item in self._forward.shape[1:])

    def forward_frame(self, frame: int) -> np.ndarray:
        """Forward age of movie frame ``frame`` as float64, 0 where not covered."""
        return self._plane(self._forward, frame - (self.age_window - 1), frame)

    def persistence_frame(self, frame: int) -> np.ndarray:
        """Persistence of movie frame ``frame`` as float64, 0 where not covered."""
        return self._plane(self._persistence, frame, frame)

    def _plane(self, stack: np.ndarray, plane: int, frame: int) -> np.ndarray:
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise CutError(f"frame must be an integer, got {frame!r}")
        if frame < 0 or frame >= self.frame_count:
            raise CutError(
                f"frame {frame} is outside the {self.frame_count} frames the age maps cover")
        out = np.zeros(self.frame_shape)
        if 0 <= plane < stack.shape[0]:
            out[...] = stack[plane]
        return out

    def frame(self, frame: int) -> np.ndarray:
        """Stability of movie frame ``frame``: float64 ``[Y, X]``."""
        forward_stability = self.forward_frame(frame)
        backward_stability = self.persistence_frame(frame)

        forward_stability[forward_stability == 0] = np.inf
        backward_stability[backward_stability == 0] = np.inf

        return np.minimum(forward_stability, backward_stability)


def legacy_stability(forward: np.ndarray, persistence: np.ndarray,
                     age_window: int = 64) -> np.ndarray:
    """The whole stability stack, float64 ``[N + age_window - 1, Y, X]``.

    The same values as :class:`LegacyStability`, in one array, as the delivered
    script builds them. Meant for small stacks and tests: a real movie needs
    several gigabytes this way.
    """
    source = LegacyStability(forward, persistence, age_window)
    return np.stack([source.frame(index) for index in range(source.frame_count)])
