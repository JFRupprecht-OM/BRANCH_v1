"""Plugin-only movie channel discovery and display metadata.

BRANCH science modules consume one grayscale membrane sequence.  Napari may
show additional context, but that display convenience must never change the
array handed to SEG, BUD, or AGE.

The packaged validation corpus does not store membrane and soma as channel 1
and channel 2 of one TIFF.  It stores ``movie.tif`` as one membrane-only
``QYX`` series.  Adjacent ``skeleton/soma.tif`` and ``ij_sift/soma.tif`` files
are generated model outputs, not acquired input channels, so they are never
loaded at startup.  User-selected multi-channel TIFFs are split only when their
metadata names the membrane and soma channels or series; numeric order is never
guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np


class MovieChannelError(ValueError):
    """A movie's membrane/soma roles cannot be established safely."""


@dataclass(frozen=True)
class MovieChannels:
    """Membrane inference input plus optional soma display context."""

    path: Path
    membrane: np.ndarray
    membrane_axes: str
    membrane_source: str
    source_axes: str
    soma: Optional[np.ndarray] = None
    soma_axes: Optional[str] = None
    soma_path: Optional[Path] = None
    soma_source: Optional[str] = None
    soma_kind: Optional[str] = None
    channel_names: Tuple[str, ...] = ()

    @property
    def has_soma(self) -> bool:
        return self.soma is not None

    @property
    def soma_layer_role(self) -> str:
        if self.soma_kind == "probability":
            return "soma probability"
        if self.soma_kind == "mask":
            return "soma mask"
        return "soma signal"

    @property
    def summary(self) -> str:
        # A missing soma channel is stated by its absence alone (owner request,
        # 2026-10-30): "membrane only", without naming what was not identified.
        if not self.has_soma:
            return "membrane only"
        return (
            f"membrane from {self.membrane_source}; "
            f"{self.soma_layer_role} from {self.soma_source}"
        )


def _semantic_role(name: Optional[str]) -> Optional[str]:
    """Return a scientific role only when the supplied name says it explicitly."""
    if not name:
        return None
    compact = re.sub(r"[^a-z0-9]+", "", str(name).lower())
    membrane = "membrane" in compact
    soma = "soma" in compact or "cellbody" in compact
    if membrane and soma:
        raise MovieChannelError(
            f"Channel or series name {name!r} names both membrane and soma"
        )
    if membrane:
        return "membrane"
    if soma:
        return "soma"
    return None


def _ome_channel_names(handle: Any, image_index: int = 0) -> Tuple[str, ...]:
    """Read OME channel names without depending on namespace prefixes."""
    xml = handle.ome_metadata
    if not xml:
        return ()
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return ()
    images = [element for element in root.iter() if element.tag.rsplit("}", 1)[-1] == "Image"]
    if image_index >= len(images):
        return ()
    channels = [
        element
        for element in images[image_index].iter()
        if element.tag.rsplit("}", 1)[-1] == "Channel"
    ]
    return tuple(str(element.attrib.get("Name", "")) for element in channels)


def _metadata_channel_names(handle: Any, count: int) -> Tuple[str, ...]:
    """Use semantic metadata only; never manufacture names from positions."""
    names = _ome_channel_names(handle)
    if len(names) == count:
        return names

    imagej = handle.imagej_metadata or {}
    labels = imagej.get("Labels")
    if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        values = tuple(str(value) for value in labels)
        if len(values) == count:
            return values

    shaped = handle.shaped_metadata
    if isinstance(shaped, Sequence) and not isinstance(shaped, (str, bytes)):
        shaped = shaped[0] if shaped else None
    if isinstance(shaped, dict):
        for key in ("channel_names", "ChannelNames", "channels"):
            values = shaped.get(key)
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                result = tuple(str(value) for value in values)
                if len(result) == count:
                    return result
    return ()


def _role_indices(names: Sequence[str], context: str) -> Tuple[int, int]:
    roles = [_semantic_role(name) for name in names]
    membrane = [index for index, role in enumerate(roles) if role == "membrane"]
    soma = [index for index, role in enumerate(roles) if role == "soma"]
    if len(membrane) != 1 or len(soma) != 1:
        raise MovieChannelError(
            f"{context} must name exactly one membrane and one soma channel; "
            f"found names {tuple(names)!r}. BRANCH will not infer roles from "
            "channel numbers or array order."
        )
    return membrane[0], soma[0]


def _soma_kind(array: np.ndarray, *, acquired_signal: bool) -> str:
    if acquired_signal:
        return "signal"
    value = np.asarray(array)
    if value.dtype.kind == "b":
        return "mask"
    if value.dtype.kind in "iu" and value.size:
        minimum = int(np.min(value))
        maximum = int(np.max(value))
        if minimum >= 0 and maximum <= 1:
            return "mask"
        return "signal"
    if value.dtype.kind == "f" and value.size:
        minimum = float(np.nanmin(value))
        maximum = float(np.nanmax(value))
        if np.isfinite(minimum) and np.isfinite(maximum) and minimum >= 0.0 and maximum <= 1.0:
            return "probability"
    return "signal"


def _validate_alignment(
    membrane: np.ndarray,
    soma: np.ndarray,
    membrane_source: str,
    soma_source: str,
) -> None:
    if membrane.shape != soma.shape:
        raise MovieChannelError(
            f"Membrane {membrane_source} has shape {membrane.shape}, but soma "
            f"{soma_source} has shape {soma.shape}; channels are not temporally "
            "and spatially aligned."
        )


def load_movie_channels(path: Path) -> MovieChannels:
    """Load a membrane movie and optional soma context without guessing roles.

    Supported forms:

    * one grayscale membrane series;
    * one OME/ImageJ series with an explicit ``C`` axis and semantic names;
    * two or more semantically named TIFF series.

    A plain grayscale movie remains a valid membrane-only input.  Ambiguous
    multi-channel or multi-series files raise instead of silently selecting
    ``series[0]`` or channel zero.
    """
    import tifffile

    target = Path(path).expanduser().resolve()
    with tifffile.TiffFile(str(target)) as handle:
        series_list = list(handle.series)
        if not series_list:
            raise MovieChannelError(f"TIFF {target} contains no readable image series")

        if len(series_list) > 1:
            names = tuple(str(series.name or "") for series in series_list)
            membrane_index, soma_index = _role_indices(names, "TIFF series")
            membrane_series = series_list[membrane_index]
            soma_series = series_list[soma_index]
            membrane_axes = str(membrane_series.axes).upper()
            soma_axes = str(soma_series.axes).upper()
            if "C" in membrane_axes or "S" in membrane_axes:
                raise MovieChannelError(
                    f"Named membrane series declares axes {membrane_axes!r}; it must "
                    "already be a grayscale YX or TYX-like series."
                )
            if "C" in soma_axes or "S" in soma_axes:
                raise MovieChannelError(
                    f"Named soma series declares axes {soma_axes!r}; it must already "
                    "be a grayscale YX or TYX-like series."
                )
            membrane = np.asarray(membrane_series.asarray())
            soma = np.asarray(soma_series.asarray())
            _validate_alignment(
                membrane,
                soma,
                f"series {membrane_index} ({names[membrane_index]!r})",
                f"series {soma_index} ({names[soma_index]!r})",
            )
            return MovieChannels(
                path=target,
                membrane=membrane,
                membrane_axes=membrane_axes,
                membrane_source=f"named series {names[membrane_index]!r}",
                source_axes=";".join(str(series.axes).upper() for series in series_list),
                soma=soma,
                soma_axes=soma_axes,
                soma_path=target,
                soma_source=f"named series {names[soma_index]!r}",
                soma_kind=_soma_kind(soma, acquired_signal=True),
                channel_names=names,
            )

        series = series_list[0]
        axes = str(series.axes).upper()
        if "C" in axes:
            channel_axis = axes.index("C")
            count = int(series.shape[channel_axis])
            names = _metadata_channel_names(handle, count)
            if len(names) != count:
                raise MovieChannelError(
                    f"TIFF {target} declares {count} channels on axes {axes!r} but "
                    "does not provide one semantic name per channel. BRANCH will "
                    "not assume C1/C2 order."
                )
            membrane_index, soma_index = _role_indices(names, "TIFF channels")
            array = np.asarray(series.asarray())
            membrane = np.take(array, membrane_index, axis=channel_axis)
            soma = np.take(array, soma_index, axis=channel_axis)
            selected_axes = axes[:channel_axis] + axes[channel_axis + 1 :]
            _validate_alignment(
                membrane,
                soma,
                f"channel {membrane_index} ({names[membrane_index]!r})",
                f"channel {soma_index} ({names[soma_index]!r})",
            )
            return MovieChannels(
                path=target,
                membrane=membrane,
                membrane_axes=selected_axes,
                membrane_source=(
                    f"named channel {membrane_index} ({names[membrane_index]!r})"
                ),
                source_axes=axes,
                soma=soma,
                soma_axes=selected_axes,
                soma_path=target,
                soma_source=f"named channel {soma_index} ({names[soma_index]!r})",
                soma_kind=_soma_kind(soma, acquired_signal=True),
                channel_names=tuple(names),
            )

        membrane = np.asarray(series.asarray())

    return MovieChannels(
        path=target,
        membrane=membrane,
        membrane_axes=axes,
        membrane_source="the selected grayscale TIFF series",
        source_axes=axes,
    )


def add_movie_channel_layers(
    add_image: Callable[..., Any],
    movie_name: str,
    channels: MovieChannels,
    contrast_limits: Callable[[np.ndarray], Tuple[float, float]],
) -> Tuple[str, ...]:
    """Add clearly named, aligned layers and return their actual Napari names."""
    common = {
        "source_path": str(channels.path),
        "movie_name": movie_name,
        "source_axes": channels.source_axes,
    }
    names: List[str] = []
    membrane_kwargs = {
        "colormap": "gray",
        "contrast_limits": contrast_limits(channels.membrane),
        "visible": True,
        "metadata": {
            **common,
            "branch_role": "input_movie",
            "branch_channel": "membrane",
            "channel_axes": channels.membrane_axes,
            "channel_source": channels.membrane_source,
            "inference_input": True,
        },
    }
    if channels.has_soma:
        membrane_kwargs["blending"] = "additive"
    membrane_layer = add_image(
        f"{movie_name} — membrane signal",
        channels.membrane,
        **membrane_kwargs,
    )
    if membrane_layer is not None:
        names.append(str(membrane_layer.name))

    if channels.has_soma:
        soma_kwargs = {
            "colormap": "magenta",
            "blending": "additive",
            "opacity": 0.65,
            "visible": True,
            "metadata": {
                **common,
                "branch_role": "input_soma_context",
                "branch_channel": "soma",
                "channel_axes": channels.soma_axes,
                "channel_source": channels.soma_source,
                "channel_kind": channels.soma_kind,
                "source_path": str(channels.soma_path or channels.path),
                "inference_input": False,
            },
        }
        if channels.soma_kind == "probability":
            soma_kwargs["contrast_limits"] = (0.0, 1.0)
        else:
            soma_kwargs["contrast_limits"] = contrast_limits(channels.soma)
        soma_layer = add_image(
            f"{movie_name} — {channels.soma_layer_role}",
            channels.soma,
            **soma_kwargs,
        )
        if soma_layer is not None:
            names.append(str(soma_layer.name))
    return tuple(names)
