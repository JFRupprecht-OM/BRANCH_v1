"""Movie-channel discovery tests for the Napari-only display boundary."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from branch_napari._movie import (
    MovieChannelError,
    add_movie_channel_layers,
    load_movie_channels,
)


class MovieChannelLoadingTests(unittest.TestCase):
    def _grayscale(self, path: Path, array: np.ndarray, axes: str = "QYX") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(
            path,
            array,
            metadata={"axes": axes},
            photometric="minisblack",
        )

    def test_generated_soma_companion_is_not_loaded_as_a_startup_channel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "acquisition"
            membrane = np.arange(4 * 8 * 9, dtype=np.uint8).reshape(4, 8, 9)
            soma = np.linspace(0.0, 1.0, membrane.size, dtype=np.float32).reshape(
                membrane.shape
            )
            movie = root / "movie.tif"
            self._grayscale(movie, membrane)
            self._grayscale(root / "skeleton" / "soma.tif", soma)

            loaded = load_movie_channels(movie)

        np.testing.assert_array_equal(loaded.membrane, membrane)
        self.assertEqual(loaded.membrane_axes, "QYX")
        self.assertFalse(loaded.has_soma)
        self.assertIsNone(loaded.soma)

    def test_plain_movie_remains_a_membrane_only_inference_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "movie.tif"
            membrane = np.full((3, 8, 9), 17, dtype=np.uint8)
            self._grayscale(movie, membrane)
            loaded = load_movie_channels(movie)

        np.testing.assert_array_equal(loaded.membrane, membrane)
        self.assertFalse(loaded.has_soma)
        self.assertEqual(loaded.membrane_axes, "QYX")

    def test_generated_soma_companion_alignment_is_irrelevant_at_startup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "acquisition"
            movie = root / "movie.tif"
            self._grayscale(movie, np.zeros((4, 8, 9), dtype=np.uint8))
            self._grayscale(
                root / "skeleton" / "soma.tif",
                np.zeros((3, 8, 9), dtype=np.float32),
            )
            loaded = load_movie_channels(movie)

        self.assertEqual(loaded.membrane.shape, (4, 8, 9))
        self.assertFalse(loaded.has_soma)

    def test_named_ome_channels_are_selected_by_name_not_position(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "named.ome.tif"
            array = np.empty((3, 2, 8, 9), dtype=np.uint16)
            array[:, 0] = 901  # soma deliberately comes first
            array[:, 1] = 117  # membrane deliberately comes second
            tifffile.imwrite(
                movie,
                array,
                ome=True,
                metadata={
                    "axes": "TCYX",
                    "Channel": {"Name": ["soma fluorescence", "membrane signal"]},
                },
            )

            loaded = load_movie_channels(movie)

        np.testing.assert_array_equal(loaded.membrane, array[:, 1])
        np.testing.assert_array_equal(loaded.soma, array[:, 0])
        self.assertEqual(loaded.membrane_axes, "TYX")
        self.assertEqual(loaded.soma_axes, "TYX")
        self.assertEqual(loaded.soma_kind, "signal")
        self.assertIn("channel 1", loaded.membrane_source)
        self.assertIn("channel 0", loaded.soma_source)

    def test_named_tiff_series_are_selected_by_name_not_series_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "named-series.ome.tif"
            soma = np.full((3, 8, 9), 73, dtype=np.uint16)
            membrane = np.full((3, 8, 9), 29, dtype=np.uint16)
            with tifffile.TiffWriter(movie, ome=True) as writer:
                writer.write(soma, metadata={"axes": "TYX", "Name": "soma signal"})
                writer.write(
                    membrane,
                    metadata={"axes": "TYX", "Name": "plasma membrane"},
                )

            loaded = load_movie_channels(movie)

        np.testing.assert_array_equal(loaded.membrane, membrane)
        np.testing.assert_array_equal(loaded.soma, soma)
        self.assertEqual(loaded.membrane_axes, "TYX")
        self.assertIn("plasma membrane", loaded.membrane_source)
        self.assertIn("soma signal", loaded.soma_source)

    def test_unnamed_channels_are_not_assigned_from_c1_c2_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "unnamed.tif"
            tifffile.imwrite(
                movie,
                np.zeros((3, 2, 8, 9), dtype=np.uint8),
                metadata={"axes": "TCYX"},
            )
            with self.assertRaisesRegex(MovieChannelError, "not assume C1/C2"):
                load_movie_channels(movie)

    def test_numeric_ome_names_are_not_treated_as_semantic_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "numeric.ome.tif"
            tifffile.imwrite(
                movie,
                np.zeros((3, 2, 8, 9), dtype=np.uint8),
                ome=True,
                metadata={
                    "axes": "TCYX",
                    "Channel": {"Name": ["C1", "C2"]},
                },
            )
            with self.assertRaisesRegex(MovieChannelError, "not infer roles"):
                load_movie_channels(movie)

    def test_bundled_default_loads_only_the_raw_membrane_movie(self) -> None:
        from branch_napari._examples import resolve_example

        example = resolve_example()
        if not example.available or example.path is None:
            self.skipTest("bundled SEG/BUD example is not provisioned")
        loaded = load_movie_channels(example.path)
        self.assertEqual(loaded.membrane_axes, "QYX")
        self.assertEqual(loaded.membrane.dtype, np.uint8)
        self.assertFalse(loaded.has_soma)

    def test_bundled_age_movie_is_single_membrane_series_without_soma(self) -> None:
        from branch_napari._examples import resolve_age_example

        example = resolve_age_example()
        if not example.available or example.path is None:
            self.skipTest("bundled AGE example is not provisioned")
        loaded = load_movie_channels(example.path)
        self.assertEqual(loaded.membrane_axes, "ZYX")
        self.assertEqual(loaded.membrane.dtype, np.uint8)
        self.assertFalse(loaded.has_soma)


class MovieLayerTests(unittest.TestCase):
    def test_layers_are_named_visible_aligned_and_mark_only_membrane_for_inference(self) -> None:
        membrane = np.full((3, 8, 9), 31, dtype=np.uint8)
        soma = np.full((3, 8, 9), 0.75, dtype=np.float32)
        # Construct through the public value object so the layer test also pins
        # the provenance fields that widgets receive.
        from branch_napari._movie import MovieChannels

        loaded = MovieChannels(
            path=Path("movie.tif"),
            membrane=membrane,
            membrane_axes="TYX",
            membrane_source="named channel 1 ('membrane')",
            source_axes="TCYX",
            soma=soma,
            soma_axes="TYX",
            soma_path=Path("movie.tif"),
            soma_source="named channel 0 ('soma')",
            soma_kind="signal",
            channel_names=("soma", "membrane"),
        )
        layers = {}

        def add_image(name, data, **kwargs):
            layer = type(
                "Layer",
                (),
                {"name": name, "data": np.asarray(data), "kwargs": kwargs},
            )()
            layers[name] = layer
            return layer

        names = add_movie_channel_layers(
            add_image,
            "acquisition",
            loaded,
            lambda array: (float(np.min(array)), float(np.max(array))),
        )

        self.assertEqual(
            names,
            ("acquisition — membrane signal", "acquisition — soma signal"),
        )
        membrane_layer = layers[names[0]]
        soma_layer = layers[names[1]]
        np.testing.assert_array_equal(membrane_layer.data, membrane)
        np.testing.assert_array_equal(soma_layer.data, soma)
        self.assertTrue(membrane_layer.kwargs["visible"])
        self.assertTrue(soma_layer.kwargs["visible"])
        self.assertEqual(soma_layer.kwargs["colormap"], "magenta")
        self.assertEqual(soma_layer.kwargs["blending"], "additive")
        self.assertTrue(membrane_layer.kwargs["metadata"]["inference_input"])
        self.assertFalse(soma_layer.kwargs["metadata"]["inference_input"])


if __name__ == "__main__":
    unittest.main()
