"""Re-derive example/training disjointness from the filesystem so it cannot rot.

Data-backed. These skip in a source-only unit run, but per the plan they are a
release gate in the environment that builds the plugin: set
``BRANCH_NAPARI_REQUIRE_EXAMPLE_DATA=1`` to turn a skip into a failure.

The claim under test is deliberately narrow -- detectable disjointness, not
biological independence. See ``docs/BRANCH_NAPARI_EXAMPLE_DATA.md``.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

import tifffile

from branch_napari._examples import (
    EXAMPLE_DATASET_KEY,
    EXAMPLE_MOVIE_DIRECTORY,
    EXAMPLE_MOVIE_FILENAME,
    SplitRelation,
    acquisition_group_for,
    list_example_clips,
    read_checkpoint_splits,
    resolve_example,
)

REQUIRE = os.environ.get("BRANCH_NAPARI_REQUIRE_EXAMPLE_DATA") == "1"

#: The three 2024 ``clean_movies`` field sizes. None appears in SEG training.
TWENTY_TWENTY_FOUR_SHAPES = {(1464, 956), (1456, 863), (1383, 930)}


def _normalize(name: str) -> str:
    """Strip non-alphanumerics so ``v'ada`` and ``v_ada`` compare equal."""
    return re.sub(r"[^0-9a-z]", "", name.lower())


class ExampleDataTestCase(unittest.TestCase):
    def _skip_or_fail(self, message: str) -> None:
        if REQUIRE:
            self.fail(f"BRANCH_NAPARI_REQUIRE_EXAMPLE_DATA=1 but {message}")
        self.skipTest(message)


class SegIndependenceTests(ExampleDataTestCase):
    """Name matching *and* shape matching. Either alone is insufficient.

    Name matching alone is what produced an earlier factual error: 69 of the 147
    training stems are anonymized ``frame_<n>_<4char>`` files carrying no
    acquisition name, so a name-only check reports them as unrelated to
    everything.
    """

    def setUp(self) -> None:
        from branch.shared.paths import DataPathError, resolve_dataset

        example = resolve_example()
        if not example.available:
            self._skip_or_fail(example.reason)
        self.example_path = example.path
        try:
            self.training_root = resolve_dataset("membrane_training")
        except DataPathError as exc:
            self._skip_or_fail(str(exc))
        self.image_root = self.training_root / "image"
        if not self.image_root.is_dir():
            self._skip_or_fail(f"membrane_training has no image directory at {self.image_root}")

    def _example_frame_shape(self):
        with tifffile.TiffFile(str(self.example_path)) as handle:
            shape = handle.series[0].shape
        self.assertEqual(len(shape), 3, "the example clip should be a three-dimensional stack")
        return tuple(int(value) for value in shape[1:])

    def test_example_frame_shape_is_a_2024_field_size(self) -> None:
        self.assertIn(self._example_frame_shape(), TWENTY_TWENTY_FOUR_SHAPES)

    def test_no_training_stem_matches_the_example_acquisition_by_name(self) -> None:
        target = _normalize(acquisition_group_for(EXAMPLE_MOVIE_DIRECTORY) or EXAMPLE_MOVIE_DIRECTORY)
        self.assertTrue(target)
        collisions = [
            path.name for path in sorted(self.image_root.glob("*.tif"))
            if target in _normalize(path.stem) or _normalize(path.stem) in target
        ]
        self.assertEqual(collisions, [], "example acquisition name appears in SEG training data")

    def test_no_training_image_has_the_example_frame_shape(self) -> None:
        """The check whose absence produced the original error."""
        expected = self._example_frame_shape()
        collisions = []
        for path in sorted(self.image_root.glob("*.tif")):
            try:
                with tifffile.TiffFile(str(path)) as handle:
                    shape = tuple(int(value) for value in handle.series[0].shape)
            except (OSError, ValueError):
                continue
            spatial = shape[:2] if len(shape) == 2 else shape[-3:-1] if shape[-1] in (3, 4) else shape[:2]
            if tuple(spatial) == expected:
                collisions.append(f"{path.name} {shape}")
        self.assertEqual(collisions, [],
                         f"a SEG training image shares the example frame shape {expected}")


class BudIndependenceTests(ExampleDataTestCase):
    """Derive the BUD relation from the checkpoint's own hashed splits file."""

    def setUp(self) -> None:
        from branch.shared.paths import DataPathError, resolve_dataset

        try:
            resolve_dataset(EXAMPLE_DATASET_KEY)
        except DataPathError as exc:
            self._skip_or_fail(str(exc))
        self.checkpoints = sorted(
            Path("data/outputs/bud/exploratory").rglob("runs/*/best/model.pth")
        )
        if not self.checkpoints:
            self._skip_or_fail("no exploratory BUD checkpoint is present")

    def _splits(self):
        from branch.bud.checkpoints import read_bud_checkpoint

        for candidate in self.checkpoints:
            _, payload, _ = read_bud_checkpoint(candidate)
            record = read_checkpoint_splits(payload)
            if record.available:
                return record
        self._skip_or_fail("no BUD checkpoint has a readable, hash-matching splits file")

    def test_splits_hash_verifies(self) -> None:
        record = self._splits()
        self.assertTrue(record.hash_verified,
                        "splits must match the hash recorded inside the checkpoint")

    def test_example_clip_is_in_neither_train_nor_selection(self) -> None:
        record = self._splits()
        group = acquisition_group_for(EXAMPLE_MOVIE_DIRECTORY)
        self.assertIsNotNone(group)
        self.assertNotIn(group, record.train)
        self.assertNotIn(group, record.validation)
        self.assertNotIn(group, record.test)
        self.assertIs(record.relation_for(group), SplitRelation.ABSENT)

    def test_every_packaged_clip_carries_a_relation_label(self) -> None:
        record = self._splits()
        clips = list_example_clips(record)
        self.assertTrue(clips)
        self.assertTrue(all(clip.acquisition_group for clip in clips),
                        "every clip directory must yield an acquisition group")
        self.assertNotIn(SplitRelation.UNKNOWN, {clip.relation for clip in clips})

    def test_no_packaged_clip_comes_from_a_training_group(self) -> None:
        """Training data must not appear in the diagnostic set at all."""
        record = self._splits()
        offenders = [
            clip.directory for clip in list_example_clips(record)
            if clip.relation is SplitRelation.TRAIN
        ]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
