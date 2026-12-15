"""First-use behaviour of the docks: results folder, saved trajectories, no example data.

The pure parts need no Qt; the dock parts run headless.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch_napari import _core
from branch_napari._worker import (
    SEG_TRACK_TABLES_FOLDER,
    SEG_TRACK_TABLES_MANIFEST,
    save_track_tables,
)
from tests.napari.test_widgets import _Viewer

TIPS = np.array([[1, 0, 2.0, 3.0], [1, 1, 2.5, 3.5], [2, 1, 7.0, 8.0]], dtype=np.float64)
BASES = np.array([[5, 0, 4.0, 4.0]], dtype=np.float64)


def _track_result(frame_indices=None):
    tables = {"tip": TIPS, "basis": BASES}
    return SimpleNamespace(track_table=lambda kind: tables[kind],
                           metadata=SimpleNamespace(frame_indices=frame_indices))


class ResultsFolderTests(unittest.TestCase):
    """Pure: the folder chosen in a dock is used by every dock and must be writable."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name).resolve()
        self.addCleanup(self._directory.cleanup)
        self.addCleanup(_core.set_results_folder, None)

    def test_the_default_follows_the_configured_output_root(self) -> None:
        with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(self.root / "configured")}):
            folder = _core.default_output_root("seg", "movie")
        self.assertEqual(folder, self.root / "configured" / "napari" / "seg" / "movie")
        self.assertTrue(folder.is_dir())
        self.assertIsNone(_core.results_folder())

    def test_a_chosen_folder_wins_for_every_dock_until_it_is_reset(self) -> None:
        chosen = self.root / "my results é"
        self.assertEqual(_core.set_results_folder(chosen), chosen)
        with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(self.root / "configured")}):
            for module in ("seg", "bud", "age", "tot"):
                self.assertEqual(_core.default_output_root(module, "movie"), chosen / "napari" / module / "movie")
            _core.set_results_folder(None)
            self.assertEqual(_core.default_output_root("seg", "movie"),
                             self.root / "configured" / "napari" / "seg" / "movie")

    def test_a_folder_that_cannot_be_written_to_is_refused_in_words_and_not_adopted(self) -> None:
        blocker = self.root / "a file, not a folder"
        blocker.write_bytes(b"")
        with self.assertRaisesRegex(OSError, "The results folder cannot be written to"):
            _core.set_results_folder(blocker / "inside")
        self.assertIsNone(_core.results_folder())

    def test_the_write_test_leaves_nothing_behind(self) -> None:
        folder = _core.check_writable_folder(self.root / "probe")
        self.assertEqual(list(folder.iterdir()), [])


class SaveTrackTablesTests(unittest.TestCase):
    """Pure: the trajectories of a SEG + TRACK run, with the frame numbers of the movie."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)

    def test_two_tables_and_a_manifest_that_states_the_units(self) -> None:
        from branch.track import read_track_table

        written = save_track_tables(track_result=_track_result(), output_directory=self.root / "run" / "track",
                                    frame_offset=10)
        self.assertEqual(sorted(path.name for path in written.iterdir()),
                         ["basis_trajectories.npz", "tip_trajectories.npz", SEG_TRACK_TABLES_MANIFEST])
        tips = read_track_table(written / "tip_trajectories.npz")
        np.testing.assert_array_equal(tips[:, 1], [10, 11, 11])   # frames of the movie, not of the run
        np.testing.assert_array_equal(tips[:, [0, 2, 3]], TIPS[:, [0, 2, 3]])
        manifest = json.loads((written / SEG_TRACK_TABLES_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["tables"]["tip"]["rows"], 3)
        self.assertEqual(manifest["tables"]["basis"]["rows"], 1)
        self.assertEqual(manifest["columns"], ["track_id", "frame", "row", "column"])
        self.assertIn("not calibrated", manifest["units"])
        self.assertEqual(len(manifest["tables"]["tip"]["sha256"]), 64)

    def test_frame_indices_of_the_result_take_precedence(self) -> None:
        from branch.track import read_track_table

        written = save_track_tables(track_result=_track_result(frame_indices=[40, 42]),
                                    output_directory=self.root / "track", frame_offset=10)
        np.testing.assert_array_equal(read_track_table(written / "tip_trajectories.npz")[:, 1], [40, 42, 42])

    def test_an_existing_folder_is_never_overwritten(self) -> None:
        target = self.root / "track"
        save_track_tables(track_result=_track_result(), output_directory=target)
        with self.assertRaisesRegex(ValueError, "already exists"):
            save_track_tables(track_result=_track_result(), output_directory=target)


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class DockFirstUseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._age_widget import AgeInferenceWidget
        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget
        from branch_napari._tot_widget import TotInferenceWidget

        self.classes = {"SEG": SegInferenceWidget, "BUD": BudInferenceWidget,
                        "AGE": AgeInferenceWidget, "TOT": TotInferenceWidget}
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name).resolve()
        self.widgets = []
        self.addCleanup(self._directory.cleanup)
        self.addCleanup(_core.set_results_folder, None)

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
            widget.deleteLater()

    def _dock(self, module: str):
        widget = self.classes[module](_Viewer(), autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def test_every_dock_offers_the_folder_choice_under_advanced_and_refuses_a_bad_one(self) -> None:
        from branch_napari import _qt

        blocker = self.root / "file"
        blocker.write_bytes(b"")
        for module in self.classes:
            with self.subTest(module=module):
                widget = self._dock(module)
                self.assertEqual(widget._change_output.text(), "Change results folder...")
                self.assertTrue(widget._advanced.content.isAncestorOf(widget._change_output))
                with patch.object(_qt, "pick_directory", return_value=str(blocker / "inside")):
                    widget._on_change_output()
                self.assertIn("cannot be written to", widget._errors._text.toPlainText())
                self.assertIsNone(_core.results_folder())
                chosen = self.root / f"results {module}"
                with patch.object(_qt, "pick_directory", return_value=str(chosen)):
                    widget._on_change_output()
                self.assertEqual(_core.results_folder(), chosen)
                _core.set_results_folder(None)

    def test_open_results_appears_with_the_saved_line_and_leaves_with_it(self) -> None:
        from branch_napari import _qt

        for module in self.classes:
            with self.subTest(module=module):
                widget = self._dock(module)
                button = widget._open_results
                self.assertTrue(button.isHidden())
                saved = self.root / module / "run"
                widget._on_save_returned(saved, widget._run_id, True)
                self.assertFalse(button.isHidden())
                self.assertEqual(button.folder(), str(saved))
                with patch.object(_qt, "open_folder") as opened:
                    button.click()
                opened.assert_called_once_with(str(saved))
                _qt.set_line(widget._saved_note, None)   # a new run clears the saved line
                self.assertTrue(button.isHidden())
                self.assertIsNone(button.folder())

    def test_seg_saves_the_trajectories_beside_the_run_whichever_ends_first(self) -> None:
        widget = self._dock("SEG")
        # SEG files saved first, TRACK ends afterwards.
        first = self.root / "first run"
        first.mkdir()
        widget._on_save_returned(first, widget._run_id, True)
        self.assertFalse((first / SEG_TRACK_TABLES_FOLDER).exists())
        widget._track_result = _track_result()
        widget._save_track_tables()
        self.assertTrue((first / SEG_TRACK_TABLES_FOLDER / "tip_trajectories.npz").is_file())
        self.assertIn("pixels and frames, not calibrated", widget._saved_note.text())
        # A copy saved by hand after TRACK gets them at once, and a second call writes nothing twice.
        second = self.root / "second copy"
        second.mkdir()
        widget._on_save_returned(second, widget._run_id, False)
        self.assertTrue((second / SEG_TRACK_TABLES_FOLDER / "basis_trajectories.npz").is_file())
        widget._save_track_tables()
        self.assertEqual(widget._errors._text.toPlainText(), "")

    def test_trajectories_of_an_older_run_are_never_written_into_a_newer_folder(self) -> None:
        widget = self._dock("SEG")
        folder = self.root / "run"
        folder.mkdir()
        widget._on_save_returned(folder, widget._run_id, True)
        widget._run_id += 1                      # a new run started
        widget._track_result = _track_result()
        widget._save_track_tables()
        self.assertFalse((folder / SEG_TRACK_TABLES_FOLDER).exists())

    def test_no_example_data_is_a_plain_invitation_not_an_error(self) -> None:
        missing = SimpleNamespace(available=False, reason="Dataset 'new_branch_validation' was not found at ~/BRANCH")
        for module, target in (("SEG", "branch_napari._seg_widget.resolve_example"),
                               ("BUD", "branch_napari._bud_widget.resolve_example"),
                               ("AGE", "branch_napari._age_widget.resolve_age_example"),
                               ("TOT", "branch_napari._tot_widget.resolve_tot_example")):
            with self.subTest(module=module):
                widget = self._dock(module)
                with patch(target, return_value=missing):
                    widget._load_default_example()
                status = widget._controls._status.text()
                # Either the invitation to browse or the dock's own "Load a ... movie" line.
                self.assertTrue(status.startswith(("Choose a movie with Browse", "Load a grayscale")), status)
                for word in ("unavailable", "not found", "Dataset"):
                    self.assertNotIn(word, status)
                self.assertTrue(widget._errors.isHidden())


if __name__ == "__main__":
    unittest.main()
