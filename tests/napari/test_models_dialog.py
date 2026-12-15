"""The "Get models..." route of the docks: dialog, button, reload of every open dock.

Headless, and without network: the plan and the download are replaced by
stand-ins, and one run goes through a real worker thread.
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch.locations import MODEL_SNAPSHOT
from branch_napari import _core
from branch_napari._worker import CancellationToken, get_models_steps
from tests.napari.test_tot_widget import _superqt_worker

ALIASES = ("seg-default", "seg-soma-default", "bud-default", "age-default")


def _plan(folder: Path, **changes):
    values = dict(
        identity=MODEL_SNAPSHOT, root=folder, archive=folder / "downloads" / MODEL_SNAPSHOT.filename,
        partial=folder / "downloads" / (MODEL_SNAPSHOT.filename + ".partial"), archive_present=False,
        bytes_already_downloaded=0, bytes_to_download=MODEL_SNAPSHOT.byte_size, missing_aliases=ALIASES,
        bytes_to_install=2_360_000_000, free_bytes=50_000_000_000, enough_space=True, complete=False,
    )
    values.update(changes)
    values["bytes_needed"] = values["bytes_to_download"] + values["bytes_to_install"]
    return SimpleNamespace(**values)


class ModelListenerTests(unittest.TestCase):
    """Pure: every open dock hears that models were installed, and closed docks are forgotten."""

    def setUp(self) -> None:
        self._saved = list(_core._MODEL_LISTENERS)
        _core._MODEL_LISTENERS.clear()

    def tearDown(self) -> None:
        _core._MODEL_LISTENERS[:] = self._saved

    def test_live_listeners_are_called_and_dead_ones_dropped(self) -> None:
        class Dock:
            def __init__(self) -> None:
                self.calls = 0

            def reload(self) -> None:
                self.calls += 1

        first, second = Dock(), Dock()
        _core.register_models_listener(first.reload)
        _core.register_models_listener(second.reload)
        self.assertEqual(_core.notify_models_installed(), 2)
        del second
        self.assertEqual(_core.notify_models_installed(), 1)
        self.assertEqual(first.calls, 2)
        self.assertEqual(len(_core._MODEL_LISTENERS), 1)

    def test_a_dock_whose_qt_object_is_gone_does_not_stop_the_others(self) -> None:
        class Gone:
            def reload(self) -> None:
                raise RuntimeError("wrapped C/C++ object has been deleted")

        class Alive:
            called = False

            def reload(self) -> None:
                self.called = True

        gone, alive = Gone(), Alive()
        _core.register_models_listener(gone.reload)
        _core.register_models_listener(alive.reload)
        self.assertEqual(_core.notify_models_installed(), 1)
        self.assertTrue(alive.called)

    def test_sizes_are_shown_in_decimal_gigabytes(self) -> None:
        self.assertEqual(_core.format_gigabytes(2_367_193_461), "2.37 GB")


class GetModelsStepsTests(unittest.TestCase):
    """Pure: the step function reports progress and hands back the importer's results or its error."""

    def test_progress_is_yielded_and_the_results_returned(self) -> None:
        results = (SimpleNamespace(alias="seg-default", status="installed"),)

        def fake(progress=None, cancelled=None):
            progress(10, 100)
            time.sleep(0.05)
            progress(100, 100)
            return results

        with patch("branch.models.snapshot.get_models", fake):
            steps = get_models_steps(poll_seconds=0.01)
            seen = []
            try:
                while True:
                    seen.append(next(steps))
            except StopIteration as stop:
                returned = stop.value
        self.assertIs(returned, results)
        self.assertIn((10, 100), seen)

    def test_an_archive_is_installed_without_any_download(self) -> None:
        with patch("branch.models.snapshot.install_snapshot", return_value=("done",)) as install, \
                patch("branch.models.snapshot.get_models") as download:
            steps = get_models_steps(archive="models.zip", poll_seconds=0.01)
            with self.assertRaises(StopIteration) as stop:
                while True:
                    next(steps)
        self.assertEqual(stop.exception.value, ("done",))
        install.assert_called_once_with("models.zip")
        download.assert_not_called()

    def test_the_error_of_the_download_is_raised_not_swallowed(self) -> None:
        from branch.models.errors import FetchError

        def fake(progress=None, cancelled=None):
            raise FetchError("does not match the published checksums")

        with patch("branch.models.snapshot.get_models", fake):
            with self.assertRaisesRegex(FetchError, "published checksums"):
                list(get_models_steps(poll_seconds=0.01))


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class GetModelsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.folder = Path(self._directory.name)
        self._saved = list(_core._MODEL_LISTENERS)
        _core._MODEL_LISTENERS.clear()
        self.dialogs = []

    def tearDown(self) -> None:
        for dialog in self.dialogs:
            dialog.close()
            dialog.deleteLater()
        _core._MODEL_LISTENERS[:] = self._saved
        self._directory.cleanup()

    def _dialog(self, **changes):
        from branch_napari import _qt

        with patch("branch.models.snapshot.plan_snapshot", return_value=_plan(self.folder, **changes)):
            dialog = _qt.GetModelsDialog()
        self.dialogs.append(dialog)
        return dialog

    def test_it_says_what_who_how_much_and_where_before_anything_starts(self) -> None:
        dialog = self._dialog()
        # The folder is shown with invisible break points so that a long path wraps.
        text = (dialog._text.text() + dialog._space.text()).replace("\u200b", "")
        for fragment in (MODEL_SNAPSHOT.doi, MODEL_SNAPSHOT.record_url, "CC BY-NC 4.0", MODEL_SNAPSHOT.license_url,
                         "non-commercial", "2.37 GB", str(self.folder), "Free: 50.00 GB", "seg-soma-default"):
            self.assertIn(fragment, text)
        self.assertTrue(dialog._text.openExternalLinks())
        self.assertTrue(dialog._download.isEnabled())
        self.assertIn("2.37 GB", dialog._download.text())
        self.assertTrue(dialog._import.isEnabled())
        self.assertIsNone(dialog._worker, "opening the dialog must start nothing")
        self.assertFalse(dialog.installed)

    def test_too_little_space_disables_the_download_and_says_why(self) -> None:
        dialog = self._dialog(free_bytes=1_000_000, enough_space=False)
        self.assertFalse(dialog._download.isEnabled())
        self.assertIn("Not enough free space", dialog._space.text())

    def test_a_partial_download_and_a_present_archive_are_stated(self) -> None:
        dialog = self._dialog(bytes_already_downloaded=1_000_000_000, bytes_to_download=1_367_193_461)
        self.assertIn("Already received: 1.00 GB", dialog._space.text())
        self.assertIn("1.37 GB", dialog._download.text())
        dialog = self._dialog(archive_present=True, bytes_to_download=0)
        self.assertIn("already downloaded", dialog._space.text())
        self.assertEqual(dialog._download.text(), "Install from the downloaded archive")

    def test_when_everything_is_installed_there_is_nothing_to_start(self) -> None:
        dialog = self._dialog(complete=True, missing_aliases=(), bytes_to_download=0, bytes_to_install=0)
        self.assertIn("All four models are installed", dialog._space.text())
        self.assertFalse(dialog._download.isEnabled())
        self.assertFalse(dialog._import.isEnabled())

    def test_a_finished_install_is_reported_and_every_open_dock_is_told(self) -> None:
        class Dock:
            reloaded = 0

            def reload(self) -> None:
                self.reloaded += 1

        dock = Dock()
        _core.register_models_listener(dock.reload)
        dialog = self._dialog()
        dialog._on_returned(tuple(SimpleNamespace(alias=alias, status="installed") for alias in ALIASES))
        self.assertTrue(dialog.installed)
        self.assertEqual(dock.reloaded, 1)
        self.assertIn("Installed and verified", dialog._status.text())
        self.assertIn("age-default", dialog._status.text())

    def test_a_failure_is_shown_in_words_and_nothing_is_marked_installed(self) -> None:
        from branch.models.errors import FetchError

        dialog = self._dialog()
        dialog._on_error(FetchError("The download stopped (OSError) and 5 retries did not complete it. "
                                    "What was received is kept: starting the download again resumes it."))
        self.assertFalse(dialog.installed)
        self.assertIn("Not installed", dialog._status.text())
        self.assertIn("starting the download again resumes it", dialog._status.text())
        self.assertNotIn("Traceback", dialog._status.text())

    def test_progress_moves_the_bar_and_names_the_step(self) -> None:
        dialog = self._dialog()
        dialog._on_progress((1_183_596_730, 2_367_193_461))
        self.assertEqual(dialog._progress.value(), 499)
        self.assertIn("1.18 GB of 2.37 GB", dialog._status.text())
        dialog._on_progress((2_367_193_461, 2_367_193_461))
        self.assertIn("Verifying", dialog._status.text())

    def test_a_download_runs_in_a_worker_and_can_be_stopped(self) -> None:
        stopped = {}

        def fake(progress=None, cancelled=None):
            for step in range(200):
                if cancelled():
                    stopped["at"] = step
                    from branch.models.snapshot import SnapshotDownloadCancelled

                    raise SnapshotDownloadCancelled("The download was stopped; what was received is kept.")
                progress(step, 200)
                time.sleep(0.01)
            return ()

        dialog = self._dialog()
        with patch("branch_napari._worker.as_thread_worker", _superqt_worker), \
                patch("branch.models.snapshot.get_models", fake), \
                patch("branch.models.snapshot.plan_snapshot", return_value=_plan(self.folder)):
            dialog._on_download()
            self.assertIsNotNone(dialog._worker)
            self.assertFalse(dialog._close.isEnabled(), "the dialog cannot be closed while a download runs")
            deadline = time.time() + 5
            while dialog._progress.value() == 0 and time.time() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            dialog._on_stop()
            deadline = time.time() + 5
            while dialog._worker is not None and time.time() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
        self.assertIsNone(dialog._worker)
        self.assertIn("at", stopped)
        self.assertFalse(dialog.installed)
        self.assertIn("what was received is kept", dialog._status.text())
        self.assertTrue(dialog._close.isEnabled())

    def test_the_downloaded_archive_can_be_deleted_separately_from_the_models(self) -> None:
        archive = self.folder / "downloads" / MODEL_SNAPSHOT.filename
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"archive")
        done = dict(complete=True, missing_aliases=(), bytes_to_download=0, bytes_to_install=0, archive_present=True)
        dialog = self._dialog(**done)
        self.assertFalse(dialog._remove.isHidden())
        with patch("branch.models.snapshot.plan_snapshot", return_value=_plan(self.folder, **done)):
            dialog._on_remove()
        self.assertFalse(archive.exists())
        self.assertTrue(dialog._remove.isHidden())
        self.assertIn("installed models are unchanged", dialog._status.text())

    def test_the_dock_button_is_hidden_until_a_model_is_missing(self) -> None:
        from qtpy.QtWidgets import QWidget

        from branch_napari import _qt
        from branch_napari._worker import GET_MODELS_BUTTON_TEXT

        parent = QWidget()
        button = _qt.get_models_button(parent)
        self.assertEqual(button.text(), GET_MODELS_BUTTON_TEXT)
        self.assertTrue(button.isHidden())
        self.assertIn("2.4 GB", button.toolTip())
        parent.deleteLater()


if __name__ == "__main__":
    unittest.main()
