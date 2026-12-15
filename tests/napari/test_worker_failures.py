"""A failure inside a generator worker must reach the dock.

superqt's generator worker drops any ``RuntimeError`` raised by the generator:
no ``errored``, no ``finished``, and the dock stays "running" for ever. Measured
under Linux on 2026-12-14 with an out-of-memory error on the card. Every
PyTorch failure on a card is a ``RuntimeError``, so the plugin carries such
errors out in another class and gives the handlers the original back.
"""

from __future__ import annotations

import inspect
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtCore import QThreadPool
    from qtpy.QtWidgets import QApplication
    from superqt.utils import thread_worker
except Exception:  # optional plugin dependency
    QApplication = None

from branch_napari._worker import (
    SegTrackStageError,
    WorkerFailure,
    carrying_runtime_errors,
    worker_error,
)


def _steps(error=None, count=2):
    received = []
    for index in range(count):
        received.append((yield index))
    if error is not None:
        raise error
    return ("done", received)


def _drain(generator, send=None):
    """Run a generator to its end; return (yielded values, returned value)."""
    yielded = []
    try:
        value = next(generator)
        while True:
            yielded.append(value)
            value = generator.send(send)
    except StopIteration as completed:
        return yielded, completed.value


class CarryingTests(unittest.TestCase):
    def test_progress_sent_values_and_the_result_pass_through(self) -> None:
        carrying = carrying_runtime_errors(_steps)
        self.assertTrue(inspect.isgeneratorfunction(carrying), "still a generator worker for superqt")
        self.assertEqual(carrying.__name__, "_steps")
        self.assertEqual(_drain(carrying(), send="x"), ([0, 1], ("done", ["x", "x"])))

    def test_a_runtime_error_comes_out_in_a_class_superqt_delivers(self) -> None:
        for error in (RuntimeError("CUDA out of memory"), SegTrackStageError("SEG", RuntimeError("no kernel image"))):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(WorkerFailure) as raised:
                    _drain(carrying_runtime_errors(_steps)(error=error))
                failure = raised.exception
                self.assertNotIsInstance(failure, RuntimeError)
                self.assertIs(failure.cause, error)
                self.assertIs(failure.__cause__, error)
                self.assertIn(str(error), str(failure))
                self.assertIs(worker_error(failure), error, "the handler works with the original exception")

    def test_other_errors_are_left_alone(self) -> None:
        error = ValueError("bad frame range")
        with self.assertRaises(ValueError) as raised:
            _drain(carrying_runtime_errors(_steps)(error=error))
        self.assertIs(raised.exception, error)
        self.assertIs(worker_error(error), error)

    def test_a_plain_function_is_returned_as_it_is(self) -> None:
        def load():
            return 1

        self.assertIs(carrying_runtime_errors(load), load)

    def test_every_handler_of_a_generator_worker_unwraps_first(self) -> None:
        """The four inference workers and the model download are generators."""
        from branch_napari import _age_widget, _bud_widget, _qt, _seg_widget, _tot_widget

        handlers = (
            _seg_widget.SegInferenceWidget._on_errored,
            _bud_widget.BudInferenceWidget._on_errored,
            _age_widget.AgeInferenceWidget._on_errored,
            _tot_widget.TotInferenceWidget._on_errored,
            _qt.GetModelsDialog._on_error,
        )
        for handler in handlers:
            with self.subTest(handler=handler.__qualname__):
                self.assertIn("exc = worker_error(exc)", inspect.getsource(handler))

    def test_the_thread_worker_factory_wraps_generators(self) -> None:
        from branch_napari import _worker

        source = inspect.getsource(_worker.as_thread_worker)
        self.assertIn("thread_worker(carrying_runtime_errors(function)", source)


@unittest.skipUnless(QApplication is not None, "qtpy/Qt or superqt is not installed")
class RealWorkerTests(unittest.TestCase):
    """With superqt's own worker, the thing napari's ``thread_worker`` wraps."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _run(self, function, **kwargs):
        events = []
        worker = thread_worker(function, ignore_errors=True)(**kwargs)
        worker.yielded.connect(lambda value: events.append(("yielded", value)))
        worker.returned.connect(lambda value: events.append(("returned", value)))
        worker.errored.connect(lambda exc: events.append(("errored", exc)))
        worker.finished.connect(lambda: events.append(("finished", None)))
        worker.start()
        QThreadPool.globalInstance().waitForDone(10_000)
        self.app.processEvents()
        return events

    def test_a_runtime_error_reaches_errored_and_finished(self) -> None:
        error = RuntimeError("CUDA out of memory. Tried to allocate 32.00 MiB.")
        events = self._run(carrying_runtime_errors(_steps), error=error)
        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds, ["yielded", "yielded", "errored", "finished"])
        delivered = dict(events)["errored"]
        self.assertIsInstance(delivered, WorkerFailure)
        self.assertIs(worker_error(delivered), error)

    def test_a_success_is_unchanged(self) -> None:
        events = self._run(carrying_runtime_errors(_steps))
        self.assertEqual([kind for kind, _ in events], ["yielded", "yielded", "returned", "finished"])
        self.assertEqual(dict(events)["returned"][0], "done")

    def test_without_the_carrier_the_library_says_nothing(self) -> None:
        """Why the carrier exists. If a later superqt delivers the error itself, this test says so."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            events = self._run(_steps, error=RuntimeError("CUDA out of memory"))
        kinds = [kind for kind, _ in events]
        if "errored" in kinds:
            self.skipTest("this superqt delivers a generator's RuntimeError itself; the carrier is no longer needed")
        self.assertNotIn("finished", kinds, "the dock would wait for ever")


if __name__ == "__main__":
    unittest.main()
