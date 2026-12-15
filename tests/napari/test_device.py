"""Which device a dock uses and why: the probe, the measured builds, the three requests, the diagnostics.

Pure: PyTorch is replaced by a stand-in, so the cases a real machine cannot
produce on demand (a card the build cannot drive, a wrong result) are covered.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from branch_napari import _device
from branch_napari._device import (
    AUTO,
    CPU,
    CUDA,
    DeviceProbe,
    MEASURED_BUILDS,
    choose_device,
    diagnostics,
    measured_build,
    probe_cuda,
)

MEASURED = ("2.13.0", "13.0")
UNMEASURED = ("2.10.0", "13.0")
GOOD = DeviceProbe(True, True, "", "Quadro RTX 5000", (7, 5))
ABSENT = DeviceProbe(False, False, "this PyTorch sees no NVIDIA card")
BROKEN = DeviceProbe(True, False, "this PyTorch build cannot compute on the card (RuntimeError: CUDA error: "
                                  "no kernel image is available for execution on the device)")


class _Tensor:
    def __init__(self, value):
        self.value = value

    def __add__(self, other):
        return _Tensor(self.value + other)

    def item(self):
        return self.value

    def sum(self):
        return self


def _torch(available=True, value=0.0, total=324.0, error=None):
    def zeros(*_, **__):
        if error is not None:
            raise error
        return _Tensor(value)

    cuda = SimpleNamespace(
        is_available=lambda: available,
        get_device_name=lambda index: "Test card",
        get_device_capability=lambda index: (12, 0),
        synchronize=lambda: None,
    )
    functional = SimpleNamespace(conv2d=lambda image, kernel: _Tensor(total))
    return SimpleNamespace(cuda=cuda, zeros=zeros, ones=lambda *_, **__: _Tensor(1.0),
                           nn=SimpleNamespace(functional=functional))


class ProbeTests(unittest.TestCase):
    def test_a_card_that_computes_is_usable(self) -> None:
        probe = probe_cuda(_torch())
        self.assertTrue(probe.available and probe.usable)
        self.assertEqual((probe.name, probe.capability, probe.reason), ("Test card", (12, 0), ""))

    def test_no_card_is_neither_available_nor_usable(self) -> None:
        probe = probe_cuda(_torch(available=False))
        self.assertFalse(probe.available or probe.usable)
        self.assertIn("no NVIDIA card", probe.reason)

    def test_a_card_the_build_cannot_drive_is_available_but_not_usable(self) -> None:
        """The Blackwell case with an old PyTorch: ``is_available()`` is true and the first operation fails."""
        error = RuntimeError("CUDA error: no kernel image is available for execution on the device\nmore lines")
        probe = probe_cuda(_torch(error=error))
        self.assertTrue(probe.available)
        self.assertFalse(probe.usable)
        self.assertIn("no kernel image", probe.reason)
        self.assertNotIn("more lines", probe.reason)
        self.assertEqual((probe.name, probe.capability), ("Test card", (12, 0)),
                         "the diagnostics still name the card that failed")

    def test_a_wrong_result_is_not_usable(self) -> None:
        self.assertFalse(probe_cuda(_torch(value=5.0)).usable)
        self.assertFalse(probe_cuda(_torch(total=0.0)).usable)

    def test_the_probe_never_raises(self) -> None:
        self.assertFalse(probe_cuda(SimpleNamespace()).usable)


class MeasuredBuildTests(unittest.TestCase):
    def test_the_three_measured_builds(self) -> None:
        self.assertEqual({(build.torch, build.cuda) for build in MEASURED_BUILDS},
                         {("2.5.1+cu121", "12.1"), ("2.14.1+cu130", "13.0"), ("2.13.0", "13.0")})
        self.assertIsNotNone(measured_build(MEASURED))

    def test_another_version_or_another_cuda_is_not_measured(self) -> None:
        for build in (UNMEASURED, ("2.13.0", "12.8"), ("2.5.1+cu124", "12.4"), ("2.13.0", None)):
            with self.subTest(build=build):
                self.assertIsNone(measured_build(build))


class ChoiceTests(unittest.TestCase):
    def test_automatic_takes_the_gpu_only_for_a_measured_build_that_computes(self) -> None:
        choice = choose_device(AUTO, GOOD, MEASURED)
        self.assertEqual((choice.device, choice.alert), (CUDA, False))
        self.assertIn("Quadro RTX 5000", choice.reason)

    def test_automatic_falls_back_to_cpu_with_the_reason(self) -> None:
        unmeasured = choose_device(AUTO, GOOD, UNMEASURED)
        self.assertEqual((unmeasured.device, unmeasured.alert), (CPU, True))
        self.assertIn("not a build BRANCH was measured with", unmeasured.reason)
        self.assertIn("Choose GPU to use it anyway", unmeasured.reason)
        broken = choose_device(AUTO, BROKEN, MEASURED)
        self.assertEqual((broken.device, broken.alert), (CPU, True))
        self.assertIn("no kernel image", broken.reason)

    def test_no_card_is_cpu_without_an_alert(self) -> None:
        choice = choose_device(AUTO, ABSENT, ("2.5.1", None))
        self.assertEqual((choice.device, choice.alert), (CPU, False))

    def test_a_forced_cpu_is_respected_on_a_machine_with_a_good_card(self) -> None:
        choice = choose_device(CPU, GOOD, MEASURED)
        self.assertEqual((choice.device, choice.alert, choice.reason), (CPU, False, "CPU, as chosen."))

    def test_an_explicit_gpu_is_used_when_it_computes_and_flagged_when_unmeasured(self) -> None:
        self.assertEqual(choose_device(CUDA, GOOD, MEASURED).alert, False)
        choice = choose_device(CUDA, GOOD, UNMEASURED)
        self.assertEqual((choice.device, choice.alert), (CUDA, True))
        self.assertIn("not a build BRANCH was measured with", choice.reason)

    def test_an_explicit_gpu_that_cannot_compute_is_refused_in_words(self) -> None:
        for probe in (BROKEN, ABSENT):
            choice = choose_device(CUDA, probe, MEASURED)
            self.assertIsNone(choice.device)
            self.assertTrue(choice.alert)
            self.assertIn("Choose CPU", choice.reason)

    def test_an_unknown_request_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            choose_device("mps", GOOD, MEASURED)


class DiagnosticsTests(unittest.TestCase):
    def test_it_names_versions_card_device_and_reason_and_no_personal_path(self) -> None:
        choice = choose_device(AUTO, BROKEN, MEASURED)
        with patch.object(_device, "_driver_version", return_value="581.95"):
            text = diagnostics(choice, BROKEN)
        for key in ("System:", "Python:", "BRANCH:", "napari:", "PyTorch:", "CUDA of the build:", "Measured build:",
                    "Reduced precision (TF32):", "GPU:", "GPU check: failed", "Device asked: auto",
                    "Device used: cpu", "Why: CPU:"):
            self.assertIn(key, text)
        self.assertIn("BRANCH does not change them", text)
        self.assertNotIn(str(Path.home()), text)

    def test_a_home_path_inside_a_reason_is_redacted(self) -> None:
        probe = DeviceProbe(True, False, f"cannot load {Path.home() / 'env' / 'lib' / 'cudnn.dll'}")
        with patch.object(_device, "_driver_version", return_value="unknown"):
            text = diagnostics(choose_device(AUTO, probe, MEASURED), probe)
        self.assertNotIn(str(Path.home()), text)
        self.assertIn("~", text)


if __name__ == "__main__":
    unittest.main()
