"""Which device a dock runs on, and why. No Qt here.

``torch.cuda.is_available()`` says that a driver answers, not that this PyTorch
build can compute on this card: on a card the build has no code for it is true
and the first real operation fails. So the docks ask this module, which

* **probes** the card with a real computation (a tensor operation and a
  convolution, synchronized), once per process;
* knows the PyTorch builds BRANCH was **measured** with;
* resolves the person's choice (``auto``, ``cpu`` or ``cuda``) into the device
  that will be used and a sentence that explains it;
* writes a **diagnostics** text that can be pasted into a message.

Rule for ``auto`` (owner decision, 2026-12-14): the GPU when the card passes the
probe *and* the build is a measured one; otherwise the CPU, with the reason.
An explicit ``cuda`` is honoured whenever the probe passes, and refused in
words when it does not. Nothing here installs anything or changes a precision
setting.
"""

from __future__ import annotations

from dataclasses import dataclass
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

AUTO, CPU, CUDA = "auto", "cpu", "cuda"
CHOICES = (AUTO, CPU, CUDA)

#: Where PyTorch publishes its builds for NVIDIA cards. On Windows the build of
#: the package index computes on the processor only, and a package cannot point
#: pip at another site: the person has to name it.
CARD_INDEX = "https://download.pytorch.org/whl/cu130"
#: The install line for a computer with an NVIDIA card, Windows or Linux
#: (packaging/pypi/README.md gives it; a test keeps the two in step).
CARD_INSTALL_LINE = f'python -m pip install "branch-method[napari]" --extra-index-url {CARD_INDEX}'
#: The line that replaces a processor-only PyTorch in an environment where BRANCH
#: is already installed. The build is named exactly: pip would otherwise find its
#: requirement satisfied by the build that is there.
CARD_REPAIR_LINE = (
    f'python -m pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --extra-index-url {CARD_INDEX}'
)


@dataclass(frozen=True)
class MeasuredBuild:
    """A PyTorch build whose BRANCH outputs were compared with the reference."""

    torch: str
    cuda: Optional[str]
    source: str
    measured_on: str


#: Versioned with the code. A build is added here only after its outputs were
#: compared with the reference (docs/BRANCH_REFERENCE.md).
MEASURED_BUILDS: Tuple[MeasuredBuild, ...] = (
    MeasuredBuild("2.5.1+cu121", "12.1", "PyPI wheel, the reference build",
                  "Quadro RTX 5000 (Windows)"),
    MeasuredBuild("2.14.1+cu130", "13.0", "PyPI wheel",
                  "Quadro RTX 5000 (Windows), RTX PRO 6000 Blackwell (Linux)"),
    MeasuredBuild("2.13.0", "13.0", "conda-forge",
                  "Quadro RTX 5000 (Windows), RTX PRO 6000 Blackwell (Linux)"),
)


@dataclass(frozen=True)
class DeviceProbe:
    """The outcome of really computing on the card."""

    available: bool          # a driver answers
    usable: bool             # the computation returned the right value
    reason: str              # in words, when not usable
    name: str = ""
    capability: Tuple[int, ...] = ()
    seconds: float = 0.0
    #: An NVIDIA card that the driver reports while the installed PyTorch is a
    #: processor-only build, so that the person can be told how to use it.
    card_seen: str = ""


@dataclass(frozen=True)
class DeviceChoice:
    """What a dock should use, for a given request."""

    requested: str
    device: Optional[str]    # "cpu", "cuda", or None when an explicit request cannot be met
    reason: str
    measured: bool
    alert: bool              # worth showing in the dock's default view
    command: str = ""        # a line for the person to type, when the reason gives one


def torch_build() -> Tuple[str, Optional[str]]:
    """``(version, CUDA version of the build)``; the second is ``None`` for a CPU build."""
    import torch

    return str(torch.__version__), (str(torch.version.cuda) if torch.version.cuda else None)


def measured_build(build: Optional[Tuple[str, Optional[str]]] = None) -> Optional[MeasuredBuild]:
    version, cuda = build if build is not None else torch_build()
    for candidate in MEASURED_BUILDS:
        if candidate.torch == version and candidate.cuda == cuda:
            return candidate
    return None


def _query_nvidia_smi(field: str) -> str:
    """One field of the first card, as the NVIDIA driver's own tool reports it; empty when there is none."""
    import subprocess

    try:
        done = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:  # no driver, no tool, no answer
        return ""
    lines = done.stdout.strip().splitlines() if done.returncode == 0 else []
    return lines[0].strip() if lines else ""


def card_seen_by_driver() -> str:
    """The name of an NVIDIA card the driver reports, whatever PyTorch build is installed."""
    return _query_nvidia_smi("name")


def _installed_by() -> str:
    """``"checkout"``, ``"conda"`` or ``"pip"``: how BRANCH came into this environment."""
    from branch.locations import checkout_root

    if checkout_root() is not None:
        return "checkout"
    try:
        from importlib import metadata

        installer = (metadata.distribution("branch-method").read_text("INSTALLER") or "").strip().lower()
    except Exception:
        installer = ""
    return "conda" if installer == "conda" else "pip"


def install_command() -> str:
    """The line that puts a PyTorch for the card into this environment; empty where no single line does."""
    return CARD_REPAIR_LINE if _installed_by() == "pip" else ""


def install_hint() -> str:
    """How to get a PyTorch that computes on the card, for the way BRANCH was installed here."""
    how = _installed_by()
    if how == "checkout":
        return "The Install section of the README gives the line that installs the PyTorch build for your card."
    if how == "conda":
        return ("To use the card, create the environment again with 'pytorch=*=cuda*' added to the "
                "conda create line.")
    return f"To use the card, close napari and type: {CARD_REPAIR_LINE}"


def probe_cuda(torch_module: Any = None) -> DeviceProbe:
    """Compute on the first CUDA device and say whether the result is right. Never raises."""
    started = time.time()
    name, capability = "", ()
    try:
        torch = torch_module
        if torch is None:
            import torch  # type: ignore[no-redef]
        if not torch.cuda.is_available():
            # A processor-only build cannot see a card that is there: ask the driver.
            version = getattr(torch, "version", None)
            processor_only = version is not None and getattr(version, "cuda", None) is None
            seen = card_seen_by_driver() if processor_only else ""
            return DeviceProbe(False, False, "this PyTorch sees no NVIDIA card", seconds=time.time() - started,
                               card_seen=seen)
        name = str(torch.cuda.get_device_name(0))
        capability = tuple(int(part) for part in torch.cuda.get_device_capability(0))
        value = float((torch.zeros(1, device="cuda") + 1).item())
        image = torch.ones(1, 1, 8, 8, device="cuda")
        kernel = torch.ones(1, 1, 3, 3, device="cuda")
        total = float(torch.nn.functional.conv2d(image, kernel).sum().item())
        torch.cuda.synchronize()
        if value != 1.0 or total != 324.0:  # 36 output pixels, each the sum of nine ones
            return DeviceProbe(True, False, f"{name} returned a wrong value in a test computation",
                               name, capability, time.time() - started)
        return DeviceProbe(True, True, "", name, capability, time.time() - started)
    except Exception as exc:  # the card, the driver or the build: reported, never raised
        detail = f"{type(exc).__name__}: {exc}".splitlines()[0][:200]
        return DeviceProbe(True, False, f"this PyTorch build cannot compute on the card ({detail})",
                           name, capability, time.time() - started)


_PROBE: Optional[DeviceProbe] = None


def cached_probe(refresh: bool = False) -> DeviceProbe:
    """The probe of this process: computed once, since the card and the build do not change."""
    global _PROBE
    if _PROBE is None or refresh:
        _PROBE = probe_cuda()
    return _PROBE


def probe_if_known() -> Optional[DeviceProbe]:
    """The cached probe, or ``None`` while it has not run yet (it takes a second or two)."""
    return _PROBE


def choose_device(
    requested: str,
    probe: DeviceProbe,
    build: Optional[Tuple[str, Optional[str]]] = None,
) -> DeviceChoice:
    """Resolve a request into the device to use and the sentence that explains it."""
    if requested not in CHOICES:
        raise ValueError(f"device request must be one of {CHOICES}, got {requested!r}")
    version, cuda = build if build is not None else torch_build()
    measured = measured_build((version, cuda)) is not None
    label = f"PyTorch {version}" + (f" (CUDA {cuda})" if cuda else " (CPU build)")
    if requested == CPU:
        return DeviceChoice(requested, CPU, "CPU, as chosen.", measured, False)
    if requested == CUDA:
        if not probe.usable:
            return DeviceChoice(requested, None, f"The GPU cannot be used: {probe.reason}. Choose CPU.", measured, True)
        if not measured:
            return DeviceChoice(
                requested, CUDA,
                f"GPU ({probe.name}), as chosen. {label} is not a build BRANCH was measured with.",
                measured, True,
            )
        return DeviceChoice(requested, CUDA, f"GPU ({probe.name}), as chosen.", measured, False)
    # automatic
    if not probe.available:
        if probe.card_seen and cuda is None:
            return DeviceChoice(
                requested, CPU,
                f"CPU: an NVIDIA card ({probe.card_seen}) is present, but the installed PyTorch computes on the "
                f"processor only. {install_hint()}",
                measured, True, install_command(),
            )
        return DeviceChoice(requested, CPU, "CPU: this PyTorch sees no NVIDIA card.", measured, False)
    if not probe.usable:
        return DeviceChoice(requested, CPU, f"CPU: {probe.reason}.", measured, True)
    if not measured:
        return DeviceChoice(
            requested, CPU,
            f"CPU: the card ({probe.name}) computes, but {label} is not a build BRANCH was measured with. "
            "Choose GPU to use it anyway.",
            measured, True,
        )
    return DeviceChoice(requested, CUDA, f"GPU ({probe.name}).", measured, False)


def _driver_version() -> str:
    return _query_nvidia_smi("driver_version") or "unknown"


def _version(name: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def diagnostics(choice: Optional[DeviceChoice] = None, probe: Optional[DeviceProbe] = None) -> str:
    """A text for a message to the maintainers: versions, card, device used and why. No personal path."""
    lines: Dict[str, str] = {
        "System": f"{platform.system()} {platform.release()}, {platform.machine()}",
        "Python": sys.version.split()[0],
        "BRANCH": _version("branch-method"),
        "napari": _version("napari"),
    }
    try:
        import qtpy

        lines["Qt"] = f"{qtpy.API_NAME} {qtpy.PYQT_VERSION or qtpy.PYSIDE_VERSION}, Qt {qtpy.QT_VERSION}"
    except Exception:
        lines["Qt"] = "not available"
    try:
        import torch
        import torchvision

        version, cuda = torch_build()
        lines["PyTorch"] = f"{version}, torchvision {torchvision.__version__}"
        lines["CUDA of the build"] = cuda or "none (CPU build)"
        lines["cuDNN"] = str(torch.backends.cudnn.version()) if cuda else "none"
        build = measured_build((version, cuda))
        lines["Measured build"] = f"yes ({build.source}; {build.measured_on})" if build else "no"
        lines["Reduced precision (TF32)"] = (
            f"convolutions {'allowed' if torch.backends.cudnn.allow_tf32 else 'off'}, "
            f"matrix products {'allowed' if torch.backends.cuda.matmul.allow_tf32 else 'off'} "
            "(PyTorch's own settings; BRANCH does not change them)"
        )
    except Exception as exc:
        lines["PyTorch"] = f"import failed: {type(exc).__name__}"
    probe = probe if probe is not None else probe_if_known()
    if probe is None:
        lines["GPU"] = "not checked yet"
    elif not probe.available:
        lines["GPU"] = "none seen by PyTorch"
        if probe.card_seen:
            lines["Card reported by the driver"] = f"{probe.card_seen}, driver {_driver_version()}"
    else:
        capability = ".".join(str(part) for part in probe.capability) or "unknown"
        lines["GPU"] = f"{probe.name or 'unnamed'}, compute capability {capability}, driver {_driver_version()}"
        lines["GPU check"] = "computes" if probe.usable else f"failed: {probe.reason}"
    if choice is not None:
        lines["Device asked"] = choice.requested
        lines["Device used"] = choice.device or "none"
        lines["Why"] = choice.reason
    text = "\n".join(f"{key}: {value}" for key, value in lines.items())
    home = str(Path.home())
    return text.replace(home, "~").replace(home.replace("\\", "/"), "~")


__all__ = [
    "AUTO", "CARD_INDEX", "CARD_INSTALL_LINE", "CARD_REPAIR_LINE", "CHOICES", "CPU", "CUDA", "DeviceChoice",
    "DeviceProbe", "MEASURED_BUILDS", "MeasuredBuild", "cached_probe", "card_seen_by_driver", "choose_device",
    "diagnostics", "install_command", "install_hint", "measured_build", "probe_cuda", "probe_if_known", "torch_build",
]
