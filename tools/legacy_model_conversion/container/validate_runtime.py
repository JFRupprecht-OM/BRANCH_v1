"""Checkpoint-free validation of the locked conversion image runtime."""

from __future__ import annotations

import importlib
import importlib.metadata
import json

import torch


EXPECTED_VERSIONS = {
    "filelock": "3.16.1",
    "fsspec": "2024.10.0",
    "imageio": "2.37.4",
    "Jinja2": "3.1.4",
    "lazy_loader": "0.5",
    "MarkupSafe": "3.0.2",
    "mpmath": "1.3.0",
    "networkx": "3.4.2",
    "numpy": "1.26.4",
    "packaging": "26.0",
    "pillow": "11.0.0",
    "safetensors": "0.8.0",
    "scikit-image": "0.22.0",
    "scipy": "1.11.4",
    "sympy": "1.13.1",
    "tifffile": "2024.9.20",
    "torch": "2.5.1+cpu",
    "torchvision": "0.20.1+cpu",
    "typing_extensions": "4.12.2",
}

REQUIRED_IMPORTS = (
    "branch.seg.models",
    "branch.seg.portable",
    "branch.bud.historical",
    "branch.age.portable",
    "tools.legacy_model_conversion.worker",
)


def main() -> int:
    actual = {
        name: importlib.metadata.version(name)
        for name in EXPECTED_VERSIONS
    }
    if actual != EXPECTED_VERSIONS:
        raise RuntimeError(
            f"Conversion image dependency mismatch: {actual!r}"
        )
    imported = []
    for module_name in REQUIRED_IMPORTS:
        importlib.import_module(module_name)
        imported.append(module_name)
    if torch.cuda.is_available():
        raise RuntimeError("Conversion image must use CPU-only PyTorch")
    print(
        json.dumps(
            {
                "cuda_available": False,
                "imports": imported,
                "packages": actual,
                "state": "passed",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
