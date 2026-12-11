"""Run the delivered evaluation code, unmodified, on folders. A subprocess script.

Underscore-prefixed so ``unittest`` discovery ignores it. Started by
``test_metrics_equivalence.py`` as::

    python -B _legacy_metrics_runner.py DELIVERY_DIR GT_DIR OUT.json N_PROBES PRED_DIR...

from a neutral working directory, with ``-B`` so that no bytecode is written
into the delivery folder, and with ``MPLBACKEND=Agg`` because the delivered
module imports ``matplotlib.pyplot``.

The delivered ``topology_metrics.py`` is imported, never run as a script: its
``__main__`` block writes to hard-coded paths. Only
``global_run_comparison(..., open_cycles=True)`` is called, which is the path
behind the packaged ``topology_metrics_open_cycles/metrics.json``. That
function picks the Branch.Cut branch from the folder *name*: a prediction
folder must be called ``neuron_structure_age`` to be read as a structure.
"""

import hashlib
import json
import pdb
import sys
from pathlib import Path

import numpy as np

PINS = {
    "topology_metrics.py": "31b126a942770d020a4bf5a2e6cc969ba47d9a844075847bafa606d3cfec2f67",
    "graph_handling.py": "fa97acf21af5f81bb1f77d4f4d8b40cb59fddf71914ce04b1c6156165c28ef70",
}


def _refuse_debugger(*args, **kwargs):
    raise RuntimeError("the delivered code reached pdb.set_trace()")


class _Encoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return super().default(obj)


def main(argv):
    delivery, gt_dir, out_path, n_probes = Path(argv[1]), argv[2], argv[3], int(argv[4])
    prediction_dirs = list(argv[5:])
    for name, expected in PINS.items():
        digest = hashlib.sha256((delivery / name).read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"{delivery / name} has SHA-256 {digest}, not the pinned {expected}")
    sys.path.insert(0, str(delivery))
    pdb.set_trace = _refuse_debugger

    import topology_metrics as tm  # noqa: E402

    metrics, probes = tm.global_run_comparison(gt_dir, prediction_dirs,
                                               n_probe_points=n_probes, open_cycles=True)
    with open(out_path, "w", encoding="utf-8") as stream:
        json.dump({"metrics": metrics, "probes": probes}, stream, cls=_Encoder)


if __name__ == "__main__":
    main(sys.argv)
