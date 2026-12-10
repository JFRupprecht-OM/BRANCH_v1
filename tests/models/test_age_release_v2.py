"""Release record V2 of age-default (schema branch.age-model-promotion/v2) and its registry entry.

V2 promotes the historical runtime historical_train_bn_b1_v1 of the unchanged weights as the
default runtime of age-default (owner decision of 2026-10-28). The July record V1 stays as
history. These tests read the live registry and records; they import nothing from branch.age.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from branch.models import promotion as promotion_module
from branch.models.errors import RegistryError
from branch.models.promotion import load_promotion_record
from branch.models.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
RELEASES = ROOT / "config" / "model_releases"
V1_NAME = "mep_20260727_age_weighted_resnet50_v1.json"
V2_NAME = "mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json"
V1_SHA256 = "0d0c5972695d5272de3d6984a913ff879d29e2cbdcae81791fdac7c272a2b874"
V2_SHA256 = "784f9d64b02a2236c2d56a37575f996191a99e1752fe113e372fe5231dcdbfb1"
NEW_ENTRY_VALUES = {
    "allowed_use": (
        "canonical AGE inference from a verified local cache with the promoted historical runtime "
        "historical_train_bn_b1_v1 (forward age only; reproduces the stored historical outputs at "
        "class R, not bitwise); the superseded safe eval-mode minimal-cover runtime stays selectable "
        "explicitly to reproduce earlier outputs; remote publication remains owner-blocked"
    ),
    "release_authorization_id": "owner-age-historical-runtime-promotion-20261028-v1",
    "release_record": f"model_releases/{V2_NAME}",
    "release_record_sha256": V2_SHA256,
    "validation_run_manifest_id": "20261028t091339z_d34-age-rt_01",
}
# SHA-256 of json.dumps(entry, sort_keys=True) of the three other registry entries at a3421039.
OTHER_ENTRY_SHA256 = {
    "seg-default": "7aeb7afc8d3d0ec62a927296182b72cef02c0adf56d5ac2319c1ab19ce9dbcda",
    "seg-soma-default": "1b539a96ab177d9a718b9c867595960104dff05d9bae02c286042a6f19ecaa49",
    "bud-default": "741da58d7ad17ef9b5ab1976feac7d86b448f5db690fd51db75360bc9672cc08",
}
# Free-text leaves of V2: every other leaf is locked by the v2 validator.
FREE_TEXT_PATHS = {
    ("authorization", "principal"),
    ("authorization", "evidence"),
    ("historical_reference_validation", "conclusion"),
}
FREE_TEXT_BLOCKS = {("inference_contract", "value_sources"), ("known_limits",)}
FREE_TEXT_LISTS = {("publication", "missing_requirements"), ("remaining_risks",)}


def _canonical(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


def _v2() -> dict:
    return json.loads((RELEASES / V2_NAME).read_text(encoding="utf-8"))


def _entry():
    return load_registry().get("age-default")


def _get(record, path):
    value = record
    for key in path:
        value = value[key]
    return value


def _set(record, path, value):
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


def _is_free(path) -> bool:
    if tuple(path) in FREE_TEXT_PATHS:
        return True
    if any(tuple(path[: len(block)]) == block and len(path) > len(block) for block in FREE_TEXT_BLOCKS):
        return True
    return any(tuple(path[: len(block)]) == block for block in FREE_TEXT_LISTS)


def _locked_leaves(value, path=()):
    """Every (path, value) of a scalar leaf or list that the validator locks."""
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _locked_leaves(value[key], path + (key,))
        return
    if _is_free(path):
        return
    if isinstance(value, list):
        yield path, value
        for index, item in enumerate(value):
            if not isinstance(item, (dict, list)):
                yield path + (index,), item
        return
    yield path, value


def _mutations(value):
    if isinstance(value, bool):
        return [not value, int(value)]
    if isinstance(value, int):
        return [value + 1, float(value)]
    if isinstance(value, float):
        return [math.nextafter(value, math.inf)]
    if isinstance(value, str):
        return [value + "x"]
    if value is None:
        return ["x"]
    if isinstance(value, list):
        added = value + [value[-1] if value else "x"]
        return [added] + ([value[:-1]] if value else [])
    raise AssertionError(f"unexpected leaf {value!r}")


class AgeReleaseV2Tests(unittest.TestCase):
    def assertRejected(self, record, entry=None, message=""):
        with self.assertRaises(RegistryError, msg=message):
            promotion_module._validate_record(record, _entry() if entry is None else entry)

    def test_live_age_default_entry_points_to_v2_and_keeps_the_artifact(self) -> None:
        entry = _entry()
        for field, value in NEW_ENTRY_VALUES.items():
            self.assertEqual(getattr(entry, field), value, field)
        self.assertEqual(hashlib.sha256((RELEASES / V2_NAME).read_bytes()).hexdigest(), V2_SHA256)
        self.assertEqual(entry.artifact_id, "mep_20260727_age_weighted_resnet50_v1")
        self.assertEqual(entry.artifact_version, "1.0.0")
        self.assertEqual((entry.module, entry.role), ("branch.age", "age_estimation"))
        self.assertEqual(entry.architecture_profile, "age_historical_resnet50_scalar_v1")
        self.assertEqual(entry.byte_size, 592466100)
        self.assertEqual(entry.sha256, "1e50ef8bc74a8acbb1029c9166ce09497c62b689c525f0a3bf7d0f85bc726e95")
        self.assertEqual(entry.manifest_sha256, "4d02d71e9dbfe3dba2981b1a3dfc7b915a42b6124efb895e313e768987b980f7")
        self.assertEqual(
            (entry.converted, entry.conversion_validated, entry.registered, entry.disabled, entry.scientifically_promoted),
            (True, True, True, False, True),
        )
        self.assertEqual(entry.production_alias, "age-default")
        self.assertEqual(entry.retained_source_archive_id, "mep_20260727_repository_local_v1")
        self.assertIsNone(entry.url)
        self.assertEqual(tuple(entry.allowed_redirect_hosts), ())

    def test_the_other_three_registry_entries_are_unchanged(self) -> None:
        registry = json.loads((ROOT / "config" / "model_registry.json").read_text(encoding="utf-8"))
        others = {entry["production_alias"]: entry for entry in registry["artifacts"] if entry["production_alias"] != "age-default"}
        self.assertEqual(sorted(others), sorted(OTHER_ENTRY_SHA256))
        for alias, expected in OTHER_ENTRY_SHA256.items():
            digest = hashlib.sha256(json.dumps(others[alias], sort_keys=True).encode("utf-8")).hexdigest()
            self.assertEqual(digest, expected, alias)

    def test_v2_loads_as_schema_v2_and_its_bytes_are_canonical(self) -> None:
        promotion = load_promotion_record("age-default")
        self.assertEqual(promotion.record["schema_version"], "branch.age-model-promotion/v2")
        self.assertEqual(promotion.path, (RELEASES / V2_NAME).resolve())
        self.assertEqual(promotion.sha256, V2_SHA256)
        raw = (RELEASES / V2_NAME).read_bytes()
        self.assertEqual(_canonical(json.loads(raw.decode("utf-8"))), raw)
        self.assertEqual(promotion.entry.release_record_sha256, hashlib.sha256(raw).hexdigest())

    def test_v1_still_validates_as_history(self) -> None:
        raw = (RELEASES / V1_NAME).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), V1_SHA256)
        registry = json.loads((ROOT / "config" / "model_registry.json").read_text(encoding="utf-8"))
        for entry in registry["artifacts"]:
            if entry["production_alias"] == "age-default":
                entry["release_record"] = f"model_releases/{V1_NAME}"
                entry["release_record_sha256"] = V1_SHA256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model_releases").mkdir()
            (root / "model_releases" / V1_NAME).write_bytes(raw)
            (root / "registry.json").write_bytes(_canonical(registry))
            history = load_promotion_record("age-default", registry_path=root / "registry.json")
        self.assertEqual(history.record["schema_version"], "branch.age-model-promotion/v1")
        self.assertEqual(history.sha256, V1_SHA256)
        self.assertEqual(history.record["inference_contract"]["runtime_profile"], "safe_eval_minimal_cover_v1")

    def test_the_live_record_validates_in_memory(self) -> None:
        promotion_module._validate_record(_v2(), _entry())

    def test_every_locked_leaf_mutation_is_rejected(self) -> None:
        record = _v2()
        entry = _entry()
        count = 0
        for path, value in _locked_leaves(record):
            for mutated_value in _mutations(value):
                mutated = copy.deepcopy(record)
                _set(mutated, path, mutated_value)
                with self.subTest(path=path, value=mutated_value):
                    self.assertRejected(mutated, entry, f"{path} -> {mutated_value!r}")
                count += 1
        self.assertGreater(count, 150)

    def test_free_text_fields_accept_a_changed_text_and_reject_an_empty_one(self) -> None:
        record = _v2()
        entry = _entry()
        paths = sorted(FREE_TEXT_PATHS)
        paths += [("inference_contract", "value_sources", key) for key in sorted(record["inference_contract"]["value_sources"])]
        paths += [("known_limits", key) for key in sorted(record["known_limits"])]
        paths += [("publication", "missing_requirements", index) for index in range(len(record["publication"]["missing_requirements"]))]
        paths += [("remaining_risks", index) for index in range(len(record["remaining_risks"]))]
        for path in paths:
            with self.subTest(path=path):
                changed = copy.deepcopy(record)
                _set(changed, path, f"changed text for {path}")
                promotion_module._validate_record(changed, entry)
                for bad in ("", " padded ", None):
                    emptied = copy.deepcopy(record)
                    _set(emptied, path, bad)
                    self.assertRejected(emptied, entry, f"{path} -> {bad!r}")

    def test_unknown_or_missing_keys_are_rejected_in_every_block(self) -> None:
        record = _v2()
        entry = _entry()
        blocks = [()] + [(key,) for key in sorted(record) if isinstance(record[key], dict)]
        blocks.append(("inference_contract", "value_sources"))
        self.assertEqual(len(blocks), 14)
        for block in blocks:
            with self.subTest(block=block):
                extra = copy.deepcopy(record)
                (_get(extra, block) if block else extra)["unexpected_field"] = "x"
                self.assertRejected(extra, entry, f"unknown key in {block}")
                for key in sorted(_get(record, block) if block else record):
                    missing = copy.deepcopy(record)
                    del (_get(missing, block) if block else missing)[key]
                    self.assertRejected(missing, entry, f"missing {key} in {block}")

    def test_registry_ids_must_agree_with_v2(self) -> None:
        record = _v2()
        entry = _entry()
        self.assertRejected(record, dataclasses.replace(entry, release_authorization_id="owner-age-other-authorization-v1"))
        self.assertRejected(record, dataclasses.replace(entry, validation_run_manifest_id="another-validation-run-v1"))
        self.assertRejected(record, dataclasses.replace(entry, production_alias="age-other"))
        self.assertRejected(record, dataclasses.replace(entry, scientifically_promoted=False))

    def test_an_unknown_schema_is_rejected(self) -> None:
        record = _v2()
        record["schema_version"] = "branch.age-model-promotion/v3"
        with self.assertRaisesRegex(RegistryError, "Unsupported model promotion schema"):
            promotion_module._validate_record(record, _entry())


if __name__ == "__main__":
    unittest.main()
