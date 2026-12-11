from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from branch.models.manifest import canonical_manifest_json
from tools.legacy_model_conversion.mapping import (
    MappingError,
    derive_mapping,
    map_legacy_key,
    map_state_dict,
)
from tools.legacy_model_conversion.orchestrator import (
    OrchestrationError,
    PreflightContext,
    _claim_load_consumption,
    build_parser,
    build_docker_command,
    collect_preflight,
    run_container,
)
from tools.legacy_model_conversion.provenance import (
    sha256_file,
    write_json_exclusive,
)
from tools.legacy_model_conversion.records import (
    LOAD_CONSUMPTION_LEDGER_SCHEMA,
    RecordError,
    authorization_blockers,
    load_authorization,
    load_consumption_blockers,
    load_consumption_ledger,
    load_consumption_receipt,
    load_image_lock,
    load_recipe,
    validate_load_consumption_ledger,
    validate_load_consumption_receipt,
)
from tools.legacy_model_conversion.worker import _manifest


ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "tools" / "legacy_model_conversion" / "recipes"
AUTHORIZATION = ROOT / "config" / "model_conversion_authorization.json"
IMAGE_LOCK = ROOT / "tools" / "legacy_model_conversion" / "container" / "image.lock.json"


def _load_ledger_value(
    recipe,
    authorization,
    authorization_sha256,
    *,
    ledger_id="test-load-ledger-v1",
    state="available",
):
    consumed = state == "consumed"
    return {
        "schema_version": LOAD_CONSUMPTION_LEDGER_SCHEMA,
        "ledger_id": ledger_id,
        "recorded_utc": "2026-07-31T00:00:00Z",
        "evidence": "Synthetic owner-control record for a no-checkpoint unit test.",
        "authorization_id": authorization["authorization_id"],
        "authorization_sha256": authorization_sha256,
        "operator": authorization["isolation"]["operator"],
        "receipt_root": "data/outputs/model_conversion/load_consumption",
        "entries": [
            {
                "artifact_id": recipe["artifact_id"],
                "source_sha256": recipe["source"]["sha256"],
                "state": state,
                "prior_consumption_record_path": (
                    "data/outputs/model_conversion/runs/prior/completed.json"
                    if consumed
                    else None
                ),
                "prior_consumption_record_sha256": "f" * 64 if consumed else None,
            }
        ],
    }


class ConversionMappingTests(unittest.TestCase):
    def test_seg_and_bud_six_wrapper_families_are_explicit(self) -> None:
        cases = {
            "bridge.bridge.0.conv.weight": "bridge.block.0.block.0.weight",
            "bridge.bridge.1.bn.running_mean": "bridge.block.1.block.1.running_mean",
            "up_blocks.2.conv_block_1.conv.bias": "up_blocks.2.conv1.block.0.bias",
            "up_blocks.3.conv_block_1.bn.weight": "up_blocks.3.conv1.block.1.weight",
            "up_blocks.4.conv_block_2.conv.weight": "up_blocks.4.conv2.block.0.weight",
            "up_blocks.0.conv_block_2.bn.num_batches_tracked": "up_blocks.0.conv2.block.1.num_batches_tracked",
            "down_blocks.0.0.conv1.weight": "down_blocks.0.0.conv1.weight",
        }
        for owner in ("branch.seg", "branch.bud"):
            with self.subTest(owner=owner):
                self.assertEqual(
                    [map_legacy_key(key, owner) for key in cases],
                    list(cases.values()),
                )

    def test_age_maps_directly_to_age_keyspace(self) -> None:
        cases = {
            "bridge.bridge.0.conv.weight": "bridge.0.block.0.weight",
            "bridge.bridge.1.bn.bias": "bridge.1.block.1.bias",
            "up_blocks.2.conv_block_1.conv.weight": "up_blocks.2.conv.0.block.0.weight",
            "up_blocks.3.conv_block_1.bn.bias": "up_blocks.3.conv.0.block.1.bias",
            "up_blocks.4.conv_block_2.conv.weight": "up_blocks.4.conv.1.block.0.weight",
            "up_blocks.0.conv_block_2.bn.running_var": "up_blocks.0.conv.1.block.1.running_var",
            "out.weight": "output.weight",
            "down_blocks.0.0.conv1.weight": "down_blocks.0.0.conv1.weight",
        }
        self.assertEqual(
            [map_legacy_key(key, "branch.age") for key in cases],
            list(cases.values()),
        )

    def test_name_and_position_derivations_must_agree(self) -> None:
        source = ["out.weight", "out.bias"]
        with self.assertRaisesRegex(MappingError, "Name and position mappings disagree"):
            derive_mapping(
                source,
                ["output.bias", "output.weight"],
                owner="branch.age",
            )

    def test_mapping_rejects_shape_or_dtype_mismatch_without_casting(self) -> None:
        source = OrderedDict([("out.weight", torch.ones((1, 2), dtype=torch.float32))])
        target = OrderedDict([("output.weight", torch.ones((1, 3), dtype=torch.float32))])
        with self.assertRaisesRegex(MappingError, "Tensor signature mismatch"):
            map_state_dict(source, target, owner="branch.age")


class ConversionControlRecordTests(unittest.TestCase):
    def test_all_four_fixed_recipes_validate(self) -> None:
        recipes = [load_recipe(path) for path in sorted(RECIPES.glob("*.json"))]
        self.assertEqual(len(recipes), 4)
        self.assertEqual(
            {recipe["artifact_id"] for recipe in recipes},
            {
                "mep_20260727_seg_skeleton_resnet50_v1",
                "mep_20260727_bud_historical_resnet50_v1",
                "mep_20260727_age_weighted_resnet50_v1",
                "mep_20260727_seg_soma_2025_resnet50_v1",
            },
        )
        for recipe in recipes:
            self.assertEqual(recipe["target"]["state_entry_count"], 414)

    def test_dependency_lock_hash_is_pinned(self) -> None:
        image_lock = load_image_lock(IMAGE_LOCK)
        dependency_lock = ROOT / image_lock["dependency_lock_path"]
        self.assertEqual(sha256_file(dependency_lock), image_lock["dependency_lock_sha256"])
        self.assertEqual(image_lock["status"], "pending")
        self.assertIsNone(image_lock["image_digest"])

    def test_load_consumption_ledger_is_strict_and_state_consistent(self) -> None:
        recipe = load_recipe(
            RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        )
        authorization = load_authorization(AUTHORIZATION)
        ledger = _load_ledger_value(
            recipe,
            authorization,
            sha256_file(AUTHORIZATION),
        )
        self.assertEqual(
            validate_load_consumption_ledger(ledger)["ledger_id"],
            "test-load-ledger-v1",
        )

        unknown = deepcopy(ledger)
        unknown["unexpected"] = True
        with self.assertRaisesRegex(RecordError, "unknown field"):
            validate_load_consumption_ledger(unknown)

        duplicate = deepcopy(ledger)
        duplicate["entries"].append(deepcopy(duplicate["entries"][0]))
        with self.assertRaisesRegex(RecordError, "duplicate artifact IDs"):
            validate_load_consumption_ledger(duplicate)

        false_available = deepcopy(ledger)
        false_available["entries"][0]["prior_consumption_record_path"] = (
            "data/outputs/model_conversion/runs/prior/completed.json"
        )
        with self.assertRaisesRegex(RecordError, "while available"):
            validate_load_consumption_ledger(false_available)

        unsupported_root = deepcopy(ledger)
        unsupported_root["receipt_root"] = "data/tmp/load_consumption"
        with self.assertRaisesRegex(RecordError, "must be under"):
            validate_load_consumption_ledger(unsupported_root)

    def test_load_consumption_controls_bind_exact_authority_and_source(self) -> None:
        recipe = load_recipe(
            RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        )
        authorization = load_authorization(AUTHORIZATION)
        authorization_sha256 = sha256_file(AUTHORIZATION)
        ledger = validate_load_consumption_ledger(
            _load_ledger_value(recipe, authorization, authorization_sha256)
        )
        self.assertEqual(
            load_consumption_blockers(
                recipe,
                authorization,
                authorization_sha256,
                ledger,
            ),
            [],
        )

        cases = {
            "load_consumption_authorization_id_mismatch": (
                "authorization_id",
                "different-authorization-v1",
            ),
            "load_consumption_authorization_digest_mismatch": (
                "authorization_sha256",
                "a" * 64,
            ),
            "load_consumption_operator_mismatch": ("operator", "different-operator"),
        }
        for expected, (field, value) in cases.items():
            with self.subTest(blocker=expected):
                changed = deepcopy(ledger)
                changed[field] = value
                self.assertIn(
                    expected,
                    load_consumption_blockers(
                        recipe,
                        authorization,
                        authorization_sha256,
                        changed,
                    ),
                )

        changed_source = deepcopy(ledger)
        changed_source["entries"][0]["source_sha256"] = "b" * 64
        self.assertIn(
            "load_consumption_source_digest_mismatch",
            load_consumption_blockers(
                recipe,
                authorization,
                authorization_sha256,
                changed_source,
            ),
        )
        consumed = validate_load_consumption_ledger(
            _load_ledger_value(
                recipe,
                authorization,
                authorization_sha256,
                state="consumed",
            )
        )
        self.assertIn(
            "load_consumption_already_consumed",
            load_consumption_blockers(
                recipe,
                authorization,
                authorization_sha256,
                consumed,
            ),
        )

    def test_containerfile_uses_single_line_continuations(self) -> None:
        text = (
            ROOT / "tools" / "legacy_model_conversion" / "container" / "Containerfile"
        ).read_text(encoding="utf-8")
        slash = chr(92)
        continued = [line for line in text.splitlines() if line.endswith(slash)]
        self.assertEqual(len(continued), 7)
        for line in continued:
            self.assertFalse(line.endswith(slash * 2))

    def test_containerfile_installs_from_read_only_offline_wheelhouse(self) -> None:
        text = (
            ROOT / "tools" / "legacy_model_conversion" / "container" / "Containerfile"
        ).read_text(encoding="utf-8")
        self.assertIn("source=wheelhouse,target=/wheelhouse,readonly", text)
        self.assertIn("--no-index --find-links=/wheelhouse", text)
        self.assertNotIn("trusted-host", text.lower())
        self.assertNotIn("PIP_CERT", text)

    def test_containerfile_runs_checkpoint_free_adapter_import_validation(self) -> None:
        container = ROOT / "tools" / "legacy_model_conversion" / "container"
        text = (container / "Containerfile").read_text(encoding="utf-8")
        validator = (container / "validate_runtime.py").read_text(encoding="utf-8")
        self.assertIn(
            "RUN python /opt/branch/tools/legacy_model_conversion/container/"
            "validate_runtime.py",
            text,
        )
        for module_name in (
            "branch.seg.models",
            "branch.seg.portable",
            "branch.bud.historical",
            "branch.age.portable",
            "tools.legacy_model_conversion.worker",
        ):
            self.assertIn(f'"{module_name}"', validator)
        for requirement in (
            "imageio==2.37.4",
            "lazy_loader==0.5",
            "packaging==26.0",
            "scikit-image==0.22.0",
            "scipy==1.11.4",
            "tifffile==2024.9.20",
        ):
            self.assertIn(
                requirement,
                (container / "requirements.lock").read_text(encoding="utf-8"),
            )

    def test_user_authorizations_are_recorded_without_faking_isolation(self) -> None:
        authorization = load_authorization(AUTHORIZATION)
        image_lock = load_image_lock(IMAGE_LOCK)
        self.assertTrue(authorization["retention"]["approved"])
        self.assertEqual(
            authorization["retention"]["archive_id"],
            "mep_20260727_repository_local_v1",
        )
        self.assertTrue(authorization["validation_rights"]["fixture_retention_authorized"])
        self.assertEqual(authorization["isolation"]["operator"], "Jean-François Rupprecht")
        for path in sorted(RECIPES.glob("*.json")):
            recipe = load_recipe(path)
            blockers = authorization_blockers(recipe, authorization, image_lock)
            self.assertNotIn("checkpoint_trust_record_missing", blockers)
            self.assertNotIn("checkpoint_not_trusted", blockers)
            self.assertNotIn("legacy_source_execution_not_authorized", blockers)
            self.assertNotIn("immutable_retention_not_approved", blockers)
            self.assertFalse(any(item.startswith("retention_") for item in blockers))
            self.assertIn("disposable_runner_not_approved", blockers)
            self.assertIn("conversion_image_not_approved", blockers)
            self.assertIn("isolation_image_digest_missing", blockers)
        self.assertFalse(authorization["publication"]["authorized"])

    def test_each_recipe_can_form_a_complete_canonical_artifact_manifest(self) -> None:
        authorization = load_authorization(AUTHORIZATION)
        for path in sorted(RECIPES.glob("*.json")):
            recipe = load_recipe(path)
            prepared = deepcopy(authorization)
            prepared["retention"]["archive_id"] = "test-retained-archive"
            prepared["retention"]["object_ids"] = {
                item["delivery_relative_path"]: f"test-object-{index}"
                for index, item in enumerate(recipe["source"]["configs"])
            }
            manifest = _manifest(
                recipe,
                prepared,
                {
                    "converter_commit": "0" * 40,
                    "converter_clean": False,
                    "command": "synthetic-manifest-contract-test",
                    "image_digest": "sha256:" + "1" * 64,
                },
                recipe_sha256="2" * 64,
                converter_sha256="3" * 64,
                schema_sha256="4" * 64,
                dependency_lock_sha256="5" * 64,
                run_id="synthetic-contract-run",
                input_sha256="6" * 64,
                validation_log_sha256="7" * 64,
                timestamp_utc="2026-07-29T00:00:00Z",
            )
            self.assertTrue(canonical_manifest_json(manifest).startswith("{"))

    def test_current_preflight_reports_real_blockers_without_opening_checkpoint(self) -> None:
        recipe_path = RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        with patch(
            "tools.legacy_model_conversion.orchestrator._verify_host_inputs",
            side_effect=AssertionError("preflight test must not touch model data"),
        ):
            context = collect_preflight(
                recipe_path=recipe_path,
                authorization_path=AUTHORIZATION,
                image_lock_path=IMAGE_LOCK,
                delivery_root=ROOT / "data" / "2026_07_27_MEP_data_and_neural_networks_method",
                output_root=ROOT / "data" / "outputs" / "model_conversion" / "runs",
                allow_dirty_debug=True,
                check_docker=False,
                verify_inputs=False,
            )
        self.assertFalse(context.ready)
        self.assertNotIn("immutable_retention_not_approved", context.blockers)
        self.assertFalse(any(item.startswith("retention_") for item in context.blockers))
        self.assertIn("disposable_runner_not_approved", context.blockers)
        self.assertIn("conversion_image_not_approved", context.blockers)
        self.assertIn("isolation_image_digest_missing", context.blockers)
        self.assertIn("load_consumption_ledger_missing", context.blockers)
        self.assertNotIn("converter_tree_not_clean", context.blockers)

    def test_explicit_available_load_ledger_clears_consumption_blockers(self) -> None:
        recipe_path = RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        recipe = load_recipe(recipe_path)
        authorization = load_authorization(AUTHORIZATION)
        temp_parent = ROOT / "data" / "tmp"
        temp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_parent) as temporary:
            base = Path(temporary)
            ledger = _load_ledger_value(
                recipe,
                authorization,
                sha256_file(AUTHORIZATION),
                ledger_id="test-" + base.name.lower(),
            )
            ledger_path = write_json_exclusive(base / "load-ledger.json", ledger)
            context = collect_preflight(
                recipe_path=recipe_path,
                authorization_path=AUTHORIZATION,
                image_lock_path=IMAGE_LOCK,
                delivery_root=(
                    ROOT / "data" / "2026_07_27_MEP_data_and_neural_networks_method"
                ),
                output_root=ROOT / "data" / "outputs" / "model_conversion" / "runs",
                load_ledger_path=ledger_path,
                allow_dirty_debug=True,
                check_docker=False,
                verify_inputs=False,
            )
        self.assertFalse(
            any(item.startswith("load_consumption_") for item in context.blockers),
            context.blockers,
        )
        self.assertEqual(context.load_ledger["ledger_id"], ledger["ledger_id"])

    def test_consumed_ledger_entries_require_hash_matching_evidence(self) -> None:
        recipe_path = RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        recipe = load_recipe(recipe_path)
        consumed_recipe = load_recipe(
            RECIPES / "mep_20260727_bud_historical_resnet50_v1.json"
        )
        authorization = load_authorization(AUTHORIZATION)
        temp_parent = ROOT / "data" / "tmp"
        temp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_parent) as temporary:
            base = Path(temporary)
            ledger = _load_ledger_value(
                recipe,
                authorization,
                sha256_file(AUTHORIZATION),
                ledger_id="test-evidence-" + base.name.lower(),
            )
            ledger["entries"].append(
                {
                    "artifact_id": consumed_recipe["artifact_id"],
                    "source_sha256": consumed_recipe["source"]["sha256"],
                    "state": "consumed",
                    "prior_consumption_record_path": (
                        "data/outputs/model_conversion/runs/missing/completed.json"
                    ),
                    "prior_consumption_record_sha256": "f" * 64,
                }
            )
            ledger_path = write_json_exclusive(base / "load-ledger.json", ledger)
            context = collect_preflight(
                recipe_path=recipe_path,
                authorization_path=AUTHORIZATION,
                image_lock_path=IMAGE_LOCK,
                delivery_root=(
                    ROOT / "data" / "2026_07_27_MEP_data_and_neural_networks_method"
                ),
                output_root=ROOT / "data" / "outputs" / "model_conversion" / "runs",
                load_ledger_path=ledger_path,
                allow_dirty_debug=True,
                check_docker=False,
                verify_inputs=False,
            )
        self.assertIn(
            "load_consumption_prior_evidence_missing:"
            "mep_20260727_bud_historical_resnet50_v1",
            context.blockers,
        )

    def test_cli_requires_an_explicit_load_ledger_for_readiness(self) -> None:
        parser = build_parser()
        missing = parser.parse_args(
            ["preflight", "mep_20260727_seg_skeleton_resnet50_v1"]
        )
        self.assertIsNone(missing.load_ledger)
        supplied = parser.parse_args(
            [
                "preflight",
                "mep_20260727_seg_skeleton_resnet50_v1",
                "--load-ledger",
                "data/private/new-ledger.json",
            ]
        )
        self.assertEqual(supplied.load_ledger, Path("data/private/new-ledger.json"))


class ConversionIsolationCommandTests(unittest.TestCase):
    def test_atomic_receipt_blocks_a_second_run_before_docker(self) -> None:
        recipe_path = RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        recipe = load_recipe(recipe_path)
        authorization = load_authorization(AUTHORIZATION)
        temp_parent = ROOT / "data" / "tmp"
        temp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_parent) as temporary:
            base = Path(temporary)
            authorization_path = write_json_exclusive(
                base / "controls" / "authorization.json",
                authorization,
            )
            ledger = _load_ledger_value(
                recipe,
                authorization,
                sha256_file(authorization_path),
                ledger_id="test-atomic-load-ledger-v1",
            )
            ledger_path = write_json_exclusive(
                base / "controls" / "load-ledger.json",
                ledger,
            )
            loaded_ledger = load_consumption_ledger(ledger_path)
            receipt_path = (
                base
                / "data"
                / "outputs"
                / "model_conversion"
                / "load_consumption"
                / ledger["ledger_id"]
                / recipe["artifact_id"]
                / f"{recipe['source']['sha256']}.json"
            )
            first_started = write_json_exclusive(
                base / "evidence" / "first-started.json",
                {"run_id": "first-load-run"},
            )
            context = PreflightContext(
                repository_root=base,
                recipe_path=recipe_path,
                authorization_path=authorization_path,
                image_lock_path=IMAGE_LOCK,
                delivery_root=base / "delivery",
                output_root=base / "data" / "outputs" / "model_conversion" / "runs",
                recipe=recipe,
                authorization=authorization,
                image_lock=load_image_lock(IMAGE_LOCK),
                converter_commit="b" * 40,
                converter_clean=True,
                docker_server_version="test",
                blockers=(),
                load_ledger_path=ledger_path,
                load_ledger=loaded_ledger,
                load_ledger_sha256=sha256_file(ledger_path),
                load_receipt_path=receipt_path,
            )
            claimed = _claim_load_consumption(
                context,
                run_id="first-load-run",
                command_record="synthetic first command",
                started_path=first_started,
            )
            receipt = load_consumption_receipt(claimed)
            self.assertEqual(receipt["state"], "consumed")
            self.assertEqual(receipt["run_id"], "first-load-run")
            self.assertEqual(receipt["source_sha256"], recipe["source"]["sha256"])
            unknown_receipt = deepcopy(receipt)
            unknown_receipt["unexpected"] = True
            with self.assertRaisesRegex(RecordError, "unknown field"):
                validate_load_consumption_receipt(unknown_receipt)

            with patch(
                "tools.legacy_model_conversion.orchestrator.build_docker_command",
                return_value=(["docker", "run"], "synthetic-container"),
            ), patch(
                "tools.legacy_model_conversion.orchestrator.subprocess.run"
            ) as docker_run:
                with self.assertRaisesRegex(
                    OrchestrationError,
                    "already consumed",
                ):
                    run_container(
                        context,
                        run_id="second-load-run",
                        command_record="synthetic second command",
                    )
            docker_run.assert_not_called()
            failed = json.loads(
                (
                    context.output_root / "second-load-run" / "failed.json"
                ).read_text(encoding="utf-8")
            )
            self.assertIn("load_consumption_claim_failed", failed["error"])

    def test_command_mounts_only_individual_inputs_and_one_writable_run_dir(self) -> None:
        recipe_path = RECIPES / "mep_20260727_seg_skeleton_resnet50_v1.json"
        recipe = load_recipe(recipe_path)
        authorization = load_authorization(AUTHORIZATION)
        authorization = deepcopy(authorization)
        authorization["isolation"]["operator"] = "test-operator"
        image_lock = deepcopy(load_image_lock(IMAGE_LOCK))
        digest = "sha256:" + "a" * 64
        image_lock.update(
            {
                "status": "approved",
                "image_reference": "registry.example.invalid/branch-converter@" + digest,
                "image_digest": digest,
                "approved_by": "test-owner",
                "approved_at": "2026-07-29T00:00:00Z",
            }
        )
        temp_parent = ROOT / "data" / "tmp"
        temp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_parent) as temporary:
            base = Path(temporary)
            delivery = base / "delivery"
            output_root = base / "runs"
            worker = base / "worker"
            worker.mkdir(parents=True)
            for relative in [recipe["source"]["checkpoint_relative_path"]] + [
                item["delivery_relative_path"]
                for item in recipe["source"]["source_snapshots"] + recipe["source"]["configs"]
            ]:
                target = delivery / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"test")
            context = PreflightContext(
                repository_root=ROOT,
                recipe_path=recipe_path,
                authorization_path=AUTHORIZATION,
                image_lock_path=IMAGE_LOCK,
                delivery_root=delivery,
                output_root=output_root,
                recipe=recipe,
                authorization=authorization,
                image_lock=image_lock,
                converter_commit="b" * 40,
                converter_clean=True,
                docker_server_version="test",
                blockers=(),
            )
            # Only the command line is built here: no Docker client is needed, so
            # the lookup is replaced and the test runs on machines without Docker.
            with patch(
                "tools.legacy_model_conversion.orchestrator.shutil.which",
                return_value="docker",
            ):
                command, name = build_docker_command(
                    context,
                    worker_output=worker,
                    run_id="synthetic-command-run",
                    command_record="synthetic command record",
                )
        joined = " ".join(command)
        self.assertIn("--network none", joined)
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop ALL", joined)
        self.assertIn("--security-opt no-new-privileges", joined)
        self.assertIn("--pull never", joined)
        self.assertIn("target=/output", joined)
        self.assertNotIn(f"source={ROOT},target=", joined)
        self.assertTrue(name.startswith("branch-model-convert-"))

    def test_worker_contains_the_only_conversion_unsafe_load(self) -> None:
        package = ROOT / "tools" / "legacy_model_conversion"
        occurrences = []
        for path in package.glob("*.py"):
            count = path.read_text(encoding="utf-8").count("weights_only=False")
            occurrences.extend([path.name] * count)
        self.assertEqual(occurrences, ["worker.py"])
        worker = (package / "worker.py").read_text(encoding="utf-8")
        self.assertEqual(worker.count("weights_only=False"), 1)
        self.assertIn('map_location="cpu", weights_only=False', worker)


if __name__ == "__main__":
    unittest.main()
