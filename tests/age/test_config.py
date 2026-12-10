import json
import unittest

from branch.age.config import AgeConfig, load_config
from branch.shared.paths import repository_root


class DefaultArchitectureTests(unittest.TestCase):
    """The scalar plain U-Net is the default, decided by the 2026-07-26 campaign."""

    def test_module_default_is_the_legacy_scalar_unet(self):
        config = AgeConfig()
        self.assertEqual(config.model.architecture, "legacy_scalar_unet")
        self.assertEqual(config.model.head_kind, "scalar")
        self.assertEqual(config.training.profile, "exact_legacy_scalar")
        self.assertEqual(config.training.age_target_profile, "stored_scalar_v1")
        self.assertEqual(config.training.support_rule, "none")

    def test_shipped_configs_agree_with_the_module_default(self):
        for name in ("training_v1.json", "inference_v1.json"):
            with self.subTest(config=name):
                config = load_config(repository_root() / "config" / "age" / name)
                self.assertEqual(config.model.architecture, "legacy_scalar_unet")
                self.assertEqual(config.training.profile, "exact_legacy_scalar")

    def test_shipped_configs_remain_provisional(self):
        for name in ("training_v1.json", "inference_v1.json"):
            with self.subTest(config=name):
                payload = json.loads(
                    (repository_root() / "config" / "age" / name).read_text(encoding="utf-8")
                )
                self.assertTrue(payload["training"]["provisional"])
                self.assertFalse(payload["training"]["promoted"])
                self.assertEqual(payload["training"]["target_base"], "unknown")

    def test_the_two_head_model_remains_selectable(self):
        payload = AgeConfig().to_dict()
        payload["model"]["architecture"] = "age_two_head_unet"
        payload["training"].update(
            {
                "profile": "ambiguity_ring_r2_provisional",
                "age_target_profile": "legacy_index_v1",
                "support_rule": "ambiguity_ring_r2_provisional",
            }
        )
        self.assertEqual(AgeConfig.from_dict(payload).model.head_kind, "two_head")


class ConfigTests(unittest.TestCase):
    def test_provisional_configuration_cannot_be_promoted(self):
        payload = AgeConfig().to_dict()
        payload["training"]["promoted"] = True
        with self.assertRaisesRegex(ValueError, "both provisional and promoted"):
            AgeConfig.from_dict(payload)

    def test_validation_coverage_profile_is_locked(self):
        payload = AgeConfig().to_dict()
        payload["training"]["validation_coverage_profile"] = "center_crop_v0"
        with self.assertRaisesRegex(ValueError, "validation coverage"):
            AgeConfig.from_dict(payload)

    def test_canonical_support_rule_depends_on_confirmed_target_base(self):
        for target_base, support_rule in (
            ("one_based", "source_zero_background_v1"),
            ("zero_based", "independent_support_v1"),
        ):
            with self.subTest(target_base=target_base):
                payload = AgeConfig().to_dict()
                payload["model"]["architecture"] = "age_two_head_unet"
                payload["training"].update(
                    {
                        "profile": "canonical_v1",
                        "target_base": target_base,
                        "age_target_profile": "canonical_v1",
                        "support_rule": support_rule,
                        "provisional": False,
                    }
                )
                config = AgeConfig.from_dict(payload)
                self.assertEqual(config.training.support_rule, support_rule)
        payload["training"]["support_rule"] = "source_zero_background_v1"
        with self.assertRaisesRegex(ValueError, "independent_support_v1"):
            AgeConfig.from_dict(payload)


if __name__ == "__main__":
    unittest.main()