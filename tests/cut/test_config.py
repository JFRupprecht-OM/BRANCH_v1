"""The configuration table is the delivered run script's, and stays so."""

import unittest

from branch.cut.config import CutConfig, CutConfigError
from branch.cut.contracts import (
    INPUT_SKELETON,
    INPUT_SOMA,
    OUTPUT_BACKGROUND,
    OUTPUT_CUT,
    OUTPUT_LABELS,
    OUTPUT_SKELETON,
    OUTPUT_SOMA_NODE,
    PASS_KINDS,
    CutError,
    CutPoint,
    json_number,
)

#: neuron_structure_run_script.py: --age_max 64, --n_pass 3, disk(5),
#: area_threshold=10, min_size=200; acyclic_functions.py: min_dist > 3.5,
#: num_iter < 1000. The tip-to-tip pass always runs.
LEGACY_TABLE = {
    "age_window": 64,
    "stability_passes": 3,
    "soma_disk": 5,
    "hole_area": 10,
    "min_object_size": 200,
    "soma_node_spacing": 3.5,
    "max_iterations": 1000,
    "tip_pass": True,
}


class CutConfigTests(unittest.TestCase):
    def test_defaults_are_the_delivered_values(self) -> None:
        self.assertEqual(CutConfig().to_dict(), LEGACY_TABLE)
        self.assertTrue(CutConfig().is_legacy)

    def test_a_changed_value_is_not_legacy(self) -> None:
        self.assertFalse(CutConfig(stability_passes=1).is_legacy)
        self.assertFalse(CutConfig(tip_pass=False).is_legacy)

    def test_round_trip(self) -> None:
        config = CutConfig(age_window=8, tip_pass=False)
        self.assertEqual(CutConfig.from_dict(config.to_dict()), config)

    def test_unknown_field_is_refused(self) -> None:
        with self.assertRaises(CutConfigError):
            CutConfig.from_dict({"age_window": 64, "stability": "mean"})

    def test_invalid_values_are_refused(self) -> None:
        for bad in ({"age_window": 1}, {"age_window": 64.0}, {"age_window": True},
                    {"stability_passes": -1}, {"soma_disk": -1}, {"hole_area": -1},
                    {"min_object_size": -1}, {"max_iterations": 0},
                    {"soma_node_spacing": -0.5}, {"soma_node_spacing": float("nan")},
                    {"soma_node_spacing": "3.5"}, {"tip_pass": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(CutConfigError):
                    CutConfig(**bad)

    def test_config_error_is_a_cut_error(self) -> None:
        self.assertTrue(issubclass(CutConfigError, CutError))

    def test_config_is_frozen(self) -> None:
        with self.assertRaises(Exception):
            CutConfig().age_window = 32


class ContractTests(unittest.TestCase):
    def test_label_maps(self) -> None:
        self.assertEqual((INPUT_SKELETON, INPUT_SOMA), (1, 2))
        self.assertEqual((OUTPUT_BACKGROUND, OUTPUT_SKELETON, OUTPUT_CUT, OUTPUT_SOMA_NODE),
                         (0, 1, 2, 3))
        self.assertEqual(OUTPUT_LABELS, (0, 1, 2, 3))
        self.assertEqual(PASS_KINDS, ("stability", "tip2tip"))

    def test_cut_point_dictionary(self) -> None:
        cut = CutPoint(frame=4, order=1, pass_index=0, pass_kind="stability",
                       row=12, column=30, value=0.25)
        self.assertEqual(cut.to_dict(), {"frame": 4, "order": 1, "pass_index": 0,
                                         "pass_kind": "stability", "row": 12,
                                         "column": 30, "value": 0.25})

    def test_cut_point_refuses_an_unknown_pass(self) -> None:
        with self.assertRaises(CutError):
            CutPoint(frame=0, order=0, pass_index=0, pass_kind="mean", row=0, column=0,
                     value=0.0)

    def test_non_finite_values_have_a_json_form(self) -> None:
        self.assertEqual(json_number(1.5), 1.5)
        self.assertEqual(json_number(float("inf")), "inf")
        self.assertEqual(json_number(float("-inf")), "-inf")
        self.assertEqual(json_number(float("nan")), "nan")


if __name__ == "__main__":
    unittest.main()
