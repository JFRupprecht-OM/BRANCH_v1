"""Tests of the historical AGE runtime ``historical_train_bn_b1_v1`` (promoted default of age-default since 2026-10-28).

Tests 1-14 use hand values, stub networks and no data or model; test 15 runs on CUDA
when it is available. Tests 16-22 are opt-in oracle tests
(``BRANCH_AGE_RUN_HISTORICAL_RUNTIME_ORACLE=1``) pinned to the recorded platform and to
sealed validation-reconciliation run folders under the output root; without the variable
they skip, and with it a missing or hash-mismatched oracle file is a failure. Tests 19-20
select the superseded safe runtime explicitly; tests 21-22 run age-default's promoted
default runtime with no runtime argument.

``_literal_predict`` re-types the historical ``predict`` function (n_outputs 1) inside this
file; nothing from ``reference/`` is imported.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import itertools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from branch.age.checkpoints import AgePredictor
from branch.age.cli import build_parser, main
from branch.age.config import (
    AGE_RUNTIME_PROFILES,
    HISTORICAL_RUNTIME_PROFILE,
    SAFE_EVAL_RUNTIME_PROFILE,
    AgeConfig,
    HistoricalRuntimeConfig,
)
from branch.age.contracts import AgeSequenceMetadata
from branch.age.inference import (
    _batch_statistics_forward,
    _field_from_logits,
    _historical_predict_window_scalar,
    _historical_ramp,
    _historical_sigmoid_weight,
    _predict_window_logits,
    _starts_legacy,
    estimate_age_movie,
    estimate_age_window,
    historical_tile_unit_count,
    tile_unit_count,
)
from branch.age.models import HistoricalResNet50Scalar
from branch.age.portable import (
    AGE_HISTORICAL_ARTIFACT_ID,
    historical_age_config,
    predict_historical_age_scalar,
)
from branch.age.preprocessing import legacy_data_treatment, legacy_window_max
from branch.models.errors import ArtifactIntegrityError
from tests.age.fixtures import tiny_config

S0 = 1.0 / (1.0 + np.exp(5.0))  # sigmoid(-5) = 0.0066928509...
S1 = 1.0 / (1.0 + np.exp(-5.0))  # sigmoid(5) = 0.9933071490...
COHORT = (  # (T, Y, X) of the ten cohort movies
    (458, 1007, 461), (661, 952, 521), (661, 919, 433), (433, 1000, 400), (433, 794, 422),
    (481, 1248, 796), (311, 872, 876), (360, 1464, 956), (360, 1456, 863), (422, 1383, 930),
)
COHORT_TILES_PER_PLANE = (21, 28, 18, 21, 18, 48, 36, 70, 60, 54)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------


def _literal_predict(net, tensor, patch_size=(160, 160), margin=(40, 40), coeff=(5, 5), batch_size=5, cuda=False):
    """Literal re-typing of the historical ``predict`` (predict_functions.py:5-139) for one output."""
    t, c, h, w = tensor.shape
    pH, pW = patch_size
    kH, kW = pH - margin[0], pW - margin[1]
    nH = int(np.ceil(h / kH))
    nW = int(np.ceil(w / kW))
    bigH = nH * kH + margin[0]
    bigW = nW * kW + margin[1]
    processing = torch.zeros((t, c, bigH, bigW))
    processing[:, :, :h, :w] = tensor
    temp = torch.zeros((1, c, pH, pW))
    if cuda:
        res_temp = [temp0.detach().cpu().numpy() for temp0 in net(temp.float().cuda())]
    else:
        res_temp = [temp0.detach().numpy() for temp0 in net(temp.float())]
    n_outputs = len(res_temp)
    ratio, res_pH, res_pW, res_margin, res_h, res_w = [], [], [], [], [], []
    res_kH, res_kW, res_bigH, res_bigW, res_processing, res_dict_pos = [], [], [], [], [], []
    for n in range(n_outputs):
        ratio.append((res_temp[n].shape[-2] / temp.shape[-2], res_temp[n].shape[-1] / temp.shape[-1]))
        res_pH.append(res_temp[n].shape[-2])
        res_pW.append(res_temp[n].shape[-1])
        res_margin.append((int(np.ceil(ratio[n][0] * margin[0])), int(np.ceil(ratio[n][1] * margin[1]))))
        res_h.append(int(np.ceil(h * ratio[n][0])))
        res_w.append(int(np.ceil(w * ratio[n][1])))
        res_kH.append(res_pH[n] - res_margin[n][0])
        res_kW.append(res_pW[n] - res_margin[n][1])
        res_bigH.append(nH * res_kH[n] + res_margin[n][0])
        res_bigW.append(nW * res_kW[n] + res_margin[n][1])
        res_processing.append(torch.zeros(t, res_temp[n].shape[1], res_bigH[n], res_bigW[n]))
        dict_pos = {}
        for up, down, left, right in itertools.product(*[[False, True] for _ in range(4)]):
            dict_pos[(up, down, left, right)] = _literal_sigmoid_weight_img(
                (res_pH[n], res_pW[n]), res_margin[n], coeff, left=left, up=up, down=down, right=right
            )
        res_dict_pos.append(dict_pos)
    for k in range(t):
        img = processing[k : k + 1]
        list_patch = []
        for i in range(nH):
            for j in range(nW):
                list_patch.append(img[:, :, i * kH : i * kH + pH, j * kW : j * kW + pW])
        res_patch = []
        for i in range((nH * nW) // batch_size + 1):
            q = min(i * batch_size, nH * nW) % batch_size
            if q == 0:
                q = batch_size
            temp = list_patch[i * batch_size : i * batch_size + q]
            if len(temp) > 0:
                temp = np.concatenate(temp, axis=0)
                if cuda:
                    temp = torch.tensor(temp).float().cuda()
                else:
                    temp = torch.tensor(temp).float()
                res_batch = net(temp)
                res_temp = [temp0.detach().cpu().numpy() for temp0 in res_batch]
                for j in range(q):
                    temp_temp = []
                    for temp1 in res_temp:
                        temp_temp.append(temp1[j : j + 1])
                    res_patch.append(temp_temp)
        for i in range(nH):
            for j in range(nW):
                left, up, down, right = False, False, False, False
                if i == 0:
                    up = True
                if i == nH - 1:
                    down = True
                if j == 0:
                    left = True
                if j == nW - 1:
                    right = True
                for n in range(n_outputs):
                    weights = res_dict_pos[n][(up, down, left, right)]
                    res_processing[n][
                        k : k + 1, :, i * res_kH[n] : i * res_kH[n] + res_pH[n], j * res_kW[n] : j * res_kW[n] + res_pW[n]
                    ] += weights * torch.from_numpy(res_patch[i * nW + j][n])
    for n in range(n_outputs):
        res_processing[n] = res_processing[n][:, :, : res_h[n], : res_w[n]]
    return res_processing


def _literal_sigmoid_weight_img(size, margin, coeff, left=False, up=False, down=False, right=False):
    """Literal re-typing of the historical ``sigmoid_weight_img`` (predict_functions.py:142-170)."""
    res = torch.zeros((1, 1, size[0], size[1]))
    num = torch.zeros((1, 1, size[0], size[1]))
    x = torch.arange(-1, 1 + 2 / (margin[0] - 1), 2 / (margin[0] - 1))
    if x[-2] == 1:
        x = x[:-1]
    weight_x = torch.sigmoid(x * coeff[0])
    y = torch.arange(-1, 1 + 2 / (margin[1] - 1), 2 / (margin[1] - 1))
    if y[-2] == 1:
        y = y[:-1]
    weight_y = torch.sigmoid(y * coeff[0])
    if not left:
        res[:, :, :, : margin[1]] += torch.reshape(weight_y, (1, 1, 1, margin[1]))
        num[:, :, :, : margin[1]] += 1
    if not right:
        res[:, :, :, -margin[1] :] += torch.reshape(torch.flip(weight_y, dims=(0,)), (1, 1, 1, margin[1]))
        num[:, :, :, -margin[1] :] += 1
    if not up:
        res[:, :, : margin[0], :] += torch.reshape(weight_x, (1, 1, margin[0], 1))
        num[:, :, : margin[0], :] += 1
    if not down:
        res[:, :, -margin[0] :, :] += torch.reshape(torch.flip(weight_x, dims=(0,)), (1, 1, margin[0], 1))
        num[:, :, -margin[0] :, :] += 1
    res[num < 1] = 1
    num[num <= 1] = 1
    num[num > 1] = 4
    return torch.div(res, num)


class _FirstChannel(torch.nn.Module):
    """Stub network: ``[B,64,T,T] -> [B,1,T,T]``, the first input channel."""

    def forward(self, inputs):
        return inputs[:, :1]


class _ConvBN(torch.nn.Module):
    """Small 64-channel network with one BatchNorm carrying non-trivial running statistics."""

    def __init__(self, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.conv = torch.nn.Conv2d(64, 4, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(4)
        self.head = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
            self.bn.running_mean.copy_(torch.randn(4, generator=generator))
            self.bn.running_var.copy_(torch.rand(4, generator=generator) + 0.5)
            self.bn.num_batches_tracked.fill_(7)
        self.eval()

    def forward(self, inputs):
        return self.head(torch.relu(self.bn(self.conv(inputs))))


def _historical_predictor(model, *, artifact_id=AGE_HISTORICAL_ARTIFACT_ID, promoted=True, provisional=False, config=None):
    metadata = {
        "schema_version": "branch.models.artifact/v1",
        "artifact_id": artifact_id,
        "target_base": "unknown",
        "age_target_profile": "stored_scalar_v1",
        "support_rule": "none",
        "provisional": provisional,
        "promoted": promoted,
        "historical_numerical_equivalence": False,
        "historical_reference_expected_case_count": 33,
        "historical_reference_valid_case_count": 31,
        "calibration": {"support_temperature": 1.0, "age_temperature": 1.0, "support_threshold": 0.5},
    }
    return AgePredictor(
        model=model,
        device="cpu",
        config=historical_age_config() if config is None else config,
        checkpoint_metadata=metadata,
    )


def _metadata(frame_count: int) -> AgeSequenceMetadata:
    return AgeSequenceMetadata(
        sequence_id="historical-runtime-fixture",
        frame_indices=np.arange(frame_count),
        storage_axes="TYX",
        axis_assertion_verified=True,
        sampling_verified=False,
        registration_state="registered",
    )


def _core(model, window, *, tile_size, margin, batch=1, device="cpu"):
    rows, _ = _starts_legacy(window.shape[-2], tile_size, margin)
    columns, _ = _starts_legacy(window.shape[-1], tile_size, margin)
    groups = -(-(len(rows) * len(columns)) // batch)
    logits, completed = _historical_predict_window_scalar(
        model,
        window,
        device,
        tile_size=tile_size,
        margin=margin,
        coefficient=5,
        tile_batch_size=batch,
        progress=None,
        should_cancel=None,
        completed_offset=0,
        total_units=groups,
        source_frame=63,
        phase="test",
    )
    return logits["scalar"], completed


def _state_bytes(model) -> bytes:
    state = model.state_dict()
    return b"".join(key.encode() + state[key].detach().cpu().contiguous().numpy().tobytes() for key in sorted(state))


def _torch_flags():
    return {
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "num_threads": torch.get_num_threads(),
        "grad_enabled": torch.is_grad_enabled(),
        "inference_mode": torch.is_inference_mode_enabled(),
    }


def _uint32(array) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


# ----------------------------------------------------------------------------------------------
# 1-14: CPU unit tests without data or model
# ----------------------------------------------------------------------------------------------


class HistoricalRuntimeUnitTests(unittest.TestCase):
    def test_01_ramp_is_the_literal_arange_with_trim(self):
        for margin in (2, 4, 40, 100):
            literal = torch.arange(-1, 1 + 2 / (margin - 1), 2 / (margin - 1))
            if literal[-2] == 1:
                literal = literal[:-1]
            ramp = _historical_ramp(margin)
            self.assertEqual(ramp.numel(), margin)
            self.assertEqual(ramp.dtype, torch.float32)
            self.assertTrue(torch.equal(ramp, literal))
        self.assertTrue(torch.equal(_historical_ramp(2), torch.tensor([-1.0, 1.0])))

    def test_02_hand_computed_weights_tile_4_margin_2(self):
        w = [S0, S1, S1, S0]
        free = _historical_sigmoid_weight(4, 2, 5, up=False, down=False, left=False, right=False)
        self.assertEqual(tuple(free.shape), (1, 1, 4, 4))
        self.assertEqual(free.dtype, torch.float32)
        for r in range(4):
            for c in range(4):
                self.assertAlmostEqual(float(free[0, 0, r, c]), (w[r] + w[c]) / 4, delta=1e-7)
        self.assertAlmostEqual(float(free[0, 0, 0, 0]), 0.0033464, delta=1e-7)
        self.assertAlmostEqual(float(free[0, 0, 1, 1]), 0.4966536, delta=1e-7)
        sig = torch.sigmoid(torch.tensor([-1.0, 1.0]) * 5)
        wf = torch.stack([sig[0], sig[1], sig[1], sig[0]])
        self.assertTrue(torch.equal(free[0, 0], (wf[None, :] + wf[:, None]) / 4))
        corner = _historical_sigmoid_weight(4, 2, 5, up=True, down=False, left=True, right=False)
        self.assertEqual(float(corner[0, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(corner[0, 0, 3, 3]), 2 * S0 / 4, delta=1e-7)
        self.assertEqual(float(corner[0, 0, 3, 3]), float((sig[0] + sig[0]) / 4))

    def test_03_legacy_geometry_by_hand(self):
        rows, padded_rows = _starts_legacy(1007, 256, 100)
        columns, padded_columns = _starts_legacy(461, 256, 100)
        self.assertEqual(rows, [0, 156, 312, 468, 624, 780, 936])
        self.assertEqual(columns, [0, 156, 312])
        self.assertEqual((padded_rows, padded_columns), (1192, 568))
        rows, padded_rows = _starts_legacy(800, 256, 40)
        columns, padded_columns = _starts_legacy(384, 256, 40)
        self.assertEqual(rows, [0, 216, 432, 648])
        self.assertEqual(columns, [0, 216])
        self.assertEqual((padded_rows, padded_columns), (904, 472))
        planes = [t - 63 for t, _, _ in COHORT]
        per_plane = [historical_tile_unit_count(1, y, x) for _, y, x in COHORT]
        self.assertEqual(tuple(per_plane), COHORT_TILES_PER_PLANE)
        self.assertEqual(sum(planes), 3950)
        self.assertEqual(sum(historical_tile_unit_count(t - 63, y, x) for t, y, x in COHORT), 137221)

    def test_04_legacy_data_treatment_by_hand(self):
        window = np.zeros((64, 2, 2), dtype=np.uint8)
        window[:, 0, 0], window[:, 0, 1], window[:, 1, 0], window[:, 1, 1] = 0, 51, 102, 255
        result = legacy_data_treatment(window)
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result[0, 0, 0], 0.0)
        self.assertEqual(result[0, 0, 1], 0.2 / (1 + 1e-10))
        self.assertEqual(result[0, 1, 0], 0.4 / (1 + 1e-10))
        self.assertEqual(result[0, 1, 1], 1 / (1 + 1e-10))
        zeros = legacy_data_treatment(np.zeros((64, 3, 3), dtype=np.uint8))
        self.assertTrue(np.array_equal(zeros, np.zeros((64, 3, 3))))
        floats = np.random.RandomState(3).uniform(0, 200, size=(64, 5, 4))
        expected = floats / 255.0
        expected = expected / (np.max(expected) + 1e-10)
        self.assertTrue(np.array_equal(legacy_data_treatment(floats).view(np.uint64), expected.view(np.uint64)))
        for seed, maximum in ((0, 255), (1, 200), (2, 1)):
            rng = np.random.RandomState(seed)
            window = rng.randint(0, maximum + 1, size=(64, 7, 9)).astype(np.uint8)
            window[0, 0, 0] = maximum
            literal = window / 255.0
            literal = literal / (np.max(literal) + 1e-10)
            fast = legacy_data_treatment(window)
            self.assertEqual(literal.dtype, np.float64)
            self.assertEqual(fast.dtype, np.float64)
            self.assertTrue(np.array_equal(fast.view(np.uint64), literal.view(np.uint64)), (seed, maximum))

    def test_05_stitching_with_a_stub_network(self):
        stub = _FirstChannel().eval()
        constant = legacy_data_treatment(np.full((64, 6, 6), 255, dtype=np.uint8))
        self.assertEqual(np.float32(constant[0, 0, 0]), np.float32(1.0))
        result, completed = _core(stub, constant, tile_size=4, margin=2)
        self.assertEqual(completed, 9)
        sig = torch.sigmoid(torch.tensor([-1.0, 1.0]) * 5).numpy()
        s0, s1 = np.float32(sig[0]), np.float32(sig[1])
        ramp = np.array([s0, s1], dtype=np.float32)
        hand = np.zeros((8, 8), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                up, down, left, right = i == 0, i == 2, j == 0, j == 2
                res = np.zeros((4, 4), dtype=np.float32)
                num = np.zeros((4, 4), dtype=np.float32)
                if not left:
                    res[:, :2] += ramp[None, :]
                    num[:, :2] += 1
                if not right:
                    res[:, 2:] += ramp[::-1][None, :]
                    num[:, 2:] += 1
                if not up:
                    res[:2, :] += ramp[:, None]
                    num[:2, :] += 1
                if not down:
                    res[2:, :] += ramp[::-1][:, None]
                    num[2:, :] += 1
                res[num < 1] = 1
                num[num <= 1] = 1
                num[num > 1] = 4
                weight = res / num
                hand[2 * i : 2 * i + 4, 2 * j : 2 * j + 4] += np.float32(1.0) * weight
        self.assertEqual(result.shape, (1, 6, 6))
        self.assertTrue(np.array_equal(_uint32(result[0]), _uint32(hand[:6, :6])))
        rng = np.random.RandomState(11)
        for batch in (1, 5):
            window = rng.randint(0, 256, size=(64, 10, 13)).astype(np.uint8)
            normalized = legacy_data_treatment(window)
            ours, _ = _core(stub, normalized, tile_size=4, margin=2, batch=batch)
            literal = _literal_predict(
                lambda t: [stub(t)], torch.from_numpy(normalized)[None], (4, 4), (2, 2), (5, 5), batch, False
            )[0][0, :].numpy()
            self.assertEqual(ours.shape, literal.shape)
            self.assertTrue(np.array_equal(_uint32(ours), _uint32(literal)), batch)

    def test_06_batch_statistics_by_hand(self):
        bn = torch.nn.BatchNorm2d(1)
        with torch.no_grad():
            bn.weight.fill_(2.0)
            bn.bias.fill_(0.5)
            bn.running_mean.fill_(10.0)
            bn.running_var.fill_(100.0)
        bn.eval()
        mean, var, tracked = bn.running_mean, bn.running_var, bn.num_batches_tracked
        tracked_value = int(tracked)
        tile = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        with torch.no_grad():
            output = _batch_statistics_forward(bn, tile)
            eval_output = bn(tile)
        x = np.array([1.0, 2.0, 3.0, 4.0])
        expected = (x - 2.5) / np.sqrt(1.25 + 1e-5) * 2 + 0.5
        np.testing.assert_allclose(output.flatten().numpy(), expected, rtol=0, atol=1e-5)
        np.testing.assert_allclose(expected, [-2.18327, -0.39442, 1.39442, 3.18327], rtol=0, atol=1e-5)
        self.assertAlmostEqual(float(eval_output[0, 0, 0, 0]), -1.3, delta=1e-5)
        self.assertIs(bn.running_mean, mean)
        self.assertIs(bn.running_var, var)
        self.assertIs(bn.num_batches_tracked, tracked)
        self.assertTrue(torch.equal(mean, torch.tensor([10.0])))
        self.assertTrue(torch.equal(var, torch.tensor([100.0])))
        self.assertEqual(int(tracked), tracked_value)
        self.assertFalse(bn.training)

    def test_07_each_tile_is_normalized_alone(self):
        model = _ConvBN()
        window = legacy_data_treatment(np.random.RandomState(5).randint(0, 256, size=(64, 2, 4)).astype(np.uint8))
        seen = []
        handle = model.register_forward_hook(lambda _m, inputs, output: seen.append((inputs[0].clone(), output.clone())))
        try:
            _, completed = _core(model, window, tile_size=4, margin=2, batch=1)
        finally:
            handle.remove()
        self.assertEqual(completed, 2)
        self.assertEqual(len(seen), 2)
        with torch.no_grad():
            for tile, output in seen:
                self.assertEqual(tile.shape[0], 1)
                self.assertTrue(torch.equal(_batch_statistics_forward(model, tile), output))
            both = _batch_statistics_forward(model, torch.cat([seen[0][0], seen[1][0]]))
        self.assertFalse(torch.equal(both[:1], seen[0][1]))

    def test_08_model_state_and_flags_unchanged(self):
        model = _ConvBN()
        before = _state_bytes(model)
        flags = [module.training for module in model.modules()]
        window = legacy_data_treatment(np.random.RandomState(6).randint(0, 256, size=(64, 9, 7)).astype(np.uint8))
        _core(model, window, tile_size=4, margin=2, batch=1)
        self.assertEqual(_state_bytes(model), before)
        self.assertEqual([module.training for module in model.modules()], flags)
        self.assertEqual(int(model.bn.num_batches_tracked), 7)

    def test_09_forward_count_of_the_locked_profile(self):
        stub = _FirstChannel()
        predictor = _historical_predictor(stub)
        batches = []
        handle = stub.register_forward_pre_hook(lambda _m, inputs: batches.append(int(inputs[0].shape[0])))
        try:
            window = np.random.RandomState(9).randint(0, 256, size=(64, 300, 300)).astype(np.uint8)
            output = predict_historical_age_scalar(window, predictor=predictor, runtime=HISTORICAL_RUNTIME_PROFILE)
        finally:
            handle.remove()
        self.assertEqual(output.shape, (300, 300))
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(batches, [1, 1, 1, 1])
        self.assertEqual(historical_tile_unit_count(1, 300, 300), 4)

    def test_10_locking_and_errors(self):
        settings = HistoricalRuntimeConfig()
        self.assertEqual(settings.to_dict()["profile"], HISTORICAL_RUNTIME_PROFILE)
        alternatives = {
            "profile": SAFE_EVAL_RUNTIME_PROFILE, "tile_size": 160, "margin": 40, "blend_coefficient": 5.0,
            "tile_batch_size": 5, "batchnorm": "eval", "padding": "reflect", "normalization": "legacy_window_max_v1",
            "stitching": "normalized", "dummy_forward": True,
        }
        for name, value in alternatives.items():
            with self.assertRaises(ValueError, msg=name):
                HistoricalRuntimeConfig(**{name: value})
        self.assertEqual(AGE_RUNTIME_PROFILES, (SAFE_EVAL_RUNTIME_PROFILE, HISTORICAL_RUNTIME_PROFILE))
        stub = _FirstChannel()
        predictor = _historical_predictor(stub)
        window = np.zeros((64, 8, 8), dtype=np.uint8)
        frames = np.zeros((64, 8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            predict_historical_age_scalar(window, predictor=predictor, runtime="historical")
        with self.assertRaises(ValueError):
            estimate_age_movie(frames, predictor=predictor, metadata=_metadata(64), runtime="unknown_profile")
        other = _historical_predictor(_FirstChannel(), artifact_id="another_artifact")
        with self.assertRaises(ArtifactIntegrityError):
            predict_historical_age_scalar(window, predictor=other, runtime=HISTORICAL_RUNTIME_PROFILE)
        with self.assertRaises(ValueError):
            estimate_age_movie(frames, predictor=other, metadata=_metadata(64), runtime=HISTORICAL_RUNTIME_PROFILE)
        payload = AgeConfig().to_dict()
        payload["model"].update({"architecture": "legacy_scalar_unet", "base_channels": 4})
        payload["tiling"].update({"tile_size": 16, "overlap": 4})
        non_historical = _historical_predictor(_FirstChannel(), config=AgeConfig.from_dict(payload))
        with self.assertRaises(ValueError):
            estimate_age_movie(frames, predictor=non_historical, metadata=_metadata(64), runtime=HISTORICAL_RUNTIME_PROFILE)
        non_scalar = _historical_predictor(_FirstChannel(), config=tiny_config())
        self.assertEqual(non_scalar.config.model.head_kind, "two_head")
        with self.assertRaises(ValueError):
            estimate_age_movie(frames, predictor=non_scalar, metadata=_metadata(64), runtime=HISTORICAL_RUNTIME_PROFILE)
        # Reverse survival runs with the historical runtime since 2026-12-10 (see the
        # reverse test below); the stability field, a mean of the two directions, does not.
        long_frames = np.zeros((127, 8, 8), dtype=np.uint8)
        stability = historical_age_config().to_dict()
        stability["inference"].update({"include_reverse": True, "include_stability": True})
        with self.assertRaisesRegex(ValueError, "does not compute the stability field"):
            estimate_age_movie(long_frames, predictor=predictor, metadata=_metadata(127),
                               config=AgeConfig.from_dict(stability), runtime=HISTORICAL_RUNTIME_PROFILE)
        before = _torch_flags()
        predict_historical_age_scalar(np.full((64, 8, 8), 7, dtype=np.uint8), predictor=predictor, runtime=HISTORICAL_RUNTIME_PROFILE)
        estimate_age_window(frames, predictor=predictor, metadata=_metadata(64), runtime=HISTORICAL_RUNTIME_PROFILE)
        self.assertEqual(_torch_flags(), before)

    def test_11_default_runtime_unchanged(self):
        predictor = _historical_predictor(_ConvBN())
        window = np.random.RandomState(12).randint(0, 256, size=(64, 300, 300)).astype(np.uint8)
        ours = predict_historical_age_scalar(window, predictor=predictor)
        normalized = legacy_window_max(window, predictor.config.preprocessing)
        logits, _ = _predict_window_logits(
            predictor.model, normalized, predictor.config, "cpu", progress=None, should_cancel=None, completed_offset=0,
            total_units=tile_unit_count(1, 300, 300, predictor.config.tiling), source_frame=63, phase="historical_release_inference",
        )
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(logits["scalar"][0])))
        frames = np.random.RandomState(13).randint(0, 256, size=(65, 20, 24)).astype(np.uint8)
        result = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(65))
        self.assertNotIn("historical_runtime", result.run_manifest)
        self.assertEqual(result.run_manifest["runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)
        self.assertIs(result.run_manifest["runtime_promoted"], True)
        self.assertNotIn("historical_runtime_sha256", result.run_manifest)
        self.assertEqual(
            set(result.run_manifest),
            {"schema_version", "config", "config_sha256", "checkpoint", "runtime", "stability_confidence_rule", "stability_censoring_rule",
             "runtime_profile", "runtime_promoted"},
        )
        self.assertEqual(
            set(result.warnings),
            {
                "artificial_target_base_unknown",
                "newborn_support_not_verified",
                "stabilized_runtime_not_historical_reproduction",
                "incomplete_historical_reference_set",
                "sampling_contiguity_asserted_not_verified",
                "scalar_legacy_one_based_display_conversion_is_diagnostic",
            },
        )

    def test_12_movie_with_the_historical_runtime(self):
        predictor = _historical_predictor(_ConvBN())
        frames = np.random.RandomState(14).randint(0, 256, size=(66, 20, 24)).astype(np.uint8)
        result = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(66), runtime=HISTORICAL_RUNTIME_PROFILE)
        self.assertEqual(result.age_frames.shape, (3, 20, 24))
        for k in range(3):
            scalar = predict_historical_age_scalar(frames[k : k + 64], predictor=predictor, runtime=HISTORICAL_RUNTIME_PROFILE)
            field, _ = _field_from_logits({"scalar": scalar[None]}, predictor, predictor.config, 63 + k, None)
            self.assertTrue(np.array_equal(_uint32(result.forward.values[k]), _uint32(field.values[0])))
            self.assertTrue(np.array_equal(result.forward.validity_mask[k], field.validity_mask[0]))
            self.assertTrue(np.array_equal(result.forward.capped_mask[k], field.capped_mask[0]))
            self.assertTrue(np.array_equal(result.forward.birth_frame_map[k], field.birth_frame_map[0], equal_nan=True))
        manifest = result.run_manifest
        expected_block = dict(HistoricalRuntimeConfig().to_dict())
        block = manifest["historical_runtime"]
        for key, value in expected_block.items():
            self.assertEqual(block[key], value)
        self.assertIs(block["promoted"], False)
        self.assertEqual(sorted(block["safe_contract_fields_not_applied"]),
                         ["config.preprocessing", "config.tiling", "runtime.memory_estimate_bytes"])
        self.assertEqual(manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
        canonical = json.dumps(HistoricalRuntimeConfig().to_dict(), sort_keys=True, separators=(",", ":"))
        self.assertEqual(manifest["historical_runtime_sha256"], hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        self.assertIn("historical_runtime_not_promoted", result.warnings)
        self.assertIn("historical_runtime_batch_composition_dependent", result.warnings)
        self.assertNotIn("stabilized_runtime_not_historical_reproduction", result.warnings)
        self.assertNotIn("historical_runtime_reverse_not_covered_by_validation", result.warnings)
        self.assertIsNone(result.reverse_survival)

    def test_12b_reverse_with_the_historical_runtime(self):
        """Reverse survival is the forward inference of the time-reversed movie, flipped back.

        Both directions must run the historical runtime: a reverse pass left on the
        safe runtime would return other values without any error.
        """
        # The stub returns the first channel of its input, so the fields are not empty:
        # with the small random network every raw output is negative and every field is zero.
        predictor = _historical_predictor(_FirstChannel())
        frames = np.random.RandomState(16).randint(1, 256, size=(67, 20, 24)).astype(np.uint8)
        import branch.age.inference as inference_module

        calls = []
        original = inference_module._forward_field

        def recording(*args, **kwargs):
            calls.append((kwargs.get("phase"), kwargs.get("runtime")))
            return original(*args, **kwargs)

        with patch("branch.age.inference._forward_field", side_effect=recording):
            result = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(67), include_reverse=True,
                                        runtime=HISTORICAL_RUNTIME_PROFILE)
        self.assertEqual(calls, [("forward_inference", HISTORICAL_RUNTIME_PROFILE),
                                 ("reverse_inference", HISTORICAL_RUNTIME_PROFILE)])
        forward_only = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(67), runtime=HISTORICAL_RUNTIME_PROFILE)
        on_reversed = estimate_age_movie(np.ascontiguousarray(frames[::-1]), predictor=predictor, metadata=_metadata(67),
                                         runtime=HISTORICAL_RUNTIME_PROFILE)
        reverse = result.reverse_survival
        self.assertEqual(reverse.kind, "reverse_survival")
        self.assertEqual(reverse.values.shape, (4, 20, 24))
        self.assertEqual(reverse.source_frame_indices.tolist(), [0, 1, 2, 3])
        self.assertGreater(float(reverse.validity_mask.mean()), 0.5)
        self.assertGreater(len(np.unique(reverse.values)), 10)
        self.assertTrue(np.array_equal(_uint32(reverse.values), _uint32(on_reversed.forward.values[::-1])))
        self.assertTrue(np.array_equal(reverse.validity_mask, on_reversed.forward.validity_mask[::-1]))
        self.assertTrue(np.array_equal(reverse.capped_mask, on_reversed.forward.capped_mask[::-1]))
        self.assertIsNone(reverse.birth_frame_map)
        # The forward field is the one of a forward-only run.
        self.assertTrue(np.array_equal(_uint32(result.forward.values), _uint32(forward_only.forward.values)))
        self.assertIsNone(result.stability)
        self.assertEqual(result.run_manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
        self.assertIn("historical_runtime_reverse_not_covered_by_validation", result.warnings)
        # The warning belongs to the historical runtime only. (The stub has no BatchNorm, so
        # the two runtimes give the same values here; which runtime each pass ran is checked
        # above, on the calls themselves.)
        safe = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(67), include_reverse=True,
                                  runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertNotIn("historical_runtime_reverse_not_covered_by_validation", safe.warnings)

    def test_13_command_line(self):
        infer = next(action for action in build_parser()._actions if action.dest == "command").choices["infer"]
        runtime = next(action for action in infer._actions if action.dest == "runtime")
        self.assertEqual(tuple(runtime.choices), AGE_RUNTIME_PROFILES)
        self.assertIsNone(runtime.default)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            tifffile.imwrite(
                str(movie), np.random.RandomState(15).randint(0, 256, size=(64, 8, 8)).astype(np.uint8), metadata={"axes": "QYX"}
            )
            refused = (
                ["--model", "some-model"],
                ["--checkpoint", str(root / "model.pth")],
                ["--artifact", "age-default", "--stability"],
                ["--artifact", "age-default", "--reverse", "--stability"],
                ["--artifact", "age-default", "--config", str(root / "override.json")],
            )
            for extra in refused:
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        main(["infer", str(movie), *extra, "--runtime", HISTORICAL_RUNTIME_PROFILE, "--axes", "TYX",
                              "--output", str(root / "refused")])
                self.assertEqual(caught.exception.code, 2, extra)
            predictor = _historical_predictor(_ConvBN())
            for profile, name in ((HISTORICAL_RUNTIME_PROFILE, "rt"), (None, "default")):
                arguments = ["infer", str(movie), "--artifact", "age-default", "--axes", "TYX", "--output", str(root / name)]
                if profile is not None:
                    arguments += ["--runtime", profile]
                stdout = io.StringIO()
                with patch("branch.age.cli.load_age_artifact", return_value=predictor):
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                        code = main(arguments)
                self.assertEqual(code, 0)
                manifest = json.loads((root / name / "run_manifest.json").read_text(encoding="utf-8"))
                response = json.loads(stdout.getvalue())
                if profile is None:
                    self.assertNotIn("historical_runtime", manifest)
                    self.assertEqual(manifest["runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)
                    self.assertIs(manifest["runtime_promoted"], True)
                    self.assertEqual(response["runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)
                    self.assertIs(response["runtime_promoted"], True)
                else:
                    self.assertEqual(manifest["historical_runtime"]["profile"], HISTORICAL_RUNTIME_PROFILE)
                    self.assertIs(manifest["historical_runtime"]["promoted"], False)
                    self.assertEqual(manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
                    self.assertIs(manifest["runtime_promoted"], False)
                    self.assertIs(response["runtime_promoted"], False)
                    self.assertEqual(manifest["historical_runtime_sha256"], HistoricalRuntimeConfig().sha256)
                    self.assertIn("runtime.memory_estimate_bytes", manifest["historical_runtime"]["safe_contract_fields_not_applied"])
                    self.assertEqual(response["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
            # --reverse is accepted with the historical runtime and writes the reverse field.
            stdout = io.StringIO()
            with patch("branch.age.cli.load_age_artifact", return_value=predictor):
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    code = main(["infer", str(movie), "--artifact", "age-default", "--axes", "TYX", "--reverse",
                                 "--runtime", HISTORICAL_RUNTIME_PROFILE, "--output", str(root / "reverse")])
            self.assertEqual(code, 0)
            manifest = json.loads((root / "reverse" / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
            self.assertEqual(manifest["reverse_survival"]["kind"], "reverse_survival")
            self.assertIsNone(manifest["stability"])
            self.assertIn("historical_runtime_reverse_not_covered_by_validation", json.loads(stdout.getvalue())["warnings"])

    def test_14_historical_runtime_config_is_not_part_of_age_config(self):
        expected_keys = {"schema_version", "preprocessing", "model", "tiling", "inference", "training", "evaluation"}
        for config in (AgeConfig(), historical_age_config()):
            self.assertEqual(set(config.to_dict()), expected_keys)
            self.assertNotIn(HISTORICAL_RUNTIME_PROFILE, json.dumps(config.to_dict()))
        self.assertEqual(AgeConfig().sha256, "7b8d6dc8b18a3b8a8d0a84db020fced6ac9e8fc6ca07dbe1c2ddfa48b3fda90a")
        self.assertEqual(historical_age_config().sha256, "9a651d30fda09a71496538e06fd9b59aac6db320defcc36f7a204023423b5cb4")


# ----------------------------------------------------------------------------------------------
# 15: CUDA equivalence on random tensors
# ----------------------------------------------------------------------------------------------


def _skip_unless_cuda_runs(test) -> None:
    """Skip when the installed PyTorch build cannot run on this graphics card.

    ``torch.cuda.is_available()`` is true for a card the build has no kernels
    for (a recent card with an older build); the first operation then fails.
    """
    try:
        (torch.zeros(1, device="cuda") + 1).item()
    except RuntimeError as exc:
        test.skipTest(f"this PyTorch build cannot run on this graphics card: {str(exc).splitlines()[0]}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class HistoricalRuntimeCudaTests(unittest.TestCase):
    def test_15_batch_statistics_equal_training_mode_on_cuda(self):
        _skip_unless_cuda_runs(self)
        torch.manual_seed(0)
        model = HistoricalResNet50Scalar(historical_age_config().model)
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.running_mean.copy_(torch.randn(module.running_mean.shape, generator=generator) * 0.5)
                    module.running_var.copy_(torch.rand(module.running_var.shape, generator=generator) + 0.5)
        model = model.to("cuda").eval()
        reference = copy.deepcopy(model).train(True)
        before = _state_bytes(model)
        tiles = torch.rand((2, 64, 256, 256), generator=generator)
        with torch.no_grad():
            for k in range(2):
                tile = tiles[k : k + 1].to("cuda")
                self.assertTrue(torch.equal(_batch_statistics_forward(model, tile), reference(tile)), k)
            self.assertTrue(torch.equal(_batch_statistics_forward(model, tiles.to("cuda")), reference(tiles.to("cuda"))))
        window = legacy_data_treatment(np.random.RandomState(16).randint(0, 256, size=(64, 300, 300)).astype(np.uint8))
        ours, completed = _core(model, window, tile_size=256, margin=100, batch=1, device="cuda")
        self.assertEqual(completed, 4)
        with torch.no_grad():
            literal = _literal_predict(
                lambda t: [reference(t)], torch.from_numpy(window)[None], (256, 256), (100, 100), (5, 5), 1, True
            )[0][0, :].numpy()
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(literal)))
        self.assertEqual(_state_bytes(model), before)
        self.assertFalse(any(module.training for module in model.modules()))


# ----------------------------------------------------------------------------------------------
# 16-20: opt-in oracle tests, pinned to the recorded platform and sealed run folders
# ----------------------------------------------------------------------------------------------

ORACLE_ENV = "BRANCH_AGE_RUN_HISTORICAL_RUNTIME_ORACLE"
HR_RUN = "validation_reconciliation/20261027T074314Z_d30-age-hr-runtime_01"
A1_RUN = "validation_reconciliation/20261026T150202Z_d10-a1a4-age_01"
SYNTHETIC_CASE = "48_2024_06_12_14_47_35_base_state_new_branches_age_branch_id_3_64.tif"
ORACLE_FILES = {
    "e3_syn_cuda": (f"{HR_RUN}/results/synthetic/e3_syn_cuda.tif", "3b823a0f517e64593fffb3868f714a119af5d90a81db31e00bf00309eff50ff8"),
    "e3_syn_cpu": (f"{HR_RUN}/results/synthetic/e3_syn_cpu.tif", "7178ecf89870aae8669df843b6e6f2c46f25568d23982f4ab67a2cea138c0c94"),
    "e0_syn_cuda": (f"{HR_RUN}/results/synthetic/e0_syn_cuda.tif", "0ae2a80e6868189aad2344c4dee9c76801e2469e3b1eac33e62ebd74b057cadb"),
    "e0_syn_cpu": (f"{HR_RUN}/results/synthetic/e0_syn_cpu.tif", "74e502bfa1fa068deaf77e746d80ff76a729fb391b5bb7adc85b103be24a6915"),
    "e3_chunk0": (f"{HR_RUN}/results/arms/E3/CI_231123_m1/chunks/E3_0000_0010.npy",
                  "6e78d41a438d082e0fe4a020483d7981c191fc4277947710c21bfda088388473"),
    "p2_chunk0": (f"{A1_RUN}/results/a1/p2/CI_231123_m1/chunks/p2_0000_0010.npy",
                  "e8c958679200465c02e7eec080a99b2f268bad0ff362ac0b4cb37869a4b1ca5b"),
}
DATASET_FILES = {
    "synthetic_image": ("age_training", f"test/image/{SYNTHETIC_CASE}", "eb79d081493486034e16143b4e535188ad2e1c877e689a06c8316e0a03e164c2"),
    "movie_ci_231123_m1": ("age_validation_real", "class_I/23.11.23 221NG overnight 30s Roper_movie-1/movie_dt60s_ij_sift.tif",
                           "687f8c75a6310a6117a8d439e43abf9544fe824ca26b0bddb3ee65051857b34c"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _cuda_platform_reason():
    if not torch.cuda.is_available():
        return "CUDA is not available"
    observed = (torch.cuda.get_device_name(0), tuple(torch.cuda.get_device_capability(0)), torch.__version__, torch.backends.cudnn.version())
    if observed != ("Quadro RTX 5000", (7, 5), "2.5.1+cu121", 90100):
        return f"CUDA oracle pinned to Quadro RTX 5000 (7,5), torch 2.5.1+cu121, cuDNN 90100; observed {observed}"
    return None


def _cpu_platform_reason():
    observed = (torch.backends.cpu.get_cpu_capability(), torch.get_num_threads())
    if observed != ("AVX2", 6):
        return f"CPU oracle pinned to capability AVX2 with 6 threads; observed {observed}"
    return None


@unittest.skipUnless(os.environ.get(ORACLE_ENV) == "1", f"opt-in oracle: set {ORACLE_ENV}=1 (recorded platform and sealed runs)")
class HistoricalRuntimeOracleTests(unittest.TestCase):
    predictors = {}

    @classmethod
    def setUpClass(cls):
        from branch.shared.paths import repository_root, resolve_dataset

        value = os.environ.get("VALIDATION_OUTPUT_ROOT")
        output_root = Path(value).expanduser().resolve() if value else (repository_root() / "data" / "outputs").resolve()
        cls.paths, cls.problems = {}, []
        for name, (relative, expected) in ORACLE_FILES.items():
            path = output_root.joinpath(*relative.split("/"))
            cls.paths[name] = path
            if not path.is_file():
                cls.problems.append(f"missing oracle file {path}")
            elif _sha256(path) != expected:
                cls.problems.append(f"oracle file hash mismatch {path}")
        for name, (key, relative, expected) in DATASET_FILES.items():
            try:
                path = resolve_dataset(key).joinpath(*relative.split("/"))
            except Exception as exc:  # a missing dataset is a failure under the opt-in variable
                cls.problems.append(f"dataset {key}: {exc}")
                continue
            cls.paths[name] = path
            if not path.is_file():
                cls.problems.append(f"missing input {path}")
            elif _sha256(path) != expected:
                cls.problems.append(f"input hash mismatch {path}")

    def setUp(self):
        if self.problems:
            self.fail("; ".join(self.problems))

    def _predictor(self, device):
        from branch.age.portable import load_age_artifact

        if device not in self.predictors:
            self.predictors[device] = load_age_artifact("age-default", device=device)
        return self.predictors[device]

    def _image(self):
        image = np.asarray(tifffile.imread(str(self.paths["synthetic_image"])))
        self.assertEqual((image.shape, image.dtype), ((64, 800, 384), np.dtype(np.float64)))
        return image

    def _frames(self):
        from branch.age.io import load_tiff_sequence

        frames, _ = load_tiff_sequence(self.paths["movie_ci_231123_m1"], axes="TYX", registration_state="unknown", sequence_id="CI_231123_m1")
        return frames

    def _oracle_tif(self, name):
        return np.asarray(tifffile.imread(str(self.paths[name])))

    def _tester_recipe(self, device):
        predictor = self._predictor(device)
        batches = []
        handle = predictor.model.register_forward_pre_hook(lambda _m, inputs: batches.append(int(inputs[0].shape[0])))
        try:
            logits, completed = _historical_predict_window_scalar(
                predictor.model, legacy_data_treatment(self._image()), device, tile_size=256, margin=40, coefficient=5,
                tile_batch_size=5, progress=None, should_cancel=None, completed_offset=0, total_units=2, source_frame=63, phase="oracle",
            )
        finally:
            handle.remove()
        self.assertEqual(completed, 2)
        self.assertEqual(batches, [5, 3])
        return logits["scalar"][0]

    def test_16_tester_recipe_cuda_equals_e3_syn_cuda(self):
        reason = _cuda_platform_reason()
        if reason:
            self.skipTest(reason)
        self.assertTrue(np.array_equal(_uint32(self._tester_recipe("cuda")), _uint32(self._oracle_tif("e3_syn_cuda"))))

    def test_17_tester_recipe_cpu_equals_e3_syn_cpu(self):
        reason = _cpu_platform_reason()
        if reason:
            self.skipTest(reason)
        self.assertTrue(np.array_equal(_uint32(self._tester_recipe("cpu")), _uint32(self._oracle_tif("e3_syn_cpu"))))

    def test_18_historical_runtime_ci_231123_m1_planes_0_9_equal_e3(self):
        reason = _cuda_platform_reason()
        if reason:
            self.skipTest(reason)
        predictor = self._predictor("cuda")
        frames = self._frames()
        ours = np.stack([
            predict_historical_age_scalar(frames[i : i + 64], predictor=predictor, runtime=HISTORICAL_RUNTIME_PROFILE) for i in range(10)
        ])
        oracle = np.load(self.paths["e3_chunk0"], allow_pickle=False)
        self.assertEqual(ours.shape, oracle.shape)
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(oracle)))

    def test_19_default_runtime_cuda_equals_a1_p2_and_e0_syn_cuda(self):
        reason = _cuda_platform_reason()
        if reason:
            self.skipTest(reason)
        predictor = self._predictor("cuda")
        frames = self._frames()
        ours = np.stack([
            predict_historical_age_scalar(frames[i : i + 64], predictor=predictor, runtime=SAFE_EVAL_RUNTIME_PROFILE) for i in range(10)
        ])
        oracle = np.load(self.paths["p2_chunk0"], allow_pickle=False)
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(oracle)))
        synthetic = predict_historical_age_scalar(self._image(), predictor=predictor, runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertTrue(np.array_equal(_uint32(synthetic), _uint32(self._oracle_tif("e0_syn_cuda"))))

    def test_20_default_runtime_cpu_equals_e0_syn_cpu(self):
        reason = _cpu_platform_reason()
        if reason:
            self.skipTest(reason)
        synthetic = predict_historical_age_scalar(self._image(), predictor=self._predictor("cpu"), runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertTrue(np.array_equal(_uint32(synthetic), _uint32(self._oracle_tif("e0_syn_cpu"))))

    def test_21_default_runtime_ci_231123_m1_planes_0_9_equal_e3(self):
        reason = _cuda_platform_reason()
        if reason:
            self.skipTest(reason)
        predictor = self._predictor("cuda")
        self.assertEqual(predictor.checkpoint_metadata.get("default_runtime_profile"), HISTORICAL_RUNTIME_PROFILE)
        frames = self._frames()
        ours = np.stack([predict_historical_age_scalar(frames[i : i + 64], predictor=predictor) for i in range(10)])
        oracle = np.load(self.paths["e3_chunk0"], allow_pickle=False)
        self.assertEqual(ours.shape, oracle.shape)
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(oracle)))

    def test_22_default_movie_on_frames_0_72_is_the_display_conversion_of_e3(self):
        reason = _cuda_platform_reason()
        if reason:
            self.skipTest(reason)
        predictor = self._predictor("cuda")
        frames = np.ascontiguousarray(self._frames()[:73])
        result = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(73))
        oracle = np.load(self.paths["e3_chunk0"], allow_pickle=False)
        self.assertEqual(result.age_frames.shape, (10, 1007, 461))
        for k in range(10):
            field, _ = _field_from_logits({"scalar": oracle[k][None]}, predictor, predictor.config, 63 + k, None)
            self.assertTrue(np.array_equal(_uint32(result.forward.values[k]), _uint32(field.values[0])), k)
            self.assertTrue(np.array_equal(result.forward.validity_mask[k], field.validity_mask[0]), k)
            self.assertTrue(np.array_equal(_uint32(result.forward.confidence_map[k]), _uint32(field.confidence_map[0])), k)
            self.assertTrue(np.array_equal(result.forward.capped_mask[k], field.capped_mask[0]), k)
            self.assertTrue(np.array_equal(result.forward.birth_frame_map[k], field.birth_frame_map[0], equal_nan=True), k)
        manifest = result.run_manifest
        self.assertEqual(manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
        self.assertIs(manifest["runtime_promoted"], True)
        self.assertIs(manifest["historical_runtime"]["promoted"], True)


if __name__ == "__main__":
    unittest.main()
