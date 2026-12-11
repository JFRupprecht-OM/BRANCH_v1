import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from skimage import morphology
import torch

from branch.seg.cli import main
from branch.seg.checkpoints import load_checkpoint, save_checkpoint
from branch.seg.data import PairedSegmentationDataset, discover_pairs
from branch.seg.evaluation import evaluate_supplied_predictions
from branch.seg.inference import postprocess_probability, predict_tiled
from branch.seg.models import create_model
from branch.seg.training import train, train_one_step
from branch.shared.tiff import write_tiff


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n_inputs = 1
        self.n_outputs = 1
        self.sigmoid = True
        self.layer = torch.nn.Conv2d(1, 1, 1)

    def forward(self, inputs):
        return [torch.sigmoid(self.layer(inputs))]


class IdentityModel(torch.nn.Module):
    def forward(self, inputs):
        return [inputs[:, :1]]


def _skip_unless_cuda_runs(test) -> None:
    """Skip when the installed PyTorch build cannot run on this graphics card.

    ``torch.cuda.is_available()`` is true for a card the build has no kernels
    for (a recent card with an older build); the first operation then fails.
    """
    try:
        (torch.zeros(1, device="cuda") + 1).item()
    except RuntimeError as exc:
        test.skipTest(f"this PyTorch build cannot run on this graphics card: {str(exc).splitlines()[0]}")


class NeuralFlowTests(unittest.TestCase):
    def test_reference_unet_model_creation(self):
        model = create_model('unet', n_inputs=1, n_outputs=1, sigmoid=True)
        with torch.no_grad():
            output = model(torch.zeros((1, 1, 16, 16)))[0]
        self.assertEqual(tuple(output.shape), (1, 1, 16, 16))

    def test_reference_resnet_cpu_construction_and_forward(self):
        model = create_model('resnet', n_inputs=1, n_outputs=1, sigmoid=True).eval()
        with torch.no_grad():
            output = model(torch.zeros((1, 1, 32, 32)))[0]
        self.assertEqual(tuple(output.shape), (1, 1, 32, 32))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_reference_resnet_cuda_forward_backward(self):
        _skip_unless_cuda_runs(self)
        model = create_model('resnet', n_inputs=1, n_outputs=1, sigmoid=True).cuda()
        source = torch.zeros((1, 1, 64, 64), device='cuda')
        target = torch.ones_like(source)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss = train_one_step(model, source, target, optimizer)
        self.assertTrue(np.isfinite(loss))

    def test_one_cpu_training_step_updates_parameters(self):
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before = model.layer.weight.detach().clone()
        loss = train_one_step(model, torch.ones((2, 1, 8, 8)), torch.zeros((2, 1, 8, 8)), optimizer)
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.layer.weight.detach()))

    def test_mock_tiled_inference_and_postprocessing(self):
        source = torch.linspace(0, 1, 35).reshape(1, 1, 5, 7)
        result = predict_tiled(IdentityModel(), source, patch_size=(8, 8), margin=(2, 2), batch_size=2)[0]
        self.assertEqual(tuple(result.shape), (1, 1, 5, 7))
        np.testing.assert_allclose(result.numpy(), source.numpy(), atol=1e-6)
        binary = postprocess_probability(result.numpy()[0, 0], 0.5)
        skeleton = postprocess_probability(result.numpy()[0, 0], 0.5, skeletonize=True)
        self.assertEqual(binary.dtype, np.bool_)
        self.assertTrue(np.all(skeleton <= binary))

    def test_supplied_prediction_evaluation_needs_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ground").mkdir()
            (root / "prediction").mkdir()
            target = np.zeros((8, 8), dtype=np.uint8)
            target[2:6, 3] = 1
            write_tiff(root / "ground" / "case.tif", target)
            write_tiff(root / "prediction" / "case.tif", target.astype(np.float32))
            metrics = evaluate_supplied_predictions(root / "ground", root / "prediction")
            self.assertEqual(metrics["segmentation"]["num_imgs"], 1)
            self.assertGreater(metrics["segmentation"]["dice_loss"], 0.999)

    def test_missing_checkpoint_preflight_is_actionable(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "image.tif"
            write_tiff(image, np.zeros((8, 8), dtype=np.uint8))
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                main(["infer", str(image), "--checkpoint", temporary])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("expected exactly one of model.pth or states_dicts.pth", stderr.getvalue())

    def test_checkpoint_save_uses_reference_filename_and_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = TinyModel()
            optimizer = torch.optim.AdamW(model.parameters())
            target = save_checkpoint(model, optimizer, temporary, 1, np.array([0.5]), 'unet')
            self.assertEqual(target.name, 'states_dicts.pth')
            checkpoint = torch.load(str(target), map_location='cpu', weights_only=False)
            self.assertEqual(checkpoint['model_choice'], 'unet')
            self.assertEqual(checkpoint['n_steps'], 1)
            self.assertEqual(checkpoint['checkpoint_version'], 2)
            self.assertFalse((Path(temporary) / 'states_dicts.pth.tmp').exists())

    def test_legacy_state_dict_checkpoint_still_loads(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = create_model('unet', 1, 1, True)
            target = Path(temporary) / 'states_dicts.pth'
            torch.save(
                {
                    'model_choice': 'unet',
                    'n_inputs': 1,
                    'n_outputs': 1,
                    'sigmoid': True,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': None,
                    'n_steps': 3,
                    'train_loss_history': np.array([0.9, 0.8, 0.7]),
                },
                target,
            )
            restored, _, _, steps, history = load_checkpoint(target)
            self.assertIsInstance(restored, type(model))
            self.assertEqual(steps, 3)
            np.testing.assert_array_equal(history, np.array([0.9, 0.8, 0.7]))

    def test_interrupted_and_resumed_reference_training_are_identical(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / 'data'
            (data_root / 'image').mkdir(parents=True)
            (data_root / 'mask').mkdir()
            pattern = np.zeros((12, 12), dtype=np.uint8)
            pattern[2:10, 3:9] = 255
            write_tiff(data_root / 'image' / 'case.tif', pattern)
            write_tiff(data_root / 'mask' / 'case.tif', pattern)
            dataset = PairedSegmentationDataset(discover_pairs(data_root), crop_size=(8, 8))

            torch.manual_seed(77)
            uninterrupted = TinyModel()
            full_dir = root / 'full'
            full_history = train(
                uninterrupted,
                dataset,
                full_dir,
                model_choice='unet',
                num_steps=4,
                batch_size=2,
                seed=91,
                checkpoint_interval=2,
            )

            torch.manual_seed(77)
            interrupted = TinyModel()
            resume_dir = root / 'resume'
            train(
                interrupted,
                dataset,
                resume_dir,
                model_choice='unet',
                num_steps=2,
                batch_size=2,
                seed=91,
                checkpoint_interval=2,
            )
            resumed = TinyModel()
            resumed_history = train(
                resumed,
                dataset,
                resume_dir,
                model_choice='unet',
                num_steps=4,
                batch_size=2,
                seed=91,
                checkpoint_interval=2,
                resume=resume_dir / 'states_dicts.pth',
            )
            np.testing.assert_array_equal(full_history, resumed_history)
            full_bytes = (full_dir / 'states_dicts.pth').read_bytes()
            resumed_bytes = (resume_dir / 'states_dicts.pth').read_bytes()
            full_state = torch.load(full_dir / 'states_dicts.pth', map_location='cpu', weights_only=False)['model_state_dict']
            resumed_state = torch.load(resume_dir / 'states_dicts.pth', map_location='cpu', weights_only=False)['model_state_dict']
            self.assertEqual(
                hashlib.sha256(b''.join(value.numpy().tobytes() for value in full_state.values())).hexdigest(),
                hashlib.sha256(b''.join(value.numpy().tobytes() for value in resumed_state.values())).hexdigest(),
            )
            self.assertGreater(len(full_bytes), 0)
            self.assertGreater(len(resumed_bytes), 0)


if __name__ == "__main__":
    unittest.main()
