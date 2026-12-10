"""Tiled SEG probability inference and explicit post-processing."""

from __future__ import annotations

import itertools
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
from skimage import morphology


class SegInferenceCancelled(RuntimeError):
    """Raised when a caller-supplied predicate cancels tiled inference.

    Cancellation always raises and never returns: the stitched buffers are
    accumulated in place, so a partially filled probability stack would pass
    every shape and dtype check while being numerically meaningless.
    """


def _outputs(model: torch.nn.Module, batch: torch.Tensor):
    result = model(batch)
    return list(result) if isinstance(result, (list, tuple)) else [result]


def _tile_weights(size, margin, coefficient, *, left=False, up=False, down=False, right=False):
    result = torch.zeros((1, 1, size[0], size[1]), dtype=torch.float32)
    count = torch.zeros_like(result)
    wx = torch.sigmoid(torch.linspace(-1, 1, margin[0]) * coefficient[0])
    wy = torch.sigmoid(torch.linspace(-1, 1, margin[1]) * coefficient[1])
    if not left:
        result[:, :, :, : margin[1]] += wy.reshape(1, 1, 1, -1)
        count[:, :, :, : margin[1]] += 1
    if not right:
        result[:, :, :, -margin[1] :] += torch.flip(wy, (0,)).reshape(1, 1, 1, -1)
        count[:, :, :, -margin[1] :] += 1
    if not up:
        result[:, :, : margin[0], :] += wx.reshape(1, 1, -1, 1)
        count[:, :, : margin[0], :] += 1
    if not down:
        result[:, :, -margin[0] :, :] += torch.flip(wx, (0,)).reshape(1, 1, -1, 1)
        count[:, :, -margin[0] :, :] += 1
    result[count < 1] = 1
    count[count <= 1] = 1
    count[count > 1] = 4
    return result / count


def predict_tiled(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    patch_size: Tuple[int, int] = (256, 256),
    margin: Tuple[int, int] = (40, 40),
    coefficient: Tuple[float, float] = (5.0, 5.0),
    batch_size: int = 5,
    device: str = "cpu",
    should_cancel: Optional[Callable[[], bool]] = None,
):
    """Run reference-style overlapping tiled prediction on a ``T,C,H,W`` tensor.

    ``should_cancel`` is optional and defaults to ``None``, leaving the numerical
    path unchanged. It is checked between tile batches so an interactive caller
    can abort within one batch even when a single frame takes longer than its
    cancellation budget, which is the common case on CPU.
    """
    if tensor.ndim != 4:
        raise ValueError(f"Expected T,C,H,W input, got {tuple(tensor.shape)}")
    if any(m < 2 for m in margin) or any(m >= p for m, p in zip(margin, patch_size)):
        raise ValueError("Each margin must be at least 2 and smaller than its patch dimension")
    time, channels, height, width = tensor.shape
    patch_h, patch_w = patch_size
    step_h, step_w = patch_h - margin[0], patch_w - margin[1]
    count_h, count_w = int(np.ceil(height / step_h)), int(np.ceil(width / step_w))
    padded_h, padded_w = count_h * step_h + margin[0], count_w * step_w + margin[1]
    processing = torch.zeros((time, channels, padded_h, padded_w), dtype=tensor.dtype)
    processing[:, :, :height, :width] = tensor.cpu()
    was_training = model.training
    model.eval()
    model.to(device)
    with torch.no_grad():
        sample_outputs = _outputs(model, torch.zeros((1, channels, patch_h, patch_w), device=device))
        if any(tuple(output.shape[-2:]) != patch_size for output in sample_outputs):
            raise ValueError("SEG tiled inference currently requires output dimensions equal to input patch dimensions")
        stitched = [torch.zeros((time, output.shape[1], padded_h, padded_w)) for output in sample_outputs]
        weight_cache = {
            flags: _tile_weights(patch_size, margin, coefficient, left=flags[0], up=flags[1], down=flags[2], right=flags[3])
            for flags in itertools.product((False, True), repeat=4)
        }
        for frame in range(time):
            patches = [
                processing[frame : frame + 1, :, row * step_h : row * step_h + patch_h, col * step_w : col * step_w + patch_w]
                for row in range(count_h)
                for col in range(count_w)
            ]
            outputs = [[] for _ in sample_outputs]
            for start in range(0, len(patches), batch_size):
                if should_cancel is not None and should_cancel():
                    if was_training:
                        model.train()
                    raise SegInferenceCancelled(
                        f"SEG tiled inference cancelled during frame {frame} of {time}"
                    )
                batch = torch.cat(patches[start : start + batch_size], dim=0).float().to(device)
                for index, result in enumerate(_outputs(model, batch)):
                    outputs[index].extend(result.detach().cpu().split(1))
            for row in range(count_h):
                for col in range(count_w):
                    flags = (col == 0, row == 0, row == count_h - 1, col == count_w - 1)
                    weights = weight_cache[flags]
                    patch_index = row * count_w + col
                    for output_index in range(len(stitched)):
                        stitched[output_index][frame : frame + 1, :, row * step_h : row * step_h + patch_h, col * step_w : col * step_w + patch_w] += weights * outputs[output_index][patch_index]
    if was_training:
        model.train()
    return [result[:, :, :height, :width] for result in stitched]


def postprocess_probability(probability: np.ndarray, threshold: float, skeletonize: bool = False) -> np.ndarray:
    """Create a binary mask, optionally skeletonized, using an explicit threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    binary = np.asarray(probability) > threshold
    if not skeletonize:
        return binary
    if binary.ndim == 2:
        return morphology.skeletonize(binary)
    flat = binary.reshape((-1,) + binary.shape[-2:])
    skeletons = np.stack([morphology.skeletonize(plane) for plane in flat], axis=0)
    return skeletons.reshape(binary.shape)
