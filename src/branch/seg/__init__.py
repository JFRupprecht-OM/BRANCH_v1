"""BRANCH-SEG: intensity-to-probability segmentation and topology evaluation."""

# Import array/image modules before PyTorch. This avoids duplicate OpenMP
# runtime initialization in the supported Windows/Anaconda research setup.
from .data import PairedSegmentationDataset, ReferenceBatchSampler, discover_pairs, inference_tensor, inspect_paired_dataset, preprocess_pair
from .evaluation import evaluate_supplied_predictions
from .inference import SegInferenceCancelled, postprocess_probability, predict_tiled
from .losses import dice_loss
from .metrics import TopologyMetrics, probability_dice, segmentation_metrics, topology_metrics
from .models import UNet, UNetWithResnet50Encoder, create_model
from .checkpoints import load_checkpoint, save_checkpoint
from .portable import (
    HistoricalSomaFirstFrameEmptyError,
    SOMA_ARTIFACT_ID,
    SOMA_PREPROCESSING_PROFILE,
    SOMA_THRESHOLD,
    SegPortablePredictor,
    historical_sample_max_tensor,
    load_seg_artifact,
    postprocess_historical_soma_mask,
    predict_historical_seg_probabilities,
    predict_historical_soma_probabilities,
)
from .training import train, train_one_step

__all__ = [
    "PairedSegmentationDataset",
    "HistoricalSomaFirstFrameEmptyError",
    "SegInferenceCancelled",
    "SegPortablePredictor",
    "SOMA_ARTIFACT_ID",
    "SOMA_PREPROCESSING_PROFILE",
    "SOMA_THRESHOLD",
    "ReferenceBatchSampler",
    "TopologyMetrics",
    "UNet",
    "UNetWithResnet50Encoder",
    "create_model",
    "dice_loss",
    "discover_pairs",
    "evaluate_supplied_predictions",
    "inference_tensor",
    "historical_sample_max_tensor",
    "inspect_paired_dataset",
    "load_checkpoint",
    "load_seg_artifact",
    "predict_historical_seg_probabilities",
    "predict_historical_soma_probabilities",
    "postprocess_historical_soma_mask",
    "postprocess_probability",
    "predict_tiled",
    "preprocess_pair",
    "probability_dice",
    "save_checkpoint",
    "segmentation_metrics",
    "topology_metrics",
    "train",
    "train_one_step",
]
