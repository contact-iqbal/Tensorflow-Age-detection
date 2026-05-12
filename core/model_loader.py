"""
core/model_loader.py
────────────────────
Responsible for:
  1. Downloading best_model.h5 from HuggingFace Hub (cached locally).
  2. Loading and returning the Keras model ready for inference.

Only this module knows about HuggingFace; everything else uses the Keras model.
"""

import os
import logging
from pathlib import Path

import tensorflow as tf
from huggingface_hub import hf_hub_download

from config import HF_REPO_ID, HF_FILENAME, MODEL_CACHE_DIR

logger = logging.getLogger(__name__)


def _get_cached_model_path() -> Path:
    """Return local path where the model file is (or will be) stored."""
    return Path(MODEL_CACHE_DIR) / HF_FILENAME


def download_model(force: bool = False) -> Path:
    """
    Download the .h5 model from HuggingFace Hub if not already cached.

    Args:
        force: Re-download even if the file already exists locally.

    Returns:
        Local Path to the downloaded model file.
    """
    local_path = _get_cached_model_path()

    if local_path.exists() and not force:
        logger.info("Model already cached at '%s'. Skipping download.", local_path)
        return local_path

    logger.info(
        "Downloading model '%s' from repo '%s' …", HF_FILENAME, HF_REPO_ID
    )
    downloaded = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        local_dir=MODEL_CACHE_DIR,
    )
    path = Path(downloaded)
    logger.info("Model saved to '%s'.", path)
    return path


def _recompile_model(model: tf.keras.Model) -> tf.keras.Model:
    """
    Recompile the model after loading with compile=False.

    The model was originally trained with MSE loss and MAE metric.
    We reattach these manually so evaluation still works correctly.
    """
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )
    logger.info("Model recompiled with MSE loss and MAE metric.")
    return model


def load_model(force_download: bool = False) -> tf.keras.Model:
    """
    Download (if needed) and load the Keras regression model.

    Handles the ``ValueError: Could not deserialize 'keras.metrics.mse'``
    error that appears in TF ≥ 2.13 when the saved model used the legacy
    string alias 'mse' as a metric.  The fix is to load with
    ``compile=False`` (skipping the broken deserialisation) and then
    recompile with the equivalent modern metric objects.

    Args:
        force_download: Pass True to force a fresh download from HuggingFace.

    Returns:
        A compiled tf.keras.Model ready for inference.
    """
    model_path = download_model(force=force_download)
    logger.info("Loading Keras model from '%s' …", model_path)

    # ── Strategy 1: normal load ────────────────────────────────────────────
    try:
        model = tf.keras.models.load_model(str(model_path))
        logger.info("Model loaded successfully (standard load).")

    # ── Strategy 2: compile=False → recompile ─────────────────────────────
    except Exception as e:
        logger.warning(
            "Standard load failed (%s). "
            "Retrying with compile=False and manual recompile …",
            type(e).__name__,
        )
        model = tf.keras.models.load_model(str(model_path), compile=False)
        model = _recompile_model(model)
        logger.info("Model loaded successfully (compile=False fallback).")

    logger.info(
        "Input shape: %s | Output shape: %s",
        model.input_shape,
        model.output_shape,
    )
    return model