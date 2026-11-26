"""
Shared utility functions: configuration, checkpoint naming, and CTC decoding.
"""
import importlib
from copy import deepcopy
from pickle import UnpicklingError

import numpy as np
import torch


class RosettaConfigDict(dict):
    """Configuration dictionary allowing attribute-style access to keys (config.model_config.xxx)."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        if isinstance(value, dict):
            return RosettaConfigDict(value)
        return value


def load_config(name):
    return RosettaConfigDict(deepcopy(importlib.import_module(f"config.{name}").params))


def select_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or --device auto.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use --device cpu or --device auto.")
    return torch.device(name)


def load_checkpoint(model, path):
    # Some published training snapshots store the best metric as a NumPy scalar.
    numpy_scalar = np.float64(0).__reduce__()[0]
    with torch.serialization.safe_globals([
        (numpy_scalar, "numpy.core.multiarray.scalar"),
        (numpy_scalar, "numpy._core.multiarray.scalar"),
        np.dtype, type(np.dtype("float64")),
    ]):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except UnpicklingError as exc:
            raise ValueError("Unsupported checkpoint metadata. Export the model state dict and retry.") from exc
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return checkpoint


def character_error_rate(reference, prediction):
    """Compute normalized Levenshtein distance, including insertions on empty labels."""
    reference, prediction = reference.strip(), prediction.strip()
    if reference == prediction:
        return 0.0
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(prediction, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1] / len(reference) if reference else previous[-1]


def define_checkpoint_name(config):
    """Builds a readable checkpoint/experiment name from the configuration."""
    data_cfg = config.data_config
    train_cfg = config.train_config
    model_cfg = config.model_config

    parts = []
    parts.extend(model_cfg.training_tasks)
    if model_cfg.is_cnn_ctc:
        parts.append("CNNCTC")

    if "ocr" in model_cfg.training_tasks:
        if model_cfg.decoders.ocr.is_autoreg:
            parts.append("TrAutoreg")
        else:
            parts.append("TrCTC")

    if "icl" in model_cfg.training_tasks:
        if model_cfg.decoders.icl.is_autoreg:
            parts.append("TrAutoreg")
        else:
            parts.append("TrCTC")

        parts.append(f"{model_cfg.decoders.icl.num_layers}ICLlayers")
        parts.append(f"{model_cfg.decoders.icl.num_heads}ICLheads")
        parts.append(f"{model_cfg.decoders.icl.mapping}CAT")

    parts.append(f"{config.data_config.max_num_context_lines}MaxCtxtLines")

    if data_cfg.start_p_synth < 1.0:
        real_data_percent = int((1 - data_cfg.start_p_synth) * 100)
        parts.append(f"{real_data_percent}{data_cfg.real_dataset}")

    if data_cfg.start_p_synth > 0:
        synth_data_ratio = int(data_cfg.start_p_synth * 100)
        synth_datasets_str = "_".join(data_cfg.synth_datasets)
        parts.append(f"{synth_data_ratio}{synth_datasets_str}")

        if "synth_fonts" in data_cfg.synth_datasets:
            parts.append("FTall" if data_cfg.train_font_path == "data/fonts/train_fonts" else "FTscript")


        elif len(data_cfg.target_content) > 1 and len(data_cfg.context_content) > 1:
            parts.append("multiDataSynth")

    if data_cfg.use_image_augmentation:
        parts.append("ImgAug")
    else:
        parts.append("NOImgAug")

    if model_cfg.pos_enc == "static":
        parts.append("PosStatic")
    else:
        parts.append("PosLearn")

    parts.append("loaded" if train_cfg.load_checkpoint_path is not None else "scratch")

    return "_".join(parts)

def ctc_greedy_decode(logits, blank_id):
    pred = logits.argmax(dim=-1)
    return [
        s[s != blank_id].tolist()
        for s in map(torch.unique_consecutive, pred)
    ]
