"""Standalone line OCR branch for Rosetta-HTR late fusion."""

from copy import deepcopy

from config.icl_config_IAMLines import params as icl_params


params = deepcopy(icl_params)
params["model_config"]["training_tasks"] = ["ocr"]
params["model_config"]["decoders"]["ocr"]["num_heads"] = 4
params["data_config"].update(start_num_context_lines=0, max_num_context_lines=0)
params["train_config"]["best_metric"] = "cers"
