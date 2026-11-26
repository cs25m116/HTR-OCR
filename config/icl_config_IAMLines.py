"""CPU-friendly IAM line training with the paper's 8-layer, 4-head decoder."""

from copy import deepcopy

from config.icl_config_CNNTrAutoreg import params as base_params


params = deepcopy(base_params)
params["data_config"].update(
    line_height=32,
    min_context_lines=2,
    start_num_context_lines=2,
    train_batch_size=4,
    valid_batch_size=4,
    start_p_synth=0.8,
    end_p_synth=0.2,
    end_epoch_p_synth=500,
)
params["model_config"]["decoders"]["icl"]["num_heads"] = 4
