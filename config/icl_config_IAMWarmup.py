"""Short-string visual matching diagnostic for the same Rosetta-HTR architecture."""

from copy import deepcopy

from config.icl_config_IAMLines import params as line_params


params = deepcopy(line_params)
params["data_config"].update(
    charset="abcdef",
    target_content=["random_letters"],
    context_content=["alphabet"],
    start_num_context_lines=1,
    min_context_lines=1,
    train_batch_size=8,
)
params["train_config"]["learning_rate"] = 0.0003
