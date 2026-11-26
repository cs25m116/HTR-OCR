from collections import defaultdict
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F

from data.real_icl_dataset import FewShotWriterDataset
from data.synth_img_generator import collate_ctxt_and_tgt_fn
from model.generic_model import GenericModel
from tokenizer.generic_tokenizer import GenericTokenizers
from utils.utils import character_error_rate, load_checkpoint, load_config

random.seed(44)
torch.manual_seed(44)
run_dir = Path(sys.argv[1])
checkpoint_path, = run_dir.glob("icl_*.pt")
config = load_config("icl_config_CNNTrAutoreg")
tokenizers = GenericTokenizers(config)
model = GenericModel(config.model_config, tokenizers).eval()
checkpoint = load_checkpoint(model, checkpoint_path)
assert checkpoint["epoch"] == 49 and checkpoint["optimizer_state_dict"]["state"]
dataset = FewShotWriterDataset("data/iam_words_writer_split/valid", num_context_lines=1, mode="generation")
by_writer = defaultdict(list)
for index, (writer, _) in enumerate(dataset.base_index_map):
    by_writer[writer].append(index)
indices = [index for group in by_writer.values() for index in random.sample(group, min(4, len(group)))]

exact_matches, char_errors, encoded_errors, raw_chars, encoded_chars = 0, 0, 0, 0, 0
with torch.inference_mode():
    for start in range(0, len(indices), 8):
        items = [dataset[index] for index in indices[start:start + 8]]
        batch = collate_ctxt_and_tgt_fn(items, 1, tokenizers, max_error_rate=0)
        h, w = batch["images"].shape[-2:]
        pad = (0, max(0, checkpoint["target_W"] - w), 0, max(0, checkpoint["target_H"] - h))
        features, masks = model.encoder(F.pad(batch["images"], pad, value=1), F.pad(batch["images_masks"], pad, value=0))
        icl = batch["icl"]
        result = model.generate({"fw_2D": features, "fw_masks_2D": masks, "icl": {"ctxt_ids": icl["ctxt_ids"]}}, max_len=24)
        predictions = tokenizers["icl"].decode_output_ids(result["output_ids"], icl["reference_dicts"])
        for item, mapped, pred in zip(items, icl["label_strs"], predictions):
            truth = item["all_texts"][-1].strip()
            exact_matches += pred == truth
            char_errors += round(character_error_rate(truth, pred) * len(truth))
            encoded_errors += round(character_error_rate(mapped, pred) * len(mapped.strip()))
            raw_chars += len(truth)
            encoded_chars += len(mapped.strip())

summary = {
    "writers": len(by_writer),
    "query_words": len(indices),
    "context_words_per_query": 1,
    "raw_word_character_error_rate": char_errors / raw_chars,
    "context_mapped_character_error_rate": encoded_errors / encoded_chars,
    "exact_word_matches": exact_matches,
    "optimizer_steps": int(next(iter(checkpoint["optimizer_state_dict"]["state"].values()))["step"]),
}
(run_dir / "validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

results_path = run_dir / "results.json"
results = json.loads(results_path.read_text(encoding="utf-8"))
assert [entry["epoch"] for entry in results["epochs"]] == list(range(1, 51))
expected_steps = sum(entry["optimizer_steps"] for entry in results["epochs"])
assert expected_steps == summary["optimizer_steps"] == 29550
results["epoch_50_validation"] = summary
results["total_optimizer_steps"] = expected_steps
results["checkpoint"] = checkpoint_path.name
temp_path = results_path.with_suffix(".json.tmp")
temp_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
temp_path.replace(results_path)
print(json.dumps(summary, indent=2))

