"""Check visual matching on fresh strings and a font excluded from the warm-up."""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from PIL import Image
import torch

from data.synth_img_generator import SynthImageTextDataset
from predict import LineRecognizer
from utils.utils import character_error_rate, load_config, select_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()
    if args.queries < 1:
        parser.error("--queries must be positive.")
    cfg = load_config("icl_config_IAMWarmup")
    alphabet = cfg.data_config.charset
    rng = random.Random(4309)
    torch.manual_seed(4309)
    renderer = SynthImageTextDataset(padding_value=1, context_content=["alphabet"],
                                     target_content=["random_letters"], font_paths=[str(args.font)],
                                     imgs_per_epoch=args.queries, font_folder=str(args.font.parent),
                                     charset=alphabet)
    recognizer = LineRecognizer(args.checkpoint, cfg, select_device(args.device))
    examples = []
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        for i in range(args.queries):
            query = "".join(rng.choices(alphabet, k=rng.randrange(5, 12)))
            context = "".join(rng.sample(alphabet, len(alphabet)))
            if i % 2 == 0:
                renamed = str.maketrans(alphabet, alphabet[1:] + alphabet[0])
            else:
                renamed = str.maketrans(alphabet, alphabet[::-1])
            query_path, context_path = root / "query.png", root / "context.png"
            Image.fromarray(renderer.image_generator(query, str(args.font), font_size=40)).save(query_path)
            Image.fromarray(renderer.image_generator(context, str(args.font), font_size=40)).save(context_path)
            prediction, _ = recognizer.recognize(query_path, [(context_path, context)], 18)
            alternate, _ = recognizer.recognize(query_path, [(context_path, context.translate(renamed))], 18)
            examples.append({"reference": query, "context": context,
                             "prediction": prediction["transcription"], "ended_with_eos": prediction["ended_with_eos"],
                             "relabeled_context": context.translate(renamed),
                             "relabeled_reference": query.translate(renamed),
                             "relabeled_prediction": alternate["transcription"]})
    exact = sum(row["prediction"] == row["reference"] for row in examples)
    alt_exact = sum(row["relabeled_prediction"] == row["relabeled_reference"] for row in examples)
    edits = sum(round(character_error_rate(row["reference"], row["prediction"]) * len(row["reference"]))
                for row in examples)
    summary = {"queries": len(examples), "exact_matches": exact, "relabeled_exact_matches": alt_exact,
               "cer": edits / sum(len(row["reference"]) for row in examples)}
    result = {"setting": "independently generated strings in the specified font", "font": args.font.name,
              "checkpoint": str(args.checkpoint), "metrics": summary, "examples": examples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
