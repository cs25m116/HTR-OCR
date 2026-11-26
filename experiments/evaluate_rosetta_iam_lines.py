"""Score Rosetta-HTR branches on reproducibly sampled writer-disjoint IAM lines."""

import argparse
import json
from pathlib import Path
import random
import time

from predict import LineRecognizer
from utils.fusion import fuse_predictions
from utils.utils import character_error_rate, load_config, select_device


def transcription(image):
    return " ".join(image.with_suffix(".txt").read_text(encoding="utf-8").split())


def select_samples(root, writers, queries_per_writer, context_lines, seed):
    rng = random.Random(seed)
    available = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        lines = sorted(path for path in folder.glob("*.png") if path.with_suffix(".txt").exists())
        if len(lines) >= queries_per_writer + context_lines:
            available.append((folder.name, lines))
    if not available:
        raise ValueError("No writer has enough labeled crops for the requested queries and context.")
    for writer, lines in rng.sample(available, min(writers, len(available))):
        queries = rng.sample(lines, queries_per_writer)
        candidates = [line for line in lines if line not in queries]
        for query in queries:
            yield writer, query, [(line, transcription(line)) for line in rng.sample(candidates, context_lines)]


def summarize(records, key, reference="reference"):
    gold_length = sum(len(row[reference]) for row in records)
    edit_count = sum(round(character_error_rate(row[reference], row[key]) * len(row[reference]))
                     for row in records)
    return {"queries": len(records), "exact_matches": sum(row[reference] == row[key] for row in records),
            "cer": edit_count / gold_length}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", default="icl_config_IAMLines")
    parser.add_argument("--ocr-checkpoint", type=Path)
    parser.add_argument("--ocr-config", default="ocr_config_IAMLines")
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--writers", type=int, default=12)
    parser.add_argument("--queries-per-writer", type=int, default=1)
    parser.add_argument("--context-lines", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.writers, args.queries_per_writer, args.context_lines, args.max_length) < 1:
        parser.error("Sample counts and maximum decode length must be positive.")
    device = select_device(args.device)
    icl = LineRecognizer(args.checkpoint, load_config(args.config), device)
    if icl.task != "icl":
        parser.error("--config must select the contextual branch.")
    ocr = None
    if args.ocr_checkpoint is not None:
        ocr = LineRecognizer(args.ocr_checkpoint, load_config(args.ocr_config), device)
        if ocr.task != "ocr":
            parser.error("--ocr-config must select the standalone OCR branch.")

    start = time.monotonic()
    records = []
    for writer, query, context in select_samples(args.dataset_root / args.split, args.writers,
                                                 args.queries_per_writer, args.context_lines, args.seed):
        prediction, scores = icl.recognize(query, context, args.max_length)
        reference = transcription(query)
        tokenizer = icl.tokenizers["icl"]
        _, mapping = tokenizer.encode_one_context("ⓝ".join(text for _, text in context))
        mapped = tokenizer.decode_custom_one_list(tokenizer.encode_one_target(reference, mapping), mapping)
        record = {"writer": writer, "query": str(query), "reference": reference,
                  "context_mapped_reference": mapped,
                  "context": [{"image": str(path), "text": text} for path, text in context],
                  "icl": prediction["transcription"], "icl_eos": prediction["ended_with_eos"]}
        if ocr is not None:
            baseline, baseline_scores = ocr.recognize(query, [], args.max_length)
            record.update(ocr=baseline["transcription"], ocr_eos=baseline["ended_with_eos"],
                          fused=fuse_predictions(scores, baseline_scores))
        records.append(record)
        print(f"{len(records)}. {query.name} | {record['icl']!r}", flush=True)
    summary = {key: summarize(records, key) for key in (("icl", "ocr", "fused") if ocr is not None else ("icl",))}
    summary["icl"]["ter"] = summarize(records, "icl", reference="context_mapped_reference")["cer"]
    summary["icl"]["ended_with_eos"] = sum(row["icl_eos"] for row in records)
    summary["icl"]["reference_character_coverage"] = 1 - (
        sum(row["context_mapped_reference"].count("*") for row in records) /
        sum(len(row["reference"]) for row in records)
    )
    if ocr is not None:
        summary["ocr"]["ended_with_eos"] = sum(row["ocr_eos"] for row in records)
    result = {"split": args.split, "seed": args.seed, "context_lines": args.context_lines,
              "max_decode_tokens": args.max_length, "icl_checkpoint": str(args.checkpoint),
              "ocr_checkpoint": str(args.ocr_checkpoint) if ocr is not None else None,
              "metrics": summary, "elapsed_seconds": round(time.monotonic() - start, 2), "examples": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
