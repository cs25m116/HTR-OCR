"""Optional standalone TrOCR readout of the four query lines used in the figure."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--model", default="microsoft/trocr-base-handwritten")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    examples = json.loads(args.examples.read_text())
    images = []
    for row in examples:
        x, y, w, h = row["query"]["box"]
        with Image.open(row["page"]) as page:
            images.append(page.crop((max(0, x - 10), max(0, y - 6),
                                     min(page.width, x + w + 10), min(page.height, y + h + 6))).convert("RGB"))
    processor = TrOCRProcessor.from_pretrained(args.model, local_files_only=args.offline)
    model = VisionEncoderDecoderModel.from_pretrained(args.model, local_files_only=args.offline).eval()
    with torch.inference_mode():
        prediction_ids = model.generate(processor(images=images, return_tensors="pt").pixel_values,
                                        max_new_tokens=80, num_beams=1)
    predictions = processor.batch_decode(prediction_ids, skip_special_tokens=True)
    outputs = [{"id": row["query"]["id"], "reference": row["query"]["text"], "prediction": text}
               for row, text in zip(examples, predictions)]
    result = {"model": args.model, "selection": "Four query lines from the attention figure", "transcriptions": outputs}
    args.examples.with_name("standalone_line_transcriptions.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
