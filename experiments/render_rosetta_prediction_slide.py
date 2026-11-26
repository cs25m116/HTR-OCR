"""Compose a presentation PNG from recorded Rosetta-HTR inputs and predictions."""

import argparse
import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size=size)


def render(results, source, output):
    examples = results["examples"]
    if len(examples) != 2:
        raise ValueError("The two-column slide requires exactly two examples.")
    canvas = Image.new("RGB", (1920, 1080), "#eef3f8")
    draw = ImageDraw.Draw(canvas)
    ink, muted, blue, green = "#132c45", "#415e79", "#176aa4", "#15744f"
    draw.text((64, 47), "Rosetta-HTR  |  In-context line transcription", font=font(55, True), fill=ink)
    draw.text((67, 126), "Two IAM training pairs deliberately overfit to verify the original decoder",
              font=font(31), fill=muted)
    draw.text((67, 176), "Same-writer context is stacked above the query. The black separator is part of the tensor fed to the model.",
              font=font(23), fill=muted)

    for index, case in enumerate(examples):
        left, top, width = 64 + 906 * index, 235, 884
        draw.rounded_rectangle((left, top, left + width, 981), radius=24, fill="#ffffff", outline="#c8d7e5", width=2)
        draw.text((left + 29, top + 23), f"Writer {Path(case['training_query']).parent.name}",
                  font=font(31, True), fill=ink)
        draw.text((left + 29, top + 65), Path(case["training_query"]).stem, font=font(22), fill=muted)

        with Image.open(source / case["input_png"]) as image:
            raw = image.convert("RGB")
        max_x, max_y = 805, 295
        scale = min(max_x / raw.width, max_y / raw.height)
        show = raw.resize((round(raw.width * scale), round(raw.height * scale)), Image.Resampling.BICUBIC)
        ox, oy = left + 43, top + 130
        canvas.paste(show, (ox, oy))
        context_bottom = oy + round(case["context_height_pixels"] * scale)
        query_top = context_bottom + round(10 * scale)
        query_bottom = query_top + round(case["query_height_pixels"] * scale)
        draw.line((ox - 12, oy, ox - 12, context_bottom), blue, width=6)
        draw.line((ox - 12, query_top, ox - 12, query_bottom), "#aa5114", width=6)
        legend_y = max(oy + show.height + 18, top + 338)
        draw.line((left + 28, legend_y + 15, left + 49, legend_y + 15), blue, width=5)
        draw.text((left + 58, legend_y), "Labeled context lines", font=font(22), fill=muted)
        draw.line((left + 304, legend_y + 15, left + 325, legend_y + 15), "#aa5114", width=5)
        draw.text((left + 334, legend_y), "Query image", font=font(22), fill=muted)

        y = max(top + 414, legend_y + 39)
        draw.rounded_rectangle((left + 26, y, left + width - 26, y + 141), radius=15, fill="#e8f5ef")
        draw.text((left + 45, y + 16), "MODEL PREDICTION", font=font(22, True), fill=green)
        draw.text((left + 45, y + 52), case["prediction"], font=font(39, True), fill=ink)
        draw.text((left + 45, y + 105), "End token emitted" if case["ended_with_eos"] else "Decode limit reached",
                  font=font(21), fill=green)
        reference = "\n".join(textwrap.wrap(case["reference"], width=66))
        draw.text((left + 29, y + 169), "Reference transcript", font=font(23, True), fill=muted)
        draw.multiline_text((left + 29, y + 205), reference, font=font(25), fill=ink, spacing=4)

    draw.text((67, 1016), f"Controlled training check  ·  {results['optimizer_steps']} optimizer updates  ·  Held-out accuracy was measured separately",
              font=font(23), fill=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(json.loads(args.predictions.read_text(encoding="utf-8")), args.predictions.parent, args.output)


if __name__ == "__main__":
    main()
