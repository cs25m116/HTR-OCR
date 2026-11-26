"""Render actual query-to-context attention on IAM forms held out by writer."""

import argparse
import json
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

from iam_context_data import make_glyph
from iam_context_model import Episodes, WriterAttention, compare_writer_context, evaluate


def font(size, bold=False):
    system = Path("/System/Library/Fonts/Supplemental")
    path = system / ("Arial Bold.ttf" if bold else "Arial.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def line_candidates(model, form, used_forms, wanted):
    if form["form"] in used_forms:
        return []
    page = cv2.imread(form["page"], cv2.IMREAD_GRAYSCALE)
    if page is None:
        return []
    samples = []
    for query in form["lines"]:
        targets = [(char, box) for char, box in query["glyphs"] if char == wanted]
        if not targets:
            continue
        contexts = [line for line in form["lines"] if line is not query and line["glyphs"]]
        if len(contexts) < 4:
            continue
        labels, boxes, segments = [], [], []
        for line in contexts[:7]:
            for char, box in line["glyphs"]:
                labels.append(ord(char) - ord("a"))
                boxes.append(box)
                segments.append(line["id"])
        keys = model.encode(torch.stack([torch.from_numpy(make_glyph(page, box)) for box in boxes]))
        values = torch.tensor(labels)
        query_features = model.encode(torch.stack([torch.from_numpy(make_glyph(page, box)) for _, box in targets]))
        probs, weights = model.attend(query_features, keys, values)
        predicted = probs.argmax(-1)
        baseline = model.classifier(query_features).argmax(-1)
        for index, (_, box) in enumerate(targets):
            if int(predicted[index]) != ord(wanted) - ord("a"):
                continue
            top = torch.argsort(weights[index], descending=True)[:10]
            if labels[int(top[0])] != int(predicted[index]):
                continue
            score = float(probs[index, predicted[index]])
            # Prefer high confidence correct cases with several matching context regions.
            matches = sum(labels[int(i)] == int(predicted[index]) for i in top[:5])
            samples.append({
                "score": score + .02 * matches,
                "form": form["form"], "writer": form["writer"], "page": form["page"],
                "query": query, "query_box": box, "contexts": contexts[:7],
                "predicted": wanted, "classifier_prediction": chr(97 + int(baseline[index])),
                "character_probability": score,
                "peak_attention": float(weights[index, top[0]]),
                "regions": [{"box": boxes[int(i)], "line": segments[int(i)], "label": chr(97 + labels[int(i)]),
                             "weight": float(weights[index, i])} for i in top],
            })
    return samples


def thumbnail(page, line, width, height):
    x, y, w, h = line["box"]
    x0, y0 = max(x - 12, 0), max(y - 8, 0)
    crop = page.crop((x0, y0, min(page.width, x + w + 12), min(page.height, y + h + 8)))
    scale = min(width / crop.width, height / crop.height)
    crop = crop.resize((max(1, round(scale * crop.width)), max(1, round(scale * crop.height))))
    return crop, (x0, y0, scale)


def draw_box(draw, transform, origin, box, color, circle=False):
    x0, y0, scale = transform
    ox, oy = origin
    x, y, w, h = box
    left, top = ox + (x - x0) * scale, oy + (y - y0) * scale
    right, bottom = left + w * scale, top + h * scale
    rect = (left - 4, top - 3, right + 4, bottom + 3)
    if circle:
        draw.ellipse(rect, outline=color, width=4)
    else:
        draw.rounded_rectangle(rect, radius=3, fill=color)


def build_figure(cases, output, accuracy):
    size = (1920, 1380)
    canvas = Image.new("RGB", size, "#f1f5fa")
    labels = ImageDraw.Draw(canvas)
    labels.text((64, 39), "Writer-conditioned character attention", font=font(54, True), fill="#172d48")
    labels.text((67, 112), f"IAM handwriting  ·  {len(cases)} selected successes from held-out writers  ·  {accuracy:.1%} test character accuracy",
                font=font(25), fill="#3e5776")
    labels.text((67, 1323), "Red ring marks the query crop. Blue marks the strongest learned cross-attention weights over labeled glyphs in the context.",
                font=font(23), fill="#3e5776")
    for i, case in enumerate(cases):
        panel_x, panel_y = 64 + i % 2 * 910, 171 + i // 2 * 575
        bounds = (panel_x, panel_y, panel_x + 862, panel_y + 550)
        labels.rounded_rectangle(bounds, radius=21, fill="white", outline="#c4d4e6", width=2)
        labels.text((panel_x + 23, panel_y + 16), f'Predicted character  “{case["predicted"]}”',
                    font=font(31, True), fill="#194d87")
        labels.text((panel_x + 606, panel_y + 24), f'Writer {case["writer"]}  ·  {case["form"]}',
                    font=font(18), fill="#576f8e")
        page = Image.open(case["page"]).convert("RGB")
        x = panel_x + 24
        labels.text((x, panel_y + 68), "QUERY LINE", font=font(18, True), fill="#576f8e")
        labels.text((x, panel_y + 172), "LABELED LINES BY THE SAME WRITER", font=font(18, True), fill="#576f8e")
        y = panel_y + 94
        query, transform = thumbnail(page, case["query"], 810, 65)
        canvas.paste(query, (x, y))
        draw_box(labels, transform, (x, y), case["query_box"], "#be292d", circle=True)
        for j, context in enumerate(case["contexts"]):
            y = panel_y + 200 + j * 48
            thumb, transform = thumbnail(page, context, 810, 45)
            canvas.paste(thumb, (x, y))
            overlay = Image.new("RGBA", thumb.size, (0, 0, 0, 0))
            attention = ImageDraw.Draw(overlay)
            for region in case["regions"]:
                if region["line"] == context["id"]:
                    opacity = round(30 + 137 * (region["weight"] / case["peak_attention"]) ** .63)
                    draw_box(attention, transform, (0, 0), region["box"], (33, 108, 220, opacity))
            canvas.paste(overlay, (x, y), overlay)
    canvas.save(output / "IAM_Writer_Context_Attention.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = WriterAttention().eval()
    snapshot = torch.load(args.output / "writer_attention_best.pt", weights_only=True)
    model.load_state_dict(snapshot["model"])
    data = Episodes(args.data / "test.npz")
    scores_path = args.output / "character_experiment_metrics.json"
    scores = json.loads(scores_path.read_text())
    scores["other_writer_context_control"] = evaluate(model, data, shuffle_support=True)
    scores["paired_context_comparison"] = compare_writer_context(model, data)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    manifest = json.loads((args.data / "forms.json").read_text())
    forms, cases, used_forms = manifest["test"], [], set()
    with torch.inference_mode():
        for char in "wdat":
            choices = [case for form in forms for case in line_candidates(model, form, used_forms, char)]
            if not choices:
                raise RuntimeError(f"No correct held-out prediction suitable for {char!r}")
            selected = max(choices, key=lambda case: case["score"])
            used_forms.add(selected["form"])
            cases.append(selected)
    build_figure(cases, args.output, scores["held_out_test"]["attention_accuracy"])
    (args.output / "attention_examples.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(scores["held_out_test"], scores["other_writer_context_control"])
    print([(c["predicted"], c["writer"], c["query"]["id"]) for c in cases])


if __name__ == "__main__":
    main()
