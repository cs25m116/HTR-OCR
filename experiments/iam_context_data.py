"""Prepare IAM line metadata and labeled character crops from isolated components."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import random
import string
import xml.etree.ElementTree as ET

import cv2
import numpy as np


def make_glyph(image, box):
    x, y, w, h = box
    crop = image[y:y + h, x:x + w]
    if not crop.size:
        raise ValueError(f"Empty glyph at {box}")
    image_background = float(np.percentile(crop, 90))
    image_ink = float(np.percentile(crop, 15))
    ink = np.clip((image_background - crop.astype(np.float32)) / max(32, image_background - image_ink), 0, 1)
    scale = min(26 / w, 26 / h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    ink = cv2.resize(ink, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    tensor = np.zeros((32, 32), dtype=np.uint8)
    top, left = (32 - height) // 2, (32 - width) // 2
    tensor[top:top + height, left:left + width] = np.rint(ink * 255).astype(np.uint8)
    return tensor


def line_and_glyphs(xml_path, line_metadata):
    document = ET.parse(xml_path).getroot()
    lines = []
    for line in document.findall("./handwritten-part/line"):
        line_id = line.get("id")
        if line_id not in line_metadata:
            continue
        line_box, transcription = line_metadata[line_id]
        glyphs = []
        for word in line.findall("word"):
            text = word.get("text", "")
            if not text or any(char not in string.ascii_lowercase for char in text):
                continue
            components = [tuple(int(c.attrib[k]) for k in ("x", "y", "width", "height"))
                          for c in word.findall("cmp")]
            bodies = sorted((box for box in components if box[3] >= 14 and box[2] >= 4), key=lambda box: box[0])
            # A component with a small detached dot is kept with the stem in its glyph crop.
            if len(bodies) != len(text):
                continue
            if any(w > 2.0 * h or h > 155 or w > 135 for _, _, w, h in bodies):
                continue
            if any(x + w > nx + 0.30 * min(w, nw)
                   for (x, _, w, _), (nx, _, nw, _) in zip(bodies, bodies[1:])):
                continue
            small = [box for box in components if box not in bodies]
            for char, (x, y, w, h) in zip(text, bodies):
                dot = [box for box in small if box[0] < x + w + 3 and box[0] + box[2] > x - 3
                       and y - h * 1.1 < box[1] < y] if char in "ij" else []
                box_left = min([x, *(b[0] for b in dot)])
                box_top = min([y, *(b[1] for b in dot)])
                box_right = max([x + w, *(b[0] + b[2] for b in dot)])
                glyphs.append([char, [box_left, box_top, box_right - box_left, y + h - box_top]])
        x, y, w, h = line_box
        glyphs = [item for item in glyphs
                  if x - 4 <= item[1][0] and item[1][0] + item[1][2] <= x + w + 4
                  and y - 4 <= item[1][1] and item[1][1] + item[1][3] <= y + h + 4]
        lines.append({"id": line_id, "text": transcription, "box": line_box, "glyphs": glyphs})
    return document.get("writer-id"), lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iam", type=Path, required=True)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--writer-splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-writers", type=int, default=180)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = {p.stem: p.resolve() for folder in args.iam.glob("forms*") for p in folder.glob("*.png")}
    forms = defaultdict(list)
    for row in (args.iam / "ascii/forms.txt").read_text().splitlines():
        if row and not row.startswith("#"):
            form, writer, *_ = row.split()
            if form in files and (args.xml / f"{form}.xml").exists():
                forms[writer].append(form)
    line_metadata = {}
    for row in (args.iam / "ascii/lines.txt").read_text().splitlines():
        if row and not row.startswith("#"):
            fields = row.split(maxsplit=8)
            if len(fields) == 9:
                line_metadata[fields[0]] = ([int(v) for v in fields[4:8]], fields[8].replace("|", " "))
    assignments = {split: sorted(p.name for p in (args.writer_splits / split).iterdir() if p.is_dir())
                   for split in ("train", "valid", "test")}
    assert sum(map(len, assignments.values())) == len(set().union(*map(set, assignments.values())))
    rng = random.Random(44)
    manifest = {}
    for split, writers in assignments.items():
        rng.shuffle(writers)
        writers = writers[:args.train_writers] if split == "train" else writers[:24]
        glyphs, chars, writer_ids, line_ids = [], [], [], []
        split_manifest = []
        for writer in writers:
            choices = sorted(forms[writer])
            rng.shuffle(choices)
            for form in choices[:2 if split == "train" else 1]:
                xml_writer, lines = line_and_glyphs(args.xml / f"{form}.xml", line_metadata)
                if xml_writer != writer or not any(line["glyphs"] for line in lines):
                    continue
                path = files[form]
                page = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if page is None:
                    continue
                split_manifest.append({"writer": writer, "form": form, "page": str(path), "lines": lines})
                for line in lines:
                    for char, box in line["glyphs"]:
                        glyphs.append(make_glyph(page, box))
                        chars.append(ord(char) - ord("a"))
                        writer_ids.append(int(writer))
                        line_ids.append(line["id"])
        np.savez_compressed(args.output / f"{split}.npz", images=np.stack(glyphs),
                            labels=chars, writers=writer_ids, lines=line_ids)
        manifest[split] = split_manifest
        print(split, len(set(writer_ids)), "writers,", len(glyphs), "glyphs,", len(split_manifest), "forms", flush=True)
    (args.output / "forms.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
