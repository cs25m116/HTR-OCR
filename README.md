# FewShotWriterAdaptation

This workspace contains the Rosetta-HTR code accompanying **Few-Shot Writer Adaptation via Multimodal In-Context Learning** and a locally trained IAM character-attention demo. [Paper](https://arxiv.org/abs/2603.29450) · [Upstream repository](https://github.com/TSResearch-hub/FewShotWriterAdaptation)

| Goal | Entry points | Output |
|---|---|---|
| Recreate the presentation figure | `experiments/iam_context_data.py`, `experiments/iam_context_model.py`, `experiments/render_iam_context.py` | Four selected held-out character predictions, attention overlays, weights and metrics |
| Train and evaluate the Rosetta-HTR line model | `generic_trainer.py` | A checkpoint and optional per-epoch metrics JSON |
| Transcribe one cropped line with Rosetta-HTR | `predict.py` | JSON with transcription, context count and end-token status |
| Exercise the line pipeline without IAM | `smoke_test.py` | A one-batch CPU check with generated data and temporary outputs |
| Read the figure's four full query lines with TrOCR | `experiments/transcribe_iam_demo_lines.py` | Standalone full-line transcriptions in JSON |

The figure demo classifies pre-localized lowercase characters. The paper's **3.92% IAM CER** is a full-line result obtained by fusing a context-driven model with a separate standard OCR model. The public trainer runs the configured branch of Rosetta-HTR. The commands here cover the locally available workflows and their outputs. [Paper, Sections 3–4](https://arxiv.org/html/2603.29450)

### Writer-conditioned cross-attention examples

The red ring marks each query character; blue highlights show labeled glyphs from the same writer that receive strong cross-attention. These are selected character-level examples, not full-line OCR predictions.

<table>
  <tr>
    <td><img src="images/writer_cross_attention_w.png" alt="Cross-attention example for the query character w" width="420"></td>
    <td><img src="images/writer_cross_attention_d.png" alt="Cross-attention example for the query character d" width="420"></td>
  </tr>
  <tr>
    <td align="center"><sub>Query character: w</sub></td>
    <td align="center"><sub>Query character: d</sub></td>
  </tr>
  <tr>
    <td><img src="images/writer_cross_attention_a.png" alt="Cross-attention example for the query character a" width="420"></td>
    <td><img src="images/writer_cross_attention_t.png" alt="Cross-attention example for the query character t" width="420"></td>
  </tr>
  <tr>
    <td align="center"><sub>Query character: a</sub></td>
    <td align="center"><sub>Query character: t</sub></td>
  </tr>
</table>

## 1. Set up the Python environment

Run the commands below from the repository root in Bash or Zsh. Use Python 3.11 or 3.12. The local runs used Python 3.11 and CPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python --version
python -c 'import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__)'
OMP_NUM_THREADS=2 python smoke_test.py
```

If `.venv` already exists, start with the activation command. The smoke test trains one batch, saves and reloads the checkpoint, evaluates one batch, and decodes a generated line. It verifies that the pipeline runs.

The Rosetta trainer selects CUDA, MPS, then CPU with `--device auto`. The commands below use the verified CPU path and `--workers 0`. Weights & Biases and the optional debug plots respectively use `python -m pip install wandb` and `python -m pip install matplotlib`.

## 2. Prepare IAM inputs and writer splits

Obtain the IAM archives through the official dataset access process. For the attention figure, use the page PNGs, ASCII metadata, and XML form annotations. For Rosetta training on cropped lines, you can use the official line PNGs or generate crops from the form images. For the optional word run, use the word PNGs and `words.txt`. [IAM download page](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database)

If you have already extracted IAM, skip the archive commands and set the paths in the next block.

```bash
export IAM_ARCHIVES="/path/to/downloaded/iam/archives"
export IAM_ROOT="$PWD/data/iam_raw"
export IAM_XML="$IAM_ROOT/xml"

mkdir -p "$IAM_ROOT/ascii" "$IAM_XML"
tar -xf "$IAM_ARCHIVES/ascii.tgz" -C "$IAM_ROOT/ascii"
tar -xf "$IAM_ARCHIVES/xml.tgz" -C "$IAM_XML"
for part in formsA-D formsE-H formsI-Z; do
  mkdir -p "$IAM_ROOT/$part"
  tar -xf "$IAM_ARCHIVES/$part.tgz" -C "$IAM_ROOT/$part"
done

# Optional. Run only for the data types you plan to use.
mkdir -p "$IAM_ROOT/lines" "$IAM_ROOT/words"
tar -xf "$IAM_ARCHIVES/lines.tgz" -C "$IAM_ROOT/lines"
tar -xf "$IAM_ARCHIVES/words.tgz" -C "$IAM_ROOT/words"
```

Set paths for the current workspace. Override the right-hand values to use your own extracted files. After extracting the optional official line archive, set `IAM_LINE_IMAGES` to its directory. Leaving it unset uses page crops.

```bash
export IAM_ROOT="${IAM_ROOT:-../mtp-submission/IAM DATASET}"
if [ -d "$IAM_ROOT/xml" ]; then
  export IAM_XML="${IAM_XML:-$IAM_ROOT/xml}"
else
  export IAM_XML="${IAM_XML:-../hello_world/DTrOCR/datasets/iam_words/xml}"
fi
export IAM_SPLITS="${IAM_SPLITS:-data/iam_writer_splits}"
export IAM_LINES_ROOT="${IAM_LINES_ROOT:-data/iam_lines_writer_split}"
export IAM_WORDS_ROOT="${IAM_WORDS_ROOT:-data/iam_words_writer_split}"
export IAM_WORD_IMAGES="${IAM_WORD_IMAGES:-$IAM_ROOT/words}"

test -f "$IAM_ROOT/ascii/forms.txt"
test -f "$IAM_ROOT/ascii/lines.txt"
test -d "$IAM_XML"
```

Expected raw layout. Each `forms*` directory contains page PNG files directly, and `IAM_XML` contains the matching XML files directly.

```text
IAM_ROOT/
  ascii/forms.txt
  ascii/lines.txt
  ascii/words.txt                  # needed for the optional word run
  formsA-D/a01-000u.png
  formsE-H/...
  formsI-Z/...
  lines/a01/a01-000u/a01-000u-00.png   # optional
  words/a01/a01-000u/a01-000u-00-00.png # optional
IAM_XML/
  a01-000u.xml
  ...
```

Create the writer split directories once. This reproduces the local assignment of **591 train, 33 validation, and 33 test writers** using seed 44. The figure data preparation needs only this directory structure and the raw IAM files above. You can also set `IAM_SPLITS=data/iam_words_writer_split` to use the existing local split.

```bash
python - <<'PY'
import os
import random
from pathlib import Path

metadata = Path(os.environ["IAM_ROOT"]) / "ascii/forms.txt"
root = Path(os.environ["IAM_SPLITS"])
writers = sorted({
    row.split()[1] for row in metadata.read_text(encoding="utf-8").splitlines()
    if row.strip() and not row.startswith("#")
})
random.Random(44).shuffle(writers)
held_out = round(0.05 * len(writers))
assert held_out and len(writers) > 2 * held_out
splits = {
    "train": writers[2 * held_out:],
    "valid": writers[:held_out],
    "test": writers[held_out:2 * held_out],
}
for split, ids in splits.items():
    split_dir = root / split
    existing = {p.name for p in split_dir.iterdir() if p.is_dir()} if split_dir.exists() else set()
    if not existing.issubset(ids):
        raise SystemExit(f"Existing split differs from the seeded assignment: {split_dir}")
    for writer in ids:
        (split_dir / writer).mkdir(parents=True, exist_ok=True)
    print(split, len(ids))
PY
```

The preparation command below produces `split/writer/sample.png` and `split/writer/sample.txt` pairs. Run it with `lines` for Rosetta line training. Replace the argument with `words` for the optional word experiment. An output path must be new. Existing prepared data can be used directly.

```bash
python - lines <<'PY'
import os
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

kind = sys.argv[1]
if kind not in {"lines", "words"}:
    raise SystemExit("Choose lines or words.")
iam = Path(os.environ["IAM_ROOT"]).resolve()
split_root = Path(os.environ["IAM_SPLITS"])
output = Path(os.environ["IAM_LINES_ROOT" if kind == "lines" else "IAM_WORDS_ROOT"])
writer_split = {
    writer.name: split
    for split in ("train", "valid", "test")
    for writer in (split_root / split).iterdir() if writer.is_dir()
}
writers = {}
for row in (iam / "ascii/forms.txt").read_text(encoding="utf-8").splitlines():
    if row.strip() and not row.startswith("#"):
        form, writer, *_ = row.split()
        writers[form] = writer

metadata = (iam / f"ascii/{kind}.txt").read_text(encoding="utf-8").splitlines()
image_env = os.environ.get("IAM_LINE_IMAGES" if kind == "lines" else "IAM_WORD_IMAGES")
images = Path(image_env).resolve() if image_env else None
if kind == "words" and images is None:
    images = iam / "words"
if images is not None and not images.is_dir():
    raise SystemExit(f"Image directory does not exist: {images}")
pages = {p.stem: p for d in iam.glob("forms*") for p in d.glob("*.png")} if images is None else {}
if images is None and not pages:
    raise SystemExit("No form PNGs found. Set IAM_LINE_IMAGES or extract the IAM forms.")

output.mkdir(parents=True, exist_ok=False)
counts = Counter()
previous_form, page = None, None
try:
    for row in metadata:
        if not row.strip() or row.startswith("#"):
            continue
        fields = row.split(maxsplit=8)
        if len(fields) != 9 or (kind == "words" and fields[1] != "ok"):
            continue
        sample, text = fields[0], fields[8].replace("|", " ") if kind == "lines" else fields[8]
        form = sample.rsplit("-", 1 if kind == "lines" else 2)[0]
        writer = writers.get(form)
        split = writer_split.get(writer)
        if split is None:
            continue
        if images is not None:
            source = images / form.split("-")[0] / form / f"{sample}.png"
            if not source.is_file() or source.stat().st_size == 0:
                continue
        else:
            if form not in pages:
                continue
            if form != previous_form:
                if page is not None:
                    page.close()
                page, previous_form = Image.open(pages[form]), form
            x, y, w, h = map(int, fields[4:8])
            if w < 1 or h < 1:
                continue
        destination = output / split / writer / f"{sample}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if images is not None:
            destination.symlink_to(source)
        else:
            page.crop((x, y, x + w, y + h)).save(destination)
        destination.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
        counts[split] += 1
finally:
    if page is not None:
        page.close()
if any(not counts[split] for split in ("train", "valid", "test")):
    raise SystemExit(f"One or more splits are empty. Check metadata and image paths: {dict(counts)}")
print(dict(counts))
PY
```

For existing annotated crops, use the same layout with one UTF-8 text file beside each image. The in-context loader needs at least two labeled samples per writer folder. IAM word samples with a failed segmentation status are skipped by the command above.

## 3. Recreate the IAM character-attention figure

Set `IAM_SPLITS` to the same writer assignment used in Section 2. The three commands below rebuild the data, train the model from scratch, then render actual attention weights on IAM line images. A separate output folder is useful when preserving a prior run.

```bash
export GLYPH_DATA="${GLYPH_DATA:-data/iam_context_demo}"
export GLYPH_RUN="${GLYPH_RUN:-checkpoints/iam_context_demo}"

python experiments/iam_context_data.py \
  --iam "$IAM_ROOT" --xml "$IAM_XML" --writer-splits "$IAM_SPLITS" \
  --output "$GLYPH_DATA" --train-writers 180

OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 python -u experiments/iam_context_model.py \
  --data "$GLYPH_DATA" --output "$GLYPH_RUN" --steps 800

OMP_NUM_THREADS=2 python experiments/render_iam_context.py \
  --data "$GLYPH_DATA" --output "$GLYPH_RUN"

python -m json.tool "$GLYPH_RUN/character_experiment_metrics.json"
# macOS
open "$GLYPH_RUN/IAM_Writer_Context_Attention.png"
```

For a figure-only rerun, run the renderer with the existing `forms.json`, `test.npz`, `writer_attention_best.pt` and metrics JSON. Image paths stored in `forms.json` point to the raw IAM pages. If you move those pages to another machine, rebuild the prepared data with the new paths.

| Output | Contents |
|---|---|
| `$GLYPH_DATA/{train,valid,test}.npz` | Images as `[N,32,32]` uint8, integer labels, writer IDs and line IDs |
| `$GLYPH_DATA/forms.json` | Original page paths, line boxes, transcripts and labeled glyph boxes |
| `$GLYPH_RUN/writer_attention_best.pt` | Model weights and validation-selected training step |
| `$GLYPH_RUN/character_experiment_metrics.json` | Metrics by validation step, held-out test accuracy and writer-context controls |
| `$GLYPH_RUN/attention_examples.json` | Four selected successes, with original boxes and actual attention weights |
| `$GLYPH_RUN/IAM_Writer_Context_Attention.png` | Presentation figure |

### Character model architecture and data flow

1. [`experiments/iam_context_data.py`](experiments/iam_context_data.py) joins writer IDs from `forms.txt`, page-space line boxes and transcripts from `lines.txt`, and word component boxes from XML. `line_and_glyphs()` maps well-separated lowercase components left to right to their transcript characters. `make_glyph()` crops the grayscale page, normalizes ink with intensity percentiles, preserves aspect ratio inside a 26 × 26 region, and centers it on a 32 × 32 canvas. It stores the original boxes for rendering.
2. [`experiments/iam_context_model.py`](experiments/iam_context_model.py) groups crop indices by writer and line. `Episodes.sample()` splits lines between support and query. A training step uses six writers, with 48 labeled support glyphs and 16 query glyphs per writer. The 384 images share a CNN forward pass and regroup by writer before attention. Writers with fewer than two usable lines do not form episodes.
3. `WriterAttention.encode()` adds a grayscale channel and scales pixels to `[0,1]`. The shared encoder has three convolutions, batch normalization, GELU, max pooling, adaptive average pooling, and a linear projection. It produces a 96-dimensional embedding per crop.
4. `WriterAttention.attend()` L2-normalizes the query and support embeddings, divides cosine scores by temperature `0.10`, and applies softmax over support glyphs. The attention tensor has shape `[6,16,48]` during training. Multiplying it by one-hot support labels gives `[6,16,26]` letter probabilities. The prediction is the letter with the highest sum of support weights.
5. Training adds cross-entropy for the standalone classifier on all crops and a negative log-probability for the attention branch on query letters represented in support. Both losses update the shared CNN. The default run uses AdamW with learning rate `0.002`, 800 training steps, and validation every 100 steps. Selection uses validation attention accuracy on covered queries.
6. [`experiments/render_iam_context.py`](experiments/render_iam_context.py) reloads the checkpoint and applies the same crop normalization to held-out cases. It chooses correct examples for `w`, `d`, `a` and `t`. It keeps the ten strongest context-glyph weights, rescales their original page boxes into line-display coordinates, and maps those weights to blue overlay opacity. The red circle marks the supplied query box.

| CNN stage | Shape per crop |
|---|---|
| Input after normalization | `[1,32,32]` |
| 5 × 5 convolution, stride 2 | `[16,16,16]` |
| 3 × 3 convolution | `[32,16,16]` |
| 2 × 2 max pool | `[32,8,8]` |
| 3 × 3 convolution | `[48,8,8]` |
| Adaptive average pool, flatten, projection | `[48,4,4] → [768] → [96]` |

The recorded training archive had 10,790 extracted glyphs from 172 writers, of which **167 writers** qualified for episodic training. The test measured **335/406 correct (82.5%)** across 23 held-out writers. On the **273 identical queries** covered by both support sets, same-writer attention got **246/273 (90.1%)** and different-writer attention got **205/273 (75.1%)**. These are character accuracy measurements for pre-localized glyphs. The four figure panels are selected successes.

### Optional standalone full-line readout

In a Python environment with the main requirements installed, install Transformers and run the readout.

```bash
python -m pip install 'transformers==4.57.6'
python experiments/transcribe_iam_demo_lines.py \
  --examples "$GLYPH_RUN/attention_examples.json" \
  --model microsoft/trocr-base-handwritten

# After caching the model, run without network access.
HF_HUB_OFFLINE=1 python experiments/transcribe_iam_demo_lines.py \
  --examples "$GLYPH_RUN/attention_examples.json" --offline
```

The script crops the full query line as RGB, sends it through the TrOCR processor and model, decodes token IDs, and writes `standalone_line_transcriptions.json` beside the example JSON. The cached model pointed to by the default ID was already fine-tuned on IAM. These four selected lines are a qualitative readout. [TrOCR model card](https://huggingface.co/microsoft/trocr-base-handwritten)

## 4. Train and run the Rosetta-HTR line model

### Match the paper's line-model configuration

Use `icl_config_IAMLines` for the original CNN–Transformer with eight decoder layers and four attention heads. This config uses aspect-ratio-preserving 32-pixel line normalization to make local training practical. The same image-only normalization is used for training, validation and prediction. Set the minimum and initial context in [the config](config/icl_config_IAMLines.py). The legacy config remains available for retired checkpoints trained with its preprocessing.

Prepare IAM Lines in Section 2 and add readable font files to the two font directories. Training uses rendered IAM training transcripts and real handwriting. The initial mixture is 80% synthetic and decays to 20%. To run the validation-driven size curriculum, omit `--context-lines` and use a positive `--valid-interval`. That override sets a cap. Where a writer has fewer samples, the data loader uses the available context lines.

```bash
export ICL_RUN="checkpoints/rosetta_iam_lines"
export OCR_RUN="checkpoints/rosetta_iam_ocr"
export TRAIN_FONTS="/path/to/training/fonts"
export VALID_FONTS="/path/to/validation/fonts"
mkdir -p "$ICL_RUN" "$OCR_RUN"

# Short ICL pilot with two labeled context lines.
OMP_NUM_THREADS=3 python -u generic_trainer.py \
  --config icl_config_IAMLines --mode train --data-mode mixed \
  --dataset-root "$IAM_LINES_ROOT" --train-fonts "$TRAIN_FONTS" --valid-fonts "$VALID_FONTS" \
  --from-scratch --epochs 3 --max-batches 140 --context-lines 2 --valid-interval 0 \
  --device cpu --workers 0 --output-dir "$ICL_RUN" --results-json "$ICL_RUN/results.json"

# Train the same CNN–Transformer as a standalone OCR branch.
OMP_NUM_THREADS=2 python -u generic_trainer.py \
  --config ocr_config_IAMLines --mode train --data-mode real --dataset-root "$IAM_LINES_ROOT" \
  --from-scratch --epochs 2 --max-batches 80 --valid-interval 0 \
  --device cpu --workers 0 --output-dir "$OCR_RUN" --results-json "$OCR_RUN/results.json"

export ICL_CKPT="$(find "$ICL_RUN" -maxdepth 1 -name 'icl_*_scratch.pt' | head -n 1)"
export OCR_CKPT="$(find "$OCR_RUN" -maxdepth 1 -name 'ocr_*_scratch.pt' | head -n 1)"

# Compare raw CER for the contextual model, standalone OCR and their fusion.
OMP_NUM_THREADS=3 python -m experiments.evaluate_rosetta_iam_lines \
  --dataset-root "$IAM_LINES_ROOT" --checkpoint "$ICL_CKPT" --ocr-checkpoint "$OCR_CKPT" \
  --split test --writers 12 --context-lines 2 --device cpu --output "$ICL_RUN/held_out_pilot.json"

# Predict one line with both branches.
python predict.py --config icl_config_IAMLines --checkpoint "$ICL_CKPT" \
  --ocr-checkpoint "$OCR_CKPT" --device cpu --query "/path/to/query.png" \
  --context "/path/to/context_1.png" "First context transcript" \
  --context "/path/to/context_2.png" "Second context transcript"
```

The standard OCR config reads the query alone. The contextual config uses the query plus labeled lines. When both checkpoints are supplied, `predict.py` adds `ocr_transcription` and `fused_transcription` to its JSON. The fusion aligns character sequences by edit distance and uses the higher-confidence branch at aligned characters, taking the standard OCR character at an out-of-context position. The sampled evaluator also reports context-mapped TER, context character coverage, and EOS counts. Use the validation split for checkpoint selection. Short pilots verify the pipeline and do not reproduce published benchmark scores.

### Recorded IAM line pilot

The line preparation command produced 11,866 training lines, 745 validation
lines, and 742 test lines under the seeded writer-disjoint split. The recorded
CPU pilots ran for 420 ICL optimizer steps and 160 OCR optimizer steps. In a
deliberate two-pair overfit check with the original ICL model, both IAM training
queries decoded exactly, including the end token, after 60 updates. On 12
held-out writers, the two pilot checkpoints produced whitespace-only
transcriptions and scored 100% CER. The two labeled lines covered 93.2% of
the reference characters on that sample. The runs checked the software path
and did not establish held-out recognition quality or reproduce Table 2.

For a larger experiment on a CUDA machine, use the same line, font, and
checkpoint arguments with `--device cuda`. Remove `--max-batches` to use the
complete epoch, set a larger total with `--epochs`, enable validation, and
resume from the appropriate branch's full checkpoint. Keep a separate
validation and test record for each branch and fusion.


### Real handwritten lines

Prepare the line data in Section 2 and run one epoch from scratch. The real-data loader samples one query per eligible writer per training epoch. The default batch size is one. Remove a `--max-batches` limit to run the full loader.

```bash
export LINE_RUN="${LINE_RUN:-checkpoints/iam_lines_real}"
mkdir -p "$LINE_RUN"

OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -u generic_trainer.py \
  --mode train --data-mode real --dataset-root "$IAM_LINES_ROOT" \
  --from-scratch --epochs 1 --valid-interval 0 --context-lines 1 \
  --device cpu --workers 0 --no-augmentation \
  --output-dir "$LINE_RUN" --results-json "$LINE_RUN/results.json"

export LINE_CKPT="$(find "$LINE_RUN" -maxdepth 1 -type f -name 'icl_*_scratch.pt' | head -n 1)"
test -n "$LINE_CKPT" && test -f "$LINE_CKPT"
```

For a small real-data integration check, append `--max-batches 2` to the training command and set `LINE_RUN` to a separate output directory. A one-epoch checkpoint demonstrates execution. Useful OCR requires a sufficiently trained, architecture-compatible checkpoint.

### Resume to a total of 50 epochs

Pass the **full checkpoint** including optimizer state. The argument `--epochs 50` is the total, including epochs already saved. To resume again after an interruption, set `LINE_CKPT` to the most recently saved `*_loaded.pt` file.

```bash
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -u generic_trainer.py \
  --mode train --data-mode real --dataset-root "$IAM_LINES_ROOT" \
  --checkpoint "$LINE_CKPT" --epochs 50 --valid-interval 0 --context-lines 1 \
  --device cpu --workers 0 --no-augmentation \
  --output-dir "$LINE_RUN" --results-json "$LINE_RUN/results.json"

export LINE_CKPT="$(find "$LINE_RUN" -maxdepth 1 -type f -name 'icl_*_loaded.pt' | head -n 1)"
python -m json.tool "$LINE_RUN/results.json"
```

`results.json` is updated after each saved epoch. It records the completed epoch, optimizer steps, mean training loss, available CER/TER metrics, context cap, and elapsed seconds. `--valid-interval 0` skips validation during training. To enable validation and best-checkpoint selection, use a positive interval such as `--valid-interval 10`. Omit the fixed `--context-lines` override if running the configured validation-driven context curriculum.

### Mixed and synthetic data

Use directories containing readable `.ttf`, `.otf` or `.ttc` fonts. Supply separate training and validation fonts for meaningful synthetic validation. The optional `<font_folder>_fontsize_dict.json` supplies sizes by filename.

```bash
export TRAIN_FONTS="/path/to/training/fonts"
export VALID_FONTS="/path/to/validation/fonts"

# Train on real handwriting mixed with IAM transcripts rendered in fonts.
python -u generic_trainer.py --mode train --data-mode mixed \
  --dataset-root "$IAM_LINES_ROOT" --train-fonts "$TRAIN_FONTS" \
  --valid-fonts "$VALID_FONTS" --epochs 1 --device cpu --workers 0 \
  --output-dir checkpoints/iam_lines_mixed \
  --results-json checkpoints/iam_lines_mixed/results.json

# Run a two-batch synthetic smoke check using random text and local fonts.
python -u generic_trainer.py --mode train --data-mode synthetic --random-text \
  --train-fonts "$TRAIN_FONTS" --valid-fonts "$VALID_FONTS" \
  --epochs 1 --max-batches 2 --device cpu --workers 0 --no-augmentation \
  --output-dir checkpoints/synthetic_check
```

The supplied config starts mixed runs at 90% synthetic and decays to 20% across 500 epochs. The mixed dataset yields 10,000 samples per epoch. The config also controls image augmentation, context size, dropout, tokenizer mapping, decoder width and depth, and optimizer learning rate. The shipped parameters differ from some of the paper's settings. [Configuration](config/icl_config_CNNTrAutoreg.py)

### Evaluate a checkpoint

```bash
OMP_NUM_THREADS=2 python generic_trainer.py --mode evaluate \
  --dataset-root "$IAM_LINES_ROOT" --checkpoint "$LINE_CKPT" \
  --split test --context-lines 4 --device cpu --workers 0
```

Use `--split valid` while selecting a checkpoint. An optional `--max-batches 2` makes a quick check. The ICL evaluation reports TER against the context-mapped targets. An out-of-context symbol such as `*` is a valid target for TER when the character is missing from the context dictionary.

### Predict from a query image and same-writer examples

```bash
python predict.py --checkpoint "$LINE_CKPT" --device cpu \
  --query "/path/to/query.png" \
  --context "/path/to/context_1.png" "Exact transcription of the first context line." \
  --context "/path/to/context_2.png" "Exact transcription of the second context line." \
  --max-length 200
```

To run that command on the prepared dataset without typing paths or transcripts, use the next block. It chooses one test writer, takes the first crop as the query and supplies up to four different crops from that writer as context.

```bash
python - <<'PY'
import os
import subprocess
import sys
from pathlib import Path

folder = Path(os.environ["IAM_LINES_ROOT"]) / "test"
for writer in sorted(p for p in folder.iterdir() if p.is_dir()):
    images = sorted(p for p in writer.glob("*.png") if p.with_suffix(".txt").is_file())
    if len(images) >= 2:
        break
else:
    raise SystemExit("No test writer has at least two labeled PNGs.")
query, *contexts = images[:5]
args = [sys.executable, "predict.py", "--checkpoint", os.environ["LINE_CKPT"],
        "--device", "cpu", "--query", str(query), "--max-length", "200"]
for context in contexts:
    args.extend(["--context", str(context), context.with_suffix(".txt").read_text(encoding="utf-8").strip()])
subprocess.run(args, check=True)
PY
```

The output fields are `transcription`, `context_lines`, and `ended_with_eos`. When the last field is false, decoding did not emit its end token. The query transcript is not needed for prediction. Context transcript and image order must match. Use separate crops at a similar scale to the training lines, up to the configured limit of 12 examples.

### Rosetta-HTR architecture and data flow

| File | Where and how data changes |
|---|---|
| [`data/init_rosetta_data.py`](data/init_rosetta_data.py) | Builds real, synthetic or mixed datasets, then selects the collator and batches. |
| [`data/real_icl_dataset.py`](data/real_icl_dataset.py) | Reads grayscale or RGB images as RGB, reads transcripts, samples distinct context and query crops for the same writer, adjusts scale when needed, adds white margins, and stacks context lines with masks. |
| [`data/synth_img_generator.py`](data/synth_img_generator.py) | Renders synthetic text with fonts. The collator pads to common dimensions, adds a separator, and vertically combines context images and the query into `[B,3,H,W]`. Its mask labels padding, context, separator and query as `0,1,2,3` respectively. |
| [`tokenizer/icl_tokenizer.py`](tokenizer/icl_tokenizer.py) | Builds a per-example transcript dictionary. The relative mapping assigns tokens in order of first appearance in the context, with fixed entries for items such as spaces and punctuation. Missing query characters use the out-of-context token. |
| [`tokenizer/generic_tokenizer.py`](tokenizer/generic_tokenizer.py) | Prepares context IDs, labels and shifted decoder inputs for teacher forcing. It supplies a start token and can corrupt eligible training tokens. |
| [`model/fcn_encoder.py`](model/fcn_encoder.py) | Downsamples image pixels to a feature map and remaps the mask at feature resolution. |
| [`model/generic_model.py`](model/generic_model.py) | Flattens the position-encoded feature map into visual memory. The Transformer sees context text as its prefix and cross-attends to visual memory. Training aligns query labels and computes the loss. Inference greedily generates IDs up to EOS or the length limit. |
| [`generic_trainer.py`](generic_trainer.py) | Runs forward and backward passes, updates optimizer and curricula, evaluates validation batches, and saves checkpoints and per-epoch JSON. |
| [`predict.py`](predict.py) | Loads weights, assembles the images and text prefix, runs autoregressive inference, and decodes contextual IDs back to characters with the same dictionary. |

## 5. Optional IAM Words reference run

Use the prepared word root from Section 2 by running the preparation block as `python - words`, or point `IAM_WORDS_ROOT` at the existing local dataset. This workflow is useful for comparing with the recorded word experiment.

```bash
export WORD_RUN="${WORD_RUN:-checkpoints/iam_words_repeat}"
mkdir -p "$WORD_RUN"
set -o pipefail

OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -u generic_trainer.py \
  --mode train --data-mode real --dataset-root "$IAM_WORDS_ROOT" \
  --from-scratch --epochs 50 --context-lines 1 --no-augmentation \
  --valid-interval 0 --device cpu --workers 0 \
  --output-dir "$WORD_RUN" --results-json "$WORD_RUN/results.json" \
  2>&1 | tee "$WORD_RUN/train.log"

export WORD_CKPT="$(find "$WORD_RUN" -maxdepth 1 -type f -name 'icl_*_scratch.pt' | head -n 1)"
OMP_NUM_THREADS=2 python generic_trainer.py --mode evaluate \
  --dataset-root "$IAM_WORDS_ROOT" --checkpoint "$WORD_CKPT" \
  --split test --context-lines 1 --max-length 24 --device cpu --workers 0
```

The recorded IAM Words run had **591 optimizer steps per epoch** and **29,550 steps after 50 epochs**. Its held-out prediction test produced zero exact matches on 132 words. A single labeled context word covered only 25.3% of the reference characters in that test. These limits motivated the line-based figure experiment. The recorded validation and prediction JSON used a sampled set of 132 queries. The evaluation command above uses the selected full split and prints context-mapped TER.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Missing fonts or font-size metadata | Use `--data-mode real` for handwritten crops. Mixed and synthetic modes need actual font files passed through `--train-fonts` and `--valid-fonts`. |
| Missing transcription or fewer than two writer crops | Confirm each image has a same-stem UTF-8 `.txt` file and its writer has at least two usable samples. |
| A prepared dataset moves and PNGs no longer load | Word and official-line preparation can use symlinks. Keep extracted source images in place or rebuild the dataset with the new paths. |
| Missing page when rendering | Rebuild `forms.json` through the demo preparation command after moving IAM pages. |
| Checkpoint keys or dimensions differ | Use the config and tokenizer settings that produced the checkpoint. `writer_attention_best.pt` belongs to the character demo. Rosetta commands expect a Rosetta checkpoint. |
| Checkpoint save fails mid-run | Free disk space. Saving creates a temporary file before replacing the previous checkpoint, so allow space for an extra full checkpoint. Then resume from the last saved full checkpoint. |
| Quick run hangs with loader processes | Use `--workers 0 --device cpu`, as verified locally. |
| The model repeats `*` or hits the decode cap | Check context character coverage, the checkpoint's training quality, and the end-token status. For evaluation, retain the configured limit and report failures honestly. |

## Citation

```bibtex
@article{simon2026few,
  title={Few-shot Writer Adaptation via Multimodal In-Context Learning},
  author={Simon, Tom and Nicolas, Stephane and Tranouez, Pierrick and Chatelain, Clement and Paquet, Thierry},
  journal={arXiv preprint arXiv:2603.29450},
  year={2026}
}
```



source .venv/bin/activate

DEMO=checkpoints/rosetta_presentation
CKPT="$DEMO/rosetta_two_training_pairs.pt"
DATA=data/iam_lines_writer_split/train

# Example 1 — expected: on February 20 .
python predict.py --config icl_config_IAMLines --checkpoint "$CKPT" \
  --device cpu --max-length 70 \
  --query "$DATA/000/a01-077u-08.png" \
  --context "$DATA/000/a05-125-05.png" "in Old Palace Yard . About 2,000" \
  --context "$DATA/000/a05-116-01.png" "and her illegitimate baby . For the most" \
  --context "$DATA/000/a05-125-07.png" "on disarmament ." \
  --save-input-image "$DEMO/example_1_replay.png"

# Example 2 — expected: American administration .
python predict.py --config icl_config_IAMLines --checkpoint "$CKPT" \
  --device cpu --max-length 70 \
  --query "$DATA/001/a01-072x-07.png" \
  --context "$DATA/001/a01-072x-02.png" "once-and-for-all cash offer of 357million . President" \
  --context "$DATA/001/a01-072x-01.png" "dollar reserves . Dr. Adenauer's answer is the" \
  --context "$DATA/001/a01-072x-06.png" "run the obvious risks in upsetting the new" \
  --save-input-image "$DEMO/example_2_replay.png"




open checkpoints/rosetta_presentation/example_{1,2}_replay.png