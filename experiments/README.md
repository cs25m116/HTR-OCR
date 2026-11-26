# IAM writer-conditioned character attention

This experiment recreates the **qualitative attention demonstration** from the Rosetta-HTR paper with a small, separately trained model and new IAM examples. It classifies one pre-localized lowercase character at a time. The figure shows selected correct predictions for `w`, `d`, `a` and `t` from four held-out writers. The scores are character classification accuracy for this experiment. The paper reports full-line CER after fusing two OCR models.

## Presentation summary

- The query is the crop marked in red. A CNN encodes that crop and the annotated glyph candidates from other lines by the same writer. Softmax over the query–support similarities produces the blue weights. Each support label receives its glyph's attention weight, and the model predicts the label with the largest total.
- The checkpoint was selected on validation accuracy for covered query characters after 800 training steps. The archive contained 10,790 glyph crops from 172 IAM writers. The training sampler used the 167 writers with at least two usable lines. Training, validation and test writers were disjoint.
- The test includes 406 pre-localized glyphs from 23 writers. Same-writer attention correctly classified 335 of 406 queries (82.5%). With the target character present in context, it classified 335 of 367 (91.3%), compared with 307 of 367 (83.7%) for the same encoder's standalone classifier.
- On the 273 identical queries covered by both support sets, the model got 246 correct with same-writer examples and 205 with different-writer examples. The standalone classifier got 231 correct.
- IAM's XML supplies connected components at the word level. The extractor keeps lowercase words whose filtered components can be matched left-to-right with the transcription. These are approximate glyph annotations and select for well-separated handwriting. The query crop is supplied to the model, and its label is used only for training or scoring. There is no full-line segmentation or autoregressive line decoding in the attention model.
- The separate TrOCR JSON is an optional full-line readout of the four figure queries. TrOCR was previously fine-tuned on IAM. This four-line demonstration does not establish a benchmark OCR score or a fusion gain.

## Re-run from the repository root

Use the IAM page PNGs, the associated `ascii/forms.txt` and `ascii/lines.txt`, and the IAM XML form annotations. The writer-split path must contain `train/`, `valid/` and `test/` with writer IDs as directory names.

```bash
python experiments/iam_context_data.py \
  --iam "/path/to/IAM DATASET" --xml /path/to/iam/xml \
  --writer-splits data/iam_words_writer_split --output data/iam_context_demo

OMP_NUM_THREADS=3 python experiments/iam_context_model.py \
  --data data/iam_context_demo --output checkpoints/iam_context_demo --steps 800

python experiments/render_iam_context.py \
  --data data/iam_context_demo --output checkpoints/iam_context_demo
```

The optional line readout needs a Transformers environment with the TrOCR checkpoint.

```bash
python experiments/transcribe_iam_demo_lines.py \
  --examples checkpoints/iam_context_demo/attention_examples.json --offline
```

[Rosetta-HTR paper](https://arxiv.org/abs/2603.29450) · [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) · [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten)
