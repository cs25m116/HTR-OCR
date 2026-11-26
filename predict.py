import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import ImageOps, UnidentifiedImageError

from data.real_icl_dataset import load_line_image, prepare_line, stack_context_lines
from data.synth_img_generator import collate_fn
from model.generic_model import GenericModel
from tokenizer.generic_tokenizer import GenericTokenizers
from utils.fusion import fuse_predictions
from utils.utils import load_checkpoint, load_config, select_device


class LineRecognizer:
    def __init__(self, checkpoint_path, config, device):
        tasks = config.model_config.training_tasks
        if not tasks or tasks[0] not in {"icl", "ocr"}:
            raise ValueError("Line prediction requires an autoregressive ICL or OCR configuration.")
        self.task = tasks[0]
        decoder = getattr(config.model_config.decoders, self.task)
        if not decoder.is_autoreg:
            raise ValueError("Line prediction requires an autoregressive ICL or OCR configuration.")
        self.config = config
        self.device = device
        self.with_context = decoder.with_context
        self.tokenizers = GenericTokenizers(config)
        self.model = GenericModel(config.model_config, self.tokenizers)
        self.checkpoint = load_checkpoint(self.model, checkpoint_path)
        self.model.to(device).eval()

    def _line_tensor(self, path):
        image = load_line_image(path)
        line_height = self.config.data_config.get("line_height")
        if line_height is not None:
            image = prepare_line(image, line_height)
        else:
            image = ImageOps.expand(image, (15, 7, 7, 7), fill="white")
        return TF.to_tensor(image)

    def _image_inputs(self, query, context):
        if self.with_context:
            limit = self.config.data_config.max_num_context_lines
            if not 1 <= len(context) <= limit:
                raise ValueError(f"Supply 1 to {limit} context lines.")
        elif context:
            raise ValueError("The configured standard OCR branch reads the query line alone.")

        transcripts = [" ".join(text.split()) for _, text in context]
        if any(not text or "ⓝ" in text for text in transcripts):
            raise ValueError("Each context image needs a nonempty, single-line transcription.")

        query_image = self._line_tensor(query)
        query_mask = torch.zeros((1, *query_image.shape[-2:]), dtype=torch.uint8)
        sample = {"all_images": [query_image], "all_images_masks": [query_mask], "all_texts": [""]}
        if self.with_context:
            context_image, context_mask = stack_context_lines([self._line_tensor(path) for path, _ in context])
            sample["all_images"].insert(0, context_image)
            sample["all_images_masks"].insert(0, context_mask)
            sample["all_texts"].insert(0, "ⓝ".join(transcripts))
        return sample

    @torch.inference_mode()
    def recognize(self, query, context, max_length, input_image_path=None):
        sample = self._image_inputs(query, context)
        batch = collate_fn([sample], with_context=self.with_context, padding_value=1,
                           tokenizers=self.tokenizers, max_error_rate=0)
        images, masks = batch["images"], batch["images_masks"]
        height, width = images.shape[-2:]
        pad = (0, max(0, (self.checkpoint.get("target_W") or 0) - width),
               0, max(0, (self.checkpoint.get("target_H") or 0) - height))
        images = F.pad(images, pad, value=1)
        if input_image_path is not None:
            image = (images[0].clamp(0, 1) * 255).round().to(torch.uint8)
            TF.to_pil_image(image).save(input_image_path)
        images = images.to(self.device)
        masks = F.pad(masks, pad, value=0).to(self.device)
        features, feature_masks = self.model.encoder(images, masks)
        inputs = batch[self.task]
        context_ids = inputs["ctxt_ids"].to(self.device) if self.with_context else None
        outputs = self.model.generate({
            "fw_2D": features,
            "fw_masks_2D": feature_masks,
            self.task: {"ctxt_ids": context_ids},
        }, max_len=max_length)

        output_ids = outputs["output_ids"].cpu()
        tokenizer = self.tokenizers[self.task]
        if self.task == "icl":
            transcript = tokenizer.decode_output_ids(output_ids, inputs["reference_dicts"])[0]
            mapping = {token: char for char, token in inputs["reference_dicts"][0].items()}
            characters = {
                idx: mapping.get(token, "ⓔ") for idx, token in tokenizer.inv_vocab.items()
                if token not in tokenizer.special_tokens or idx == tokenizer.ooc_token_id
            }
        else:
            transcript = tokenizer.decode_output_ids(output_ids, before="<end>")[0]
            characters = tokenizer.ids_to_tokens

        ids = output_ids[0]
        end = tokenizer.eos_token_id
        confidences = outputs["logits"][0].softmax(-1).cpu().gather(1, ids[:, None]).flatten()
        scores = []
        for index, confidence in zip(ids.tolist(), confidences.tolist()):
            if index == end:
                break
            char = characters.get(index)
            if char is not None and len(char) == 1:
                scores.append((char, confidence))

        return {
            "transcription": transcript,
            "context_lines": len(context),
            "ended_with_eos": bool((ids == end).any()),
        }, scores


def predict(query, context, checkpoint_path, config, device, max_length):
    recognizer = LineRecognizer(checkpoint_path, config, device)
    result, _ = recognizer.recognize(query, context, max_length)
    return result


def main():
    parser = argparse.ArgumentParser(description="Transcribe a handwriting line, optionally with labeled context and OCR fusion")
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--context", nargs=2, metavar=("IMAGE", "TEXT"), action="append", default=[])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", default="icl_config_CNNTrAutoreg")
    parser.add_argument("--ocr-checkpoint", type=Path, help="Optional standalone OCR checkpoint for confidence fusion")
    parser.add_argument("--ocr-config", default="ocr_config_IAMLines")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--save-input-image", type=Path,
                        help="Save the exact collated model input as a PNG")
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    try:
        device = select_device(args.device)
        recognizer = LineRecognizer(args.checkpoint, load_config(args.config), device)
        result, context_scores = recognizer.recognize(
            args.query, args.context, args.max_length, input_image_path=args.save_input_image
        )
        if args.ocr_checkpoint:
            if recognizer.task != "icl":
                raise ValueError("Fusion requires an ICL checkpoint and a separate OCR checkpoint.")
            standard = LineRecognizer(args.ocr_checkpoint, load_config(args.ocr_config), device)
            if standard.task != "ocr":
                raise ValueError("--ocr-config must select a standard OCR model.")
            ocr_result, ocr_scores = standard.recognize(args.query, [], args.max_length)
            result["ocr_transcription"] = ocr_result["transcription"]
            result["fused_transcription"] = fuse_predictions(context_scores, ocr_scores)
    except (FileNotFoundError, ImportError, ValueError, RuntimeError, UnidentifiedImageError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
