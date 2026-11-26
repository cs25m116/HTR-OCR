import os
import argparse
import math
import random
from time import perf_counter
from itertools import islice
from pathlib import Path
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import json

from tokenizer.generic_tokenizer import GenericTokenizers
from model.dropout_scheduler import DropoutScheduler
from model.generic_model import GenericModel
from data.init_rosetta_data import init_dataloaders
from utils.utils import (
    character_error_rate as cer, ctc_greedy_decode, define_checkpoint_name,
    load_checkpoint, load_config, select_device,
)


class Trainer:
    def __init__(self, config, model, tokenizers, train_loader, valid_synth_loaders=None,
                 valid_real_loader=None, device="cuda", lr=1e-4, weight_decay=0.0,
                 save_path=None, pad_token_id=0):

        self.config = config
        self.training_tasks = config.model_config.training_tasks
        self.model_config = config.model_config
        self.model = model.to(device)
        self.tokenizers = tokenizers
        self.train_loader = train_loader
        self.valid_synth_loaders = valid_synth_loaders or {}
        self.valid_real_loader = valid_real_loader

        self.device = device
        self.num_epochs = config.train_config.num_epochs
        self.save_path = Path(save_path or "checkpoints")
        self.max_batches = config.train_config.get("max_batches")
        self.max_length = config.train_config.get("max_length", 200)
        self.results_path = config.train_config.get("results_json")
        self.pad_token_id = pad_token_id

        self.dropout_scheduler = DropoutScheduler(encoder_config=config.model_config.encoder,
                                                  fcn_encoder=self.model.encoder)

        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

        self.best_valid_metric = float("inf")
        self.best_metric = self.config.train_config.best_metric
        self.current_p_synth = self.config.data_config.start_p_synth
        self.current_num_context_lines = self.config.data_config.start_num_context_lines
        self.max_num_context_lines = self.config.data_config.max_num_context_lines
        self.is_only_data_synth = config.data_config.end_p_synth ==1.0

        self.valid_cer_threashold = self.config.train_config.valid_cer_threashold

        self.target_H = None
        self.target_W = None

    def p_synth_update(self):
        """
        Dynamically updates the p_synth probability in the dataset.
        Allows resuming training at a given epoch without restarting the decay from 0.

        Args:
            self.epoch (int): current epoch (0-indexed)
            self.config.data_config.start_epoch_p_synth (int): epoch from which the decay starts
            self.config.data_config.end_epoch_p_synth (int): epoch at which the decay stops
        """
        start_p = self.config.data_config.start_p_synth
        end_p = self.config.data_config.end_p_synth
        start_epoch = getattr(self.config.data_config, "start_epoch_p_synth", 0)
        end_epoch = self.config.data_config.end_epoch_p_synth

        # Before the start: no decay yet
        if self.epoch <= start_epoch:
            new_p = start_p
        # After the end: final value reached
        elif self.epoch >= end_epoch:
            new_p = end_p
        else:
            # Normalized progress between start_epoch and end_epoch
            progress = (self.epoch - start_epoch) / (end_epoch - start_epoch)
            new_p = start_p + (end_p - start_p) * progress

        # Dataset update
        if hasattr(self.train_loader.dataset, "set_p_synth"):
            self.train_loader.dataset.set_p_synth(new_p)
        self.current_p_synth = new_p

    def train(self, expe_name, start_epoch=0):
        if self.config.train_config.use_wandb:
            import wandb

            wandb.init(project="Hybrid_Rosetta", name=expe_name)
            wandb.watch(self.model, log="all")

        for epoch in range(start_epoch, self.num_epochs):
            self.epoch = epoch
            started_at = perf_counter()
            self.p_synth_update()
            self.dropout_scheduler.update_dropout_rate(self.epoch)

            #=== TRAIN PASS ===
            metrics = self.train_generic_epoch()
            if self.config.train_config.use_wandb:
                for key, value in metrics.items():
                    if len(value) > 0:
                        wandb.log({f"train {key}": np.mean(value)}, step=self.epoch)

                wandb.log({"synth ratio": self.current_p_synth}, step=self.epoch)
                wandb.log({"dropout rate": self.dropout_scheduler.current_dropout_rate}, step=self.epoch)
                wandb.log({"current_num_context_lines": self.current_num_context_lines}, step=self.epoch)

            # === VALID PASSES ===
            valid_interval = self.config.train_config.valid_interval
            if valid_interval and (epoch + 1) % valid_interval == 0:
                mean_best_metric = float("inf")
                for name, valid_synth_loader in self.valid_synth_loaders.items():
                    synth_metrics = self.evaluate_one_epoch(valid_synth_loader,
                                                            apply_ttt=False)
                    if self.config.train_config.use_wandb:
                        for key, value in synth_metrics.items():
                            if len(value) > 0:
                                wandb.log({f"val {name} {key}": np.mean(value)}, step=self.epoch)

                    if synth_metrics.get(self.best_metric):
                        mean_best_metric = np.mean(synth_metrics[self.best_metric])

                # === REAL VALID PASS ===
                if self.valid_real_loader is not None:
                    real_metrics = self.evaluate_one_epoch(self.valid_real_loader,
                                                               apply_ttt=False)
                    if self.config.train_config.use_wandb:
                        for key, value in real_metrics.items():
                            if len(value) > 0:
                                wandb.log({f"valid real {key}": np.mean(value)}, step=self.epoch)


                    if real_metrics.get(self.best_metric):
                        mean_best_metric = np.mean(real_metrics[self.best_metric])

                # === UPDATE the number of lines in the context ===
                if  mean_best_metric< self.valid_cer_threashold and self.current_num_context_lines < self.max_num_context_lines:
                    self.set_context_lines(self.current_num_context_lines + 1)
                    print(f"Update Current num context lines to : {self.current_num_context_lines} lines")

                # === SAVE the best model ===
                if mean_best_metric < self.best_valid_metric:
                    self.best_valid_metric = mean_best_metric
                    self.save_model(checkpoint_name='best_'+expe_name)
                    print(f"Save the best model with {self.best_metric}={mean_best_metric} at epoch {self.epoch}")
            record = {
                "epoch": epoch + 1,
                "optimizer_steps": len(metrics["losses"]),
                "mean_training_loss": float(np.mean(metrics["losses"])),
                "context_lines": self.current_num_context_lines,
                "elapsed_seconds": round(perf_counter() - started_at, 2),
            }
            for key, name in (("ters", "mean_training_ter"), ("cers", "mean_training_cer"),
                              ("cers_ctc", "mean_training_ctc_cer")):
                if metrics[key]:
                    record[name] = float(np.mean(metrics[key]))
            self.save_model(expe_name, epoch_metrics=record)
            self.record_epoch(record)

    def record_epoch(self, record):
        if self.results_path is None:
            return
        path = Path(self.results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"epochs": []}
        records = {entry["epoch"]: entry for entry in results["epochs"]}
        records[record["epoch"]] = record
        results["epochs"] = [records[epoch] for epoch in sorted(records)]
        results["target_epochs"] = self.num_epochs
        results["completed_epochs"] = record["epoch"]
        results["training_status"] = "complete" if record["epoch"] >= self.num_epochs else "in_progress"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


    def set_context_lines(self, count):
        self.current_num_context_lines = min(count, self.max_num_context_lines)
        for loader in (self.train_loader, self.valid_real_loader, *self.valid_synth_loaders.values()):
            if loader is None:
                continue
            dataset = loader.dataset
            datasets = ((dataset.real_dataset, dataset.synth_dataset)
                        if hasattr(dataset, "real_dataset") else (dataset,))
            for source in datasets:
                source.num_context_lines = self.current_num_context_lines

    def evaluate(self, start_epoch=0):
        self.epoch = start_epoch
        metrics = self.evaluate_test_one_epoch(self.valid_real_loader)
        for key, values in metrics.items():
            if values:
                print(f"{self.config.data_config.real_dataset} {key}: "
                      f"{np.mean(values):.2%} (median {np.median(values):.2%})")
        return metrics

    def batch_progress(self, loader, description):
        total = len(loader)
        if self.max_batches is not None:
            total = min(total, self.max_batches)
        return tqdm(islice(loader, total), total=total, desc=description)

    def move_to_device(self, obj):
        """
        Recursively moves tensors (or PyTorch structures) to the specified device.
        """
        if torch.is_tensor(obj):
            return obj.to(self.device)
        elif isinstance(obj, dict):
            return {k: self.move_to_device(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.move_to_device(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(self.move_to_device(v) for v in obj)
        else:
            return obj


    def plot_the_ith_image(self, images, index=0):
        import matplotlib.pyplot as plt

        img = images[index].cpu().permute(1, 2, 0).detach().numpy()
        plt.imshow(img)
        plt.show()


    def plot_batch(self,inputs):
        import matplotlib.pyplot as plt

        # Retrieve the batch
        batch_imgs = inputs["images"].cpu()  # [B, C, H, W]
        batch_size = batch_imgs.shape[0]

        # --- Full-screen figure creation ---
        plt.figure(figsize=(5, batch_size * 3))  # fixed width, proportional height
        manager = plt.get_current_fig_manager()
        try:
            manager.full_screen_toggle()
        except:
            pass

        # --- Vertical display ---
        for i in range(batch_size):
            img = batch_imgs[i].permute(1, 2, 0).numpy()
            plt.subplot(batch_size, 1, i + 1)
            plt.imshow(img)

            if isinstance(inputs["font_paths"][i], str):
                title = inputs["font_paths"][i].split("/")[-1]
            else:
                title = "real data"

            plt.title(title, fontsize=10)

        plt.tight_layout()
        plt.show()


    def train_generic_epoch(self):
        """
        Trains the model for one full epoch over the configured tasks.
        Handles encoding, the forward pass through the model, the loss, backpropagation,
        and the CER / TER metrics.
        """
        self.model.train()
        total_loss = 0.0
        cers, cers_ctc, ters, losses = [], [], [], []

        progress_bar = self.batch_progress(self.train_loader, f"Epoch {self.epoch + 1}/{self.num_epochs}")

        if len(self.training_tasks) == 0:
            task = "cnn_ctc"  # By default, assume the task is OCR if no task is specified
        else:
            task = self.training_tasks[0]

        all_h, all_w = [], []
        for batch_idx, inputs in enumerate(progress_bar):

            inputs = self.move_to_device(inputs)
            h, w = inputs["images"].shape[-2:]
            all_h.append(h)
            all_w.append(w)

            inputs["fw_2D"], inputs["fw_masks_2D"] = self.model.encoder(inputs["images"], inputs["images_masks"])
            inputs["stride"] = inputs["images"].shape[-1] / inputs["fw_2D"].shape[-1]  # compute the actual stride after the CNN
            del inputs["images"]
            del inputs["images_masks"]

            # === Forward pass through the model ===
            outputs = self.model(inputs)

            # === Loss computation === sums the losses if they are not None
            alpha = 0.5  # to be tuned
            loss_main = outputs.get("loss")
            loss_ctc = outputs.get("loss_ctc")

            if loss_main is not None and loss_ctc is not None:
                loss = alpha * loss_main + (1 - alpha) * loss_ctc
            elif loss_main is not None:
                loss = loss_main
            elif loss_ctc is not None:
                loss = loss_ctc
            else:
                raise ValueError("No loss available in outputs")
            #Gradient computation
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at batch {batch_idx + 1}")
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            # === Logits decoding & metrics computation ===
            if self.model_config.is_cnn_ctc:
                pred_ids_ctc = ctc_greedy_decode(logits=outputs["logits_ctc"],
                                    blank_id=self.tokenizers["ocr"].ctc_blank_token_id)

                pred_strs_ctc = self.tokenizers["ocr"].decode_output_ids(
                        pred_ids_ctc, before="<end>"
                    )
                labels_strs = inputs["ocr"]["label_strs"]
                batch_cers = [cer(l, p) for l, p in zip(labels_strs, pred_strs_ctc)]
                cers_ctc.extend(batch_cers)


            if task == "ocr":
                if self.model.is_autoregs["ocr"]:
                    output_ids = torch.argmax(outputs["logits"], dim=-1).detach().cpu()
                    pred_strs = self.tokenizers[task].decode_output_ids(
                        output_ids, before="<end>"
                    )
                else:
                    output_ids = ctc_greedy_decode(logits=outputs["logits"],
                                blank_id=self.tokenizers[task].ctc_blank_token_id)

                    pred_strs = self.tokenizers[task].decode_output_ids(
                            output_ids, before="<end>"
                        )

                batch_cers = [cer(l, p) for l, p in zip(inputs[task]["label_strs"], pred_strs)]
                cers.extend(batch_cers)


            elif task == "icl":
                if self.model.is_autoregs["icl"]:
                    output_ids = torch.argmax(outputs["logits"], dim=-1).detach().cpu()
                    #[pad_ctxt, label_ids, pad]
                    mask = (outputs["pad_label_ids"] != self.tokenizers[task].pad_token_id).cpu()

                    pred_strs = self.tokenizers[task].decode_output_ids(
                        output_ids,
                        inputs[task]["reference_dicts"],
                        mask=mask,
                    )
                else:
                    pred_ids = ctc_greedy_decode(logits=outputs["logits"],
                                blank_id=self.tokenizers[task].ctc_blank_token_id)
                    pred_ids = self.tokenizers[task].decode(pred_ids)
                    pred_strs = self.tokenizers[task].decode_custom(pred_ids, reference_dicts=inputs[task]["reference_dicts"])

                batch_ters = [cer(l, p) for l, p in zip(inputs[task]["label_strs"], pred_strs)]
                ters.extend(batch_ters)

            # === Loss tracking and display ===
            losses.append(loss.item())
            total_loss += losses[-1]
            avg_loss = total_loss / (batch_idx + 1)

            postfix = [f"loss: {avg_loss:.4f}"]
            if ters:
                postfix.append(f"ter: {np.mean(ters):.3f}")
            if cers:
                postfix.append(f"cer: {np.mean(cers):.3f}")
            if cers_ctc:
                postfix.append(f"cer_ctc: {np.mean(cers_ctc):.3f}")

            progress_bar.set_postfix_str(" | ".join(postfix))

        progress_bar.close()
        self.target_H = int(np.median(all_h))
        self.target_W = int(np.median(all_w))
        outputs = {
            "losses": losses,
            "ters": ters,
            "cers": cers,
            "cers_ctc": cers_ctc,
        }

        return outputs

    def evaluate_one_epoch(self, val_loader, apply_ttt=False):
        """
        Evaluates the model over one full validation/test epoch.
        Computes losses and metrics (CER / TER) without updating the weights.
        """
        self.model.eval()
        cers,cers_ctc, ters = [], [], []
        all_preds = []
        all_labels = []
        all_preds_ctc = []
        all_labels_ctc = []
        progress_bar = self.batch_progress(val_loader, f"[Eval] Epoch {self.epoch + 1}")

        if len(self.training_tasks) == 0:
            task = "cnn_ctc"  # By default, assume the task is OCR if no task is specified
        else:
            task = self.training_tasks[0]

        if self.target_H is None and self.train_loader is not None:
            self.compute_target_HW()

        for batch_idx, inputs in enumerate(progress_bar):
                inputs = self.pad_images_to_train_condition(inputs)
                inputs = self.move_to_device(inputs)

                with torch.no_grad():
                    inputs["fw_2D"], inputs["fw_masks_2D"] = self.model.encoder(inputs["images"], inputs["images_masks"])
                    inputs["stride"] = inputs["images"].shape[-1] / inputs["fw_2D"].shape[-1]  # compute the actual stride after the CNN

                del inputs["images_masks"]

                with torch.no_grad():
                    outputs = self.model.generate(inputs, max_len=self.max_length)

                # --- Decoding & metrics computation ---
                if self.model_config.is_cnn_ctc:
                    pred_ids_ctc = ctc_greedy_decode(logits=outputs["logits_ctc"],
                                        blank_id=self.tokenizers["ocr"].ctc_blank_token_id)

                    pred_strs_ctc = self.tokenizers["ocr"].decode_output_ids(
                            pred_ids_ctc, before="<end>"
                        )
                    labels_strs_ctc = inputs["ocr"]["label_strs"]
                    batch_cers = [cer(l, p) for l, p in zip(labels_strs_ctc, pred_strs_ctc)]
                    cers_ctc.extend(batch_cers)
                    all_preds_ctc.extend(pred_strs_ctc)
                    all_labels_ctc.extend(labels_strs_ctc)

                if task == "ocr":
                    if self.model.is_autoregs["ocr"]:
                        output_ids = outputs["output_ids"].cpu()
                        pred_strs = self.tokenizers[task].decode_output_ids(
                            output_ids, before="<end>"
                        )
                    else:
                        output_ids = ctc_greedy_decode(logits=outputs["logits"],
                                    blank_id=self.tokenizers[task].ctc_blank_token_id)

                        pred_strs = self.tokenizers[task].decode_output_ids(
                                output_ids, before="<end>"
                            )

                    batch_cers = [cer(l, p) for l, p in zip(inputs[task]["label_strs"], pred_strs)]
                    cers.extend(batch_cers)
                    all_preds.extend(pred_strs)
                    all_labels.extend(inputs[task]["label_strs"])

                elif task == "icl":
                    if self.model.is_autoregs["icl"]:
                        output_ids = outputs["output_ids"].cpu()

                        pred_strs = self.tokenizers[task].decode_output_ids(
                            output_ids,
                            inputs[task]["reference_dicts"],
                            mask=None,
                        )
                    else:
                        pred_ids = ctc_greedy_decode(logits=outputs["logits"],
                                    blank_id=self.tokenizers[task].ctc_blank_token_id)
                        pred_ids = self.tokenizers[task].decode(pred_ids)
                        pred_strs = self.tokenizers[task].decode_custom(pred_ids, reference_dicts=inputs[task]["reference_dicts"])

                    all_preds.extend(pred_strs)
                    all_labels.extend(inputs[task]["label_strs"])
                    batch_ters = [cer(l, p) for l, p in zip(inputs[task]["label_strs"], pred_strs)]
                    ters.extend(batch_ters)

                # --- Progressive display ---
                postfix = []
                if ters:
                    postfix.append(f"ter: {np.mean(ters):.3f}")
                if cers:
                    postfix.append(f"cer: {np.mean(cers):.3f}")
                if cers_ctc:
                    postfix.append(f"cer_ctc: {np.mean(cers_ctc):.3f}")

                progress_bar.set_postfix_str(" | ".join(postfix))

        progress_bar.close()

        if self.model_config.is_cnn_ctc:
            predictions_ctc = ''.join(all_preds_ctc)
            labels_ctc = ''.join(all_labels_ctc)
            global_cer_ctc = cer(labels_ctc, predictions_ctc)
            print(f'global_cer_ctc : {global_cer_ctc}')
            global_cer_ctc = [global_cer_ctc]
        else:
            global_cer_ctc = []
        predictions = ''.join(all_preds)
        labels = ''.join(all_labels)
        if 'icl' in self.training_tasks:
            global_ter = cer(labels, predictions)
            print(f'global_ter : {global_ter}')
            global_ter = [global_ter]
        else:
            global_ter = []
        if 'ocr' in self.training_tasks:
            global_cer = cer(labels, predictions)
            print(f'global_cer : {global_cer}')
            global_cer = [global_cer]
        else:
            global_cer = []

        return {
            "ters": ters,
            "cers": cers,
            "global_ter" :  global_ter,
            "global_cer" : global_cer,
            "global_cer_ctc" : global_cer_ctc
        }

    def compute_alpha_ratio(self, label_str):
        """Computes the coverage ratio (1 - proportion of out-of-context '*' characters) of a label."""
        ignore_chars = set(r" ,;?.:/-_!()[]")

        # String length ignoring certain characters
        length = sum(1 for c in label_str if c not in ignore_chars)

        # Number of '*' in the string
        count_star = label_str.count('*')

        # Alpha computation
        ooc_ratio = count_star / length if length > 0 else 0

        return 1 - ooc_ratio


    def store_text_inputs(self, val_loader):
        """Serializes the positions and characters of the ICL labels of a dataloader, for offline analysis."""
        all_labels_pos = []
        all_labels_char = []
        print("Storing text inputs for analysis...")

        for batch_idx, inputs in enumerate(tqdm(val_loader)):
            if batch_idx > 3000:
                break
            labels = inputs["icl"]["label_ids"]
            labels_strs = inputs["icl"]["label_strs"]

            all_labels_char.append(labels_strs[0])

            labels_pos = self.tokenizers["icl"].decode(labels)
            # labels_pos is a list of strings of the form ["<t1> < > <t2> <!> ...<tk>", ...] for each sequence in the batch
            # each element is bracketed as "< >", e.g.: "<ooc> <t1> < > <t15> <t3> <t14> <t13> < > <t5> <t0> <t8> <t1> <t13>"
            # the <tk> positions are decoded into the int k, a space '< >' is worth -2, an out-of-context character
            # '<ooc>' is worth -1, and any unrecognized token is worth -3
            decoded_labels_pos = []
            for label in labels_pos:
                decoded_label = []
                for token in label.split():
                    if token.startswith("<t") and token.endswith(">"):
                        try:
                            pos = int(token[2:-1])  # extract the number between <t and >
                            decoded_label.append(pos)
                        except ValueError:
                            decoded_label.append(-3)  # unrecognized token
                    elif token == "<ooc>":
                        decoded_label.append(-1)
                    elif token == "< >":
                        decoded_label.append(-2)
                    else:
                        decoded_label.append(-3)  # unrecognized token
                decoded_labels_pos.append(decoded_label)

            all_labels_pos.append(decoded_labels_pos[0])
        real_dataset = self.config.data_config.real_dataset
        with open(f"data/cat_analysis/cat_data_random/{real_dataset}_labels_pos.json", "w", encoding="utf-8") as f:
            data_to_store = {
                "metadata": {
                    "real_dataset": real_dataset,
                    "num_sequences": len(all_labels_pos),
                },
                "sequences_pos": all_labels_pos,
                "sequences_char": all_labels_char
            }
            json.dump(data_to_store, f, ensure_ascii=False, indent=4)
        print(f"Labels stored in {real_dataset}_labels_pos.json")


    def evaluate_test_one_epoch(self, val_loader):
        """
        Evaluates the model over one full test epoch.
        Computes the metrics (CER / TER) globally, per writer, and per number of context lines,
        without updating the weights.
        """
        self.model.eval()
        cers, ters, cers_ctc = [], [], []
        all_preds = defaultdict(list)
        all_labels = defaultdict(list)
        all_labels_per_writer_id = defaultdict(list)
        all_preds_per_writer_id = defaultdict(list)

        cer_per_writer_id = defaultdict(list)

        progress_bar = self.batch_progress(val_loader, f"[Eval] Epoch {self.epoch + 1}")

        if len(self.training_tasks) == 0:
            task = "cnn_ctc"  # By default, assume the task is OCR if no task is specified
        else:
            task = self.training_tasks[0]

        if self.target_H is None and self.train_loader is not None:
            self.compute_target_HW()

        for batch_idx, inputs in enumerate(progress_bar):
            inputs = self.pad_images_to_train_condition(inputs)
            inputs = self.move_to_device(inputs)

            with torch.no_grad():
                inputs["fw_2D"], inputs["fw_masks_2D"] = self.model.encoder(inputs["images"], inputs["images_masks"])
                inputs["stride"] = inputs["images"].shape[-1] / inputs["fw_2D"].shape[-1]  # compute the actual stride after the CNN

            del inputs["images_masks"]

            with torch.no_grad():
                outputs = self.model.generate(inputs, max_len=self.max_length)

            # --- Decoding & metrics computation ---
            if self.model_config.is_cnn_ctc:
                pred_ids_ctc = ctc_greedy_decode(logits=outputs["logits_ctc"],
                                    blank_id=self.tokenizers["ocr"].ctc_blank_token_id)

                pred_strs_ctc = self.tokenizers["ocr"].decode_output_ids(
                        pred_ids_ctc, before="<end>"
                    )
                labels_strs_ctc = inputs["ocr"]["label_strs"]
                batch_cers = [cer(l, p) for l, p in zip(labels_strs_ctc, pred_strs_ctc)]
                cers_ctc.extend(batch_cers)

            if task in ["ocr", "icl"]:
                output_ids = outputs["output_ids"].detach().cpu()

                if task == "ocr":

                    if self.model.is_autoregs["ocr"]:
                        output_ids = outputs["output_ids"].cpu()
                        pred_strs = self.tokenizers[task].decode_output_ids(
                            output_ids, before="<end>"
                        )
                    else:
                        output_ids = ctc_greedy_decode(logits=outputs["logits"],
                                    blank_id=self.tokenizers[task].ctc_blank_token_id)

                        pred_strs = self.tokenizers[task].decode_output_ids(
                                output_ids, before="<end>"
                            )

                    batch_cers = [cer(l, p) for l, p in zip(inputs[task]["label_strs"], pred_strs)]
                    cers.extend(batch_cers)

                    all_preds["cer"].extend(pred_strs)
                    all_labels["cer"].extend(inputs[task]["label_strs"])
                    all_preds_per_writer_id[str(inputs['writer_id'][0])].extend(pred_strs)
                    all_labels_per_writer_id[str(inputs['writer_id'][0])].extend(inputs[task]["label_strs"])
                    cer_per_writer_id[str(inputs['writer_id'][0])].extend(batch_cers)

                if task == "icl":
                    if self.model.is_autoregs["icl"]:
                        output_ids = outputs["output_ids"].cpu()

                        pred_strs = self.tokenizers[task].decode_output_ids(
                            output_ids,
                            inputs[task]["reference_dicts"],
                            mask=None,
                        )
                    else:
                        pred_ids = ctc_greedy_decode(logits=outputs["logits"],
                                    blank_id=self.tokenizers[task].ctc_blank_token_id)
                        pred_ids = self.tokenizers[task].decode(pred_ids)
                        pred_strs = self.tokenizers[task].decode_custom(pred_ids, reference_dicts=inputs[task]["reference_dicts"])

                    labels = inputs[task]["label_strs"]
                    for context_ids, label, prediction in zip(inputs[task]["ctxt_ids"], labels, pred_strs):
                        separator_id = self.tokenizers[task].backslash_token_id
                        num_lines = int((context_ids == separator_id).sum()) + 1
                        ters.append(cer(label, prediction))
                        all_preds[str(num_lines)].append(prediction)
                        all_labels[str(num_lines)].append(label)

            # --- Progressive display ---
            postfix = []
            if ters:
                postfix.append(f"ter: {np.mean(ters):.3f}")
            if cers:
                postfix.append(f"cer: {np.mean(cers):.3f}")
            if cers_ctc:
                postfix.append(f"cer_ctc: {np.mean(cers_ctc):.3f}")
            progress_bar.set_postfix_str(" | ".join(postfix))

        progress_bar.close()

        if task == "icl":
            ter_global_per_line = {}
            all_predictions_flat = []
            all_labels_flat = []
            # Global TER computation per number of context lines
            for num_line in sorted(all_preds.keys(), key=lambda x: int(x)):
                predictions = ''.join(all_preds[num_line])
                labels = ''.join(all_labels[num_line])

                global_cer = cer(labels, predictions)
                ter_global_per_line[int(num_line)] = global_cer

                print(f'global_ter {num_line} line(s): {global_cer}')
                all_predictions_flat.append(predictions)
                all_labels_flat.append(labels)

            # Global TER regardless of the number of lines
            global_predictions = ''.join(all_predictions_flat)
            global_labels = ''.join(all_labels_flat)

            ter_global = cer(global_labels, global_predictions)
            print(f'\nGLOBAL TER (all lines combined): {ter_global}')

        return {
            "ters": ters,
            "cers": cers,
            "cers_ctc": cers_ctc,
        }


    def compute_target_HW(self):
        """Computes the median dimensions (H, W) of the train set images, used for padding during evaluation."""
        print("Compute target_HW for padding")
        progress_bar = self.batch_progress(self.train_loader, f"Epoch {self.epoch + 1}/{self.num_epochs}")

        all_h, all_w = [], []
        for batch_idx, inputs in enumerate(progress_bar):
            h, w = inputs["images"].shape[-2:]
            all_h.append(h)
            all_w.append(w)
        progress_bar.close()

        self.target_H = int(np.median(all_h))
        self.target_W = int(np.median(all_w))
        print(f"Target_H: {self.target_H}, Target_W: {self.target_W}")

    def pad_images_to_train_condition(self, inputs, padding_value=1.0):
        if self.target_H is None or self.target_W is None:
            return inputs
        _, _, H, W = inputs["images"].shape

        pad_h = self.target_H - H
        pad_w = self.target_W - W

        # Only pad if necessary (positive values)
        if pad_h > 0 or pad_w > 0:
            pad_h = max(0, pad_h)
            pad_w = max(0, pad_w)

            # Image padding (right + bottom only)
            inputs["images"] = F.pad(
                inputs["images"],
                (0, pad_w, 0, pad_h),
                value=padding_value
            )

            # Mask padding (0 = padding)
            inputs["images_masks"] = F.pad(
                inputs["images_masks"],
                (0, pad_w, 0, pad_h),
                value=0
            )
            return inputs
        else:
            return inputs


    def load_encoder_model(self, load_path):
        """
        Loads only the model's encoder from load_path.
        Missing layers are randomly initialized.
        """

        # Load the checkpoint
        encoder_state_dict = torch.load(load_path, map_location='cpu', weights_only=False)['encoder_state_dict']

        # Partially load the weights
        missing, unexpected = self.model.encoder.load_state_dict(encoder_state_dict, strict=False)

        print(f"✅ Encoder loaded from: {load_path}")
        if missing:
            print(f"ℹ️ Parameters missing from the file for the encoder: {missing}")
        if unexpected:
            print(f"⚠️ Unexpected parameters ignored: {unexpected}")

        # Randomly reinitialize the missing layers
        if missing:
            print("🔄 Randomly reinitializing missing layers...")
            for name, module in self.model.encoder.named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    full_name = f"{name}.{param_name}" if name else f"{param_name}"
                    if full_name in missing:
                        if "weight" in param_name:
                            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                            else:
                                nn.init.normal_(param, mean=0.0, std=0.02)
                        elif "bias" in param_name:
                            nn.init.zeros_(param)

        print("✅ Missing layers randomly initialized.")

    def save_model(self, checkpoint_name, epoch_metrics=None):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.epoch,
            'best_valid_metric': float(self.best_valid_metric),
            'current_num_context_lines' : self.current_num_context_lines,
            'target_H': self.target_H,
            'target_W': self.target_W,
            'epoch_metrics': epoch_metrics,
        }
        self.save_path.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.save_path / f"{checkpoint_name}.pt"
        temp_path = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temp_path)
        temp_path.replace(checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    def load_model(self, load_path, resume=False, keep_context_lines=False):
        checkpoint = load_checkpoint(self.model, load_path)
        if resume and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.best_valid_metric = checkpoint.get("best_valid_metric", float("inf"))
        if not keep_context_lines and checkpoint.get("current_num_context_lines") is not None:
            self.set_context_lines(checkpoint["current_num_context_lines"])
        self.target_H = checkpoint.get("target_H")
        self.target_W = checkpoint.get("target_W")
        if resume and checkpoint.get("epoch_metrics") and self.results_path is not None:
            self.record_epoch(checkpoint["epoch_metrics"])
        print(f"Loaded checkpoint {load_path}")
        return checkpoint.get("epoch", -1) + 1 if resume else 0


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate Rosetta-HTR")
    parser.add_argument("--config", default="icl_config_CNNTrAutoreg")
    parser.add_argument("--mode", choices=("train", "evaluate"), default="evaluate")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--from-scratch", action="store_true", help="Ignore the configured checkpoint")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--data-mode", choices=("mixed", "real", "synthetic"), default="mixed")
    parser.add_argument("--train-fonts", type=Path)
    parser.add_argument("--valid-fonts", type=Path)
    parser.add_argument("--random-text", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--epochs", type=int, help="Total epochs, including completed epochs when resuming")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--valid-interval", type=int, help="Run built-in validation every N epochs (0 disables it)")
    parser.add_argument("--results-json", type=Path, help="Save per-epoch training metrics to this JSON file")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--context-lines", type=int, help="Override the maximum context lines per query for this run")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    for name in ("epochs", "max_batches", "max_length"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.valid_interval is not None and args.valid_interval < 0:
        parser.error("--valid-interval must be nonnegative")
    if args.from_scratch and (args.checkpoint or args.mode != "train"):
        parser.error("--from-scratch requires training without --checkpoint")

    config = load_config(args.config)
    data, train = config["data_config"], config["train_config"]
    if args.dataset_root:
        data["dataset_root"] = str(args.dataset_root)
    if args.data_mode in ("real", "synthetic"):
        data["start_p_synth"] = data["end_p_synth"] = float(args.data_mode == "synthetic")
    if args.random_text:
        data["context_content"] = data["target_content"] = ["random_letters"]
    if args.no_augmentation:
        data["use_image_augmentation"] = False
    data["eval_split"] = args.split
    if args.train_fonts:
        data["train_font_path"] = str(args.train_fonts)
    if args.valid_fonts:
        data["valid_font_path"] = str(args.valid_fonts)
    if args.context_lines is not None:
        if not 0 <= args.context_lines <= data["max_num_context_lines"]:
            parser.error(f"--context-lines must be between 0 and {data['max_num_context_lines']}")
        if any(config.model_config.decoders[task]["with_context"] for task in config.model_config.training_tasks) and args.context_lines == 0:
            parser.error("The configured model requires at least one context line")
        data["start_num_context_lines"] = data["max_num_context_lines"] = args.context_lines
    if args.workers is not None:
        data["num_workers"] = args.workers
    if args.epochs is not None:
        train["num_epochs"] = args.epochs
    if args.max_length is not None:
        train["max_length"] = args.max_length
    if args.valid_interval is not None:
        train["valid_interval"] = args.valid_interval
    train["results_json"] = args.results_json
    train["max_batches"] = args.max_batches
    checkpoint = None if args.from_scratch else args.checkpoint or train.get("load_checkpoint_path")
    if args.mode == "evaluate" and checkpoint is None:
        parser.error("Evaluation requires a trained --checkpoint")
    if checkpoint is not None and not Path(checkpoint).is_file():
        parser.error(f"Checkpoint not found: {checkpoint}. Use --from-scratch to train a new model.")
    train["load_checkpoint_path"] = str(checkpoint) if checkpoint is not None else None

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        device = select_device(args.device)
        tokenizers = GenericTokenizers(config=config)
        model = GenericModel(config.model_config, tokenizers)

        train_loader, real_loader, synth_loaders = init_dataloaders(config, tokenizers, mode=args.mode)
        trainer = Trainer(config, model, tokenizers, train_loader,
                          valid_real_loader=real_loader, valid_synth_loaders=synth_loaders, device=device,
                          lr=config.train_config.learning_rate, weight_decay=1e-4,
                          save_path=args.output_dir)
        start_epoch = trainer.load_model(
            checkpoint, resume=args.mode == "train",
            keep_context_lines=args.context_lines is not None,
        ) if checkpoint else 0
    except (ValueError, FileNotFoundError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Device: {device}")
    if args.mode == "train":
        if start_epoch >= train["num_epochs"]:
            parser.error(f"Checkpoint already completed {start_epoch} epochs. Increase --epochs.")
        trainer.train(define_checkpoint_name(config), start_epoch=start_epoch)
    else:
        trainer.evaluate(start_epoch=start_epoch)


if __name__ =="__main__":
    main()
