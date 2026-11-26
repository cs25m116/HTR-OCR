from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset

from data.real_icl_dataset import FewShotWriterDataset
from data.synth_img_generator import SynthImageTextDataset, collate_fn_factory


def init_dataloaders(config, tokenizers, mode="train"):
    data = config.data_config
    root = Path(data.get("dataset_root") or f"data/{data.real_dataset.lower()}_per_scripter_split_150DPI")
    uses_real = min(data.start_p_synth, data.end_p_synth) < 1
    uses_synth = max(data.start_p_synth, data.end_p_synth) > 0

    def make_loader(dataset, training=False):
        workers = data.get("num_workers", 0)
        return DataLoader(
            dataset,
            batch_size=data.train_batch_size if training else data.valid_batch_size,
            shuffle=training,
            collate_fn=collate_fn_factory(tokenizers, with_context=data.max_num_context_lines > 0),
            num_workers=workers,
            timeout=60 if workers else 0,
            pin_memory=data.get("pin_memory", False),
        )

    def real(split, training):
        return FewShotWriterDataset(
            root / split,
            num_context_lines=data.start_num_context_lines,
            use_image_aug=training and data.use_image_augmentation,
            mode="train" if training else "generation",
            line_height=data.get("line_height"),
            min_context_lines=data.get("min_context_lines", 1),
        )

    def synthetic(training):
        folder = Path(data.train_font_path if training else data.valid_font_path)
        if not folder.is_dir():
            raise FileNotFoundError(f"Font folder not found: {folder}. Supply fonts or use --data-mode real.")
        return SynthImageTextDataset(
            num_context_lines=data.start_num_context_lines,
            padding_value=1,
            font_folder=str(folder),
            font_paths=[str(path) for path in sorted(folder.iterdir())
                        if path.suffix.lower() in {".ttf", ".otf", ".ttc"}],
            context_content=data.context_content,
            target_content=data.target_content,
            imgs_per_epoch=data.get("synthetic_train_samples", 9984) if training
                           else data.get("synthetic_valid_samples", 1000),
            image_augmentation=training and data.use_image_augmentation,
            charset=data.charset,
            dataset_root=data.get("dataset_root"),
            line_height=data.get("line_height"),
            min_context_lines=data.get("min_context_lines", 1),
        )

    if mode == "evaluate":
        return None, make_loader(real(data.get("eval_split", "valid"), False)), {}

    if uses_synth and "synth_fonts" not in data.synth_datasets:
        raise ValueError("Synthetic training requires 'synth_fonts' in synth_datasets.")
    valid_real = make_loader(real("valid", False)) if uses_real else None
    valid_synth = {"synth_fonts": make_loader(synthetic(False))} if uses_synth else {}
    real_train = real("train", True) if uses_real else None
    synth_train = synthetic(True) if uses_synth else None
    if uses_real and uses_synth:
        train = MixedDataset(real_train, synth_train, data.start_p_synth)
    else:
        train = real_train if uses_real else synth_train
    return make_loader(train, training=True), valid_real, valid_synth


class MixedDataset(Dataset):
    def __init__(self, real_dataset, synth_dataset, p_synth=0.25, length=10000):
        self.real_dataset = real_dataset
        self.synth_dataset = synth_dataset
        self.length = length
        self.set_p_synth(p_synth)

    def set_p_synth(self, probability):
        self.p_synth = max(0.0, min(1.0, probability))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        dataset = self.synth_dataset if np.random.rand() < self.p_synth else self.real_dataset
        return dataset[np.random.randint(len(dataset))]
