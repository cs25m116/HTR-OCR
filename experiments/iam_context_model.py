"""Train and evaluate a compact glyph classifier with labeled writer cross-attention."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class WriterAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16), nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(48 * 16, 96),
        )
        self.classifier = nn.Linear(96, 26)

    def encode(self, glyphs):
        return self.encoder(glyphs.float().unsqueeze(1) / 255)

    def attend(self, queries, support, labels):
        queries = F.normalize(queries, dim=-1)
        support = F.normalize(support, dim=-1)
        weights = (queries @ support.transpose(-1, -2) / .10).softmax(dim=-1)
        values = F.one_hot(labels, num_classes=26).to(weights.dtype)
        return weights @ values, weights


class Episodes:
    def __init__(self, path):
        archive = np.load(path)
        self.images = torch.from_numpy(archive["images"])
        self.labels = torch.from_numpy(archive["labels"])
        writers, lines = archive["writers"], archive["lines"]
        self.groups = {}
        for writer in np.unique(writers):
            ids = np.flatnonzero(writers == writer)
            if len(np.unique(lines[ids])) < 2:
                continue
            self.groups[int(writer)] = [ids[lines[ids] == name].tolist() for name in np.unique(lines[ids])]
        self.writers = sorted(self.groups)

    def sample(self, writer, rng, training):
        lines = self.groups[writer].copy()
        rng.shuffle(lines)
        split = max(1, len(lines) * (2 if training else 3) // (3 if training else 4))
        support = [i for line in lines[:split] for i in line]
        queries = [i for line in lines[split:] for i in line]
        if training:
            return rng.choices(support, k=48), rng.choices(queries, k=16)
        return support, queries


@torch.no_grad()
def evaluate(model, dataset, seed=44, shuffle_support=False):
    model.eval()
    rng = random.Random(seed)
    control_rng = random.Random(seed + 1)
    total = covered = baseline = contextual = baseline_on_covered = context_on_covered = 0
    for writer in dataset.writers:
        support, queries = dataset.sample(writer, rng, training=False)
        if shuffle_support and len(dataset.writers) > 1:
            alternate = control_rng.choice([other for other in dataset.writers if other != writer])
            support, _ = dataset.sample(alternate, control_rng, training=False)
        support_emb = model.encode(dataset.images[support])
        query_emb = model.encode(dataset.images[queries])
        labels = dataset.labels[queries]
        probabilities, _ = model.attend(query_emb, support_emb, dataset.labels[support])
        represented = probabilities.gather(1, labels[:, None]).squeeze(1) > 0
        no_context = model.classifier(query_emb).argmax(-1) == labels
        with_context = probabilities.argmax(-1) == labels
        total += len(queries)
        covered += int(represented.sum())
        baseline += int(no_context.sum())
        contextual += int(with_context.sum())
        baseline_on_covered += int((no_context & represented).sum())
        context_on_covered += int((with_context & represented).sum())
    return {
        "writers": len(dataset.writers), "queries": total, "queries_covered_by_context": covered,
        "classifier_accuracy": baseline / total, "attention_accuracy": contextual / total,
        "classifier_accuracy_on_covered_queries": baseline_on_covered / max(1, covered),
        "attention_accuracy_on_covered_queries": context_on_covered / max(1, covered),
    }


@torch.inference_mode()
def compare_writer_context(model, dataset, seed=44):
    """Compare the same queries where their labels occur in both support sets."""
    model.eval()
    rng = random.Random(seed)
    control_rng = random.Random(seed + 1)
    count = same_correct = other_correct = standalone = 0
    for writer in dataset.writers:
        support, queries = dataset.sample(writer, rng, training=False)
        other = control_rng.choice([candidate for candidate in dataset.writers if candidate != writer])
        alternate, _ = dataset.sample(other, control_rng, training=False)
        query = model.encode(dataset.images[queries])
        gold = dataset.labels[queries]
        same, _ = model.attend(query, model.encode(dataset.images[support]), dataset.labels[support])
        different, _ = model.attend(query, model.encode(dataset.images[alternate]), dataset.labels[alternate])
        shared = (same.gather(1, gold[:, None]).squeeze(1) > 0) & (different.gather(1, gold[:, None]).squeeze(1) > 0)
        count += int(shared.sum())
        same_correct += int(((same.argmax(-1) == gold) & shared).sum())
        other_correct += int(((different.argmax(-1) == gold) & shared).sum())
        standalone += int(((model.classifier(query).argmax(-1) == gold) & shared).sum())
    return {"queries_covered_by_both_support_sets": count, "same_writer_correct": same_correct,
            "other_writer_correct": other_correct, "classifier_correct": standalone}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(44)
    torch.manual_seed(44)
    train = Episodes(args.data / "train.npz")
    valid = Episodes(args.data / "valid.npz")
    test = Episodes(args.data / "test.npz")
    model = WriterAttention()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history, best = [], -1.
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        model.train()
        writers = rng.sample(train.writers, min(6, len(train.writers)))
        episodes = [train.sample(writer, rng, training=True) for writer in writers]
        support = torch.tensor([s for s, _ in episodes])
        queries = torch.tensor([q for _, q in episodes])
        support_images, query_images = train.images[support], train.images[queries]
        images = torch.cat([support_images.flatten(0, 1), query_images.flatten(0, 1)])
        features = model.encode(images)
        support_emb = features[:support.numel()].reshape(*support.shape, -1)
        query_emb = features[support.numel():].reshape(*queries.shape, -1)
        labels = train.labels[queries]
        probabilities, _ = model.attend(query_emb, support_emb, train.labels[support])
        targets = probabilities.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        supported = (train.labels[support].unsqueeze(1) == labels.unsqueeze(-1)).any(-1)
        attention_loss = -targets[supported].clamp_min(1e-8).log().sum() / supported.sum().clamp_min(1)
        classifier_loss = F.cross_entropy(model.classifier(features),
                                          torch.cat([train.labels[support].flatten(), labels.flatten()]))
        loss = classifier_loss + attention_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == args.steps:
            metrics = evaluate(model, valid)
            history.append({"step": step, "loss": float(loss.detach()), "validation": metrics})
            if metrics["attention_accuracy_on_covered_queries"] > best:
                best = metrics["attention_accuracy_on_covered_queries"]
                path = args.output / "writer_attention_best.pt"
                torch.save({"model": model.state_dict(), "step": step}, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
            print(step, f"loss={loss.detach():.3f}", metrics, f"{time.monotonic()-start:.0f}s", flush=True)

    checkpoint = torch.load(args.output / "writer_attention_best.pt", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    scores = {"training_writers": len(train.writers), "training_glyph_crops": len(train.labels),
              "best_step": checkpoint["step"], "training": history, "held_out_test": evaluate(model, test),
              "other_writer_context_control": evaluate(model, test, shuffle_support=True),
              "paired_context_comparison": compare_writer_context(model, test)}
    (args.output / "character_experiment_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(scores["held_out_test"], flush=True)


if __name__ == "__main__":
    main()
