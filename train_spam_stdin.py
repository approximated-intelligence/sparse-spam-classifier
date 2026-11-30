import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import random
import struct
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset
from transformers import Trainer, TrainerCallback, TrainingArguments

from model_definition import ModernBertWithSparseAndSpamHeadModel


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


class StdinCachedIterableDataset(IterableDataset):
    def __init__(self, vocab_size: int, seed: int = 42):
        super().__init__()
        self.vocab_size = vocab_size
        self.rng = random.Random(seed)
        self.cache: list[tuple[int, np.ndarray, np.ndarray, int]] = []
        self.stream_exhausted = False
        stream = sys.stdin.buffer
        magic = _read_exact(stream, 4)
        if magic != b"SPSF":
            raise RuntimeError(f"Invalid stream header: {magic!r}")
        stream_vocab, self.num_records = struct.unpack("<II", _read_exact(stream, 8))
        assert stream_vocab == self.vocab_size, (
            f"Vocab mismatch: {stream_vocab} != {self.vocab_size}"
        )
        if self.num_records == 0:
            raise RuntimeError("No sparse records advertised on stdin.")

    def __len__(self) -> int:
        return self.num_records

    def __iter__(self):
        if not self.stream_exhausted:
            stream = sys.stdin.buffer
            for sample_idx in range(self.num_records):
                hdr = _read_exact(stream, 3)
                label, nnz = struct.unpack("<BH", hdr)
                ids = np.frombuffer(_read_exact(stream, nnz * 2), dtype="<u2").copy()
                vals = np.frombuffer(_read_exact(stream, nnz * 4), dtype="<f4").copy()
                record = (sample_idx, ids, vals, int(label))
                self.cache.append(record)
                yield record
            trailing = stream.read(1)
            if trailing:
                raise RuntimeError(
                    f"Unexpected trailing data after {self.num_records} records"
                )
            self.stream_exhausted = True
        else:
            indices = list(range(len(self.cache)))
            self.rng.shuffle(indices)
            for idx in indices:
                yield self.cache[idx]


class StdinDenseCollator:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def __call__(self, batch: list[tuple]) -> dict[str, torch.Tensor]:
        embs = torch.zeros((len(batch), self.vocab_size), dtype=torch.float32)
        labels = torch.empty(len(batch), dtype=torch.long)
        sample_ids = torch.empty(len(batch), dtype=torch.long)
        for row_idx, (sample_idx, ids, vals, lbl) in enumerate(batch):
            if len(ids) > 0:
                embs[row_idx, torch.from_numpy(ids.astype(np.int64))] = (
                    torch.from_numpy(vals)
                )
            labels[row_idx] = lbl
            sample_ids[row_idx] = sample_idx
        return {"embs": embs, "labels": labels, "sample_ids": sample_ids}


class StdinSpamTrainer(Trainer):
    def __init__(self, vocab_size: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vocab_size = vocab_size
        self.misclassified = Counter()

    def compute_loss(
        self, model, inputs, num_items_in_batch=None, return_outputs=False
    ):
        device = next(model.parameters()).device
        embs = inputs["embs"].to(device)
        labels = inputs["labels"].to(device)
        logits = model.spam_head(embs)
        loss = nn.functional.cross_entropy(logits, labels)
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            for sample_idx, lbl, pred in zip(
                inputs["sample_ids"].tolist(), labels.tolist(), preds.tolist()
            ):
                if pred != lbl:
                    self.misclassified[sample_idx, lbl] += 1
        return (loss, {"spam_logits": logits}) if return_outputs else loss


class EpochProgressCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        print(
            f"[Epoch {int(round(state.epoch))}/{int(args.num_train_epochs)}] step={state.global_step}/{state.max_steps}",
            flush=True,
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(
        description="Train spam_head with HF Trainer as anonymous sparse records stream from stdin."
    )
    parser.add_argument(
        "--model",
        "--base-model",
        dest="base_model",
        type=str,
        default="./checkpoints-mmarco/checkpoint-100000",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="Gradient accumulation steps"
    )
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--output-dir", type=str, default="./checkpoints-spam")
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=1,
        help="Log training metrics every N optimizer steps (default: 1)",
    )
    cli_args = parser.parse_args()
    assert cli_args.grad_accum >= 1, "--grad-accum must be >= 1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModernBertWithSparseAndSpamHeadModel.from_pretrained(
        cli_args.base_model, local_files_only=True
    )
    model.setup_for_spam_training().to(device)
    vocab_size = int(model.config.vocab_size)
    dataset = StdinCachedIterableDataset(vocab_size=vocab_size, seed=42)
    print(
        f"Streaming {len(dataset)} sparse records from stdin (batch_size={cli_args.batch_size}, grad_accum={cli_args.grad_accum})...",
        flush=True,
    )
    training_args = TrainingArguments(
        output_dir=cli_args.output_dir,
        num_train_epochs=cli_args.epochs,
        per_device_train_batch_size=cli_args.batch_size,
        gradient_accumulation_steps=cli_args.grad_accum,
        learning_rate=cli_args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=150,
        logging_steps=cli_args.logging_steps,
        logging_first_step=True,
        save_strategy="epoch",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
    )
    trainer = StdinSpamTrainer(
        vocab_size=vocab_size,
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=StdinDenseCollator(vocab_size),
        callbacks=[EpochProgressCallback()],
    )
    trainer.train()
    print("\nRepeatedly misclassified samples:", flush=True)
    for (sample_idx, lbl), count in trainer.misclassified.most_common():
        if count >= 2:
            print(f"{count} sample#{sample_idx} (label={lbl})", flush=True)


if __name__ == "__main__":
    main()
