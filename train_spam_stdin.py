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
from transformers import (
    AutoConfig,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from metrics_support import format_cm_line, format_margin_summary, format_margin_tails
from model_definition import (
    ID_TO_SPARSE_MODE,
    BagOfTokensSpamConfig,
    BagOfTokensSpamModel,
    ModernBertWithSparseAndSpamHeadModel,
    collect_invalid_token_ids,
)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _read_records(
    stream, count: int, start_idx: int = 0
) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
    out: list[tuple[int, np.ndarray, np.ndarray, int]] = []
    for i in range(count):
        label, nnz = struct.unpack("<BH", _read_exact(stream, 3))
        ids = np.frombuffer(_read_exact(stream, nnz * 2), dtype="<u2").copy()
        vals = np.frombuffer(_read_exact(stream, nnz * 4), dtype="<f4").copy()
        out.append((start_idx + i, ids, vals, int(label)))
    return out


def _iter_records(stream, count: int, start_idx: int = 0):
    for i in range(count):
        label, nnz = struct.unpack("<BH", _read_exact(stream, 3))
        ids = np.frombuffer(_read_exact(stream, nnz * 2), dtype="<u2").copy()
        vals = np.frombuffer(_read_exact(stream, nnz * 4), dtype="<f4").copy()
        yield (start_idx + i, ids, vals, int(label))


class StdinCachedIterableDataset(IterableDataset):
    def __init__(self, seed: int = 42):
        super().__init__()
        self.rng = random.Random(seed)
        self.cache: list[tuple[int, np.ndarray, np.ndarray, int]] = []
        self.stream_exhausted = False
        stream = sys.stdin.buffer
        if _read_exact(stream, 4) != b"SPSF":
            raise RuntimeError("Invalid SPSF stream header")
        mode_id, self.vocab_size, self.num_records, self.num_eval_records = (
            struct.unpack("<BIII", _read_exact(stream, 13))
        )
        if mode_id not in ID_TO_SPARSE_MODE:
            raise RuntimeError(f"Unknown SPSF sparse_mode id: {mode_id}")
        self.sparse_mode = ID_TO_SPARSE_MODE[mode_id]
        if self.num_records == 0:
            raise RuntimeError("No sparse records advertised on stdin.")
        self.eval_cache = (
            _read_records(stream, self.num_eval_records, start_idx=0)
            if self.num_eval_records > 0
            else []
        )

    def __len__(self) -> int:
        return self.num_records

    def __iter__(self):
        if not self.stream_exhausted:
            stream = sys.stdin.buffer
            self.cache.extend(
                _iter_records(stream, self.num_records, start_idx=self.num_eval_records)
            )
            if stream.read(1):
                raise RuntimeError("Unexpected trailing data after advertised records")
            self.stream_exhausted = True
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
    def __init__(self, *args, l1=0.0, ham_weight=10.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.misclassified = Counter()
        self.l1 = float(l1)
        self.ham_weight = float(ham_weight)

    def compute_loss(
        self, model, inputs, num_items_in_batch=None, return_outputs=False
    ):
        device = next(model.parameters()).device
        embs = inputs["embs"].to(device)
        labels = inputs["labels"].to(device)
        logits = model(embs)
        cw = (
            torch.tensor([self.ham_weight, 1.0], device=device, dtype=logits.dtype)
            if self.ham_weight != 1.0
            else None
        )
        loss = nn.functional.cross_entropy(logits, labels, weight=cw)
        if self.l1 > 0.0:
            active_cols = (embs != 0).any(dim=0)
            loss = loss + self.l1 * model.weight[:, active_cols].abs().sum()
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            for sample_idx, lbl, pred in zip(
                inputs["sample_ids"].tolist(), labels.tolist(), preds.tolist()
            ):
                if pred != lbl:
                    self.misclassified[sample_idx, lbl] += 1
        return (loss, {"spam_logits": logits}) if return_outputs else loss


def _eval_confusion_matrix(
    head: nn.Module,
    eval_records: list[tuple[int, np.ndarray, np.ndarray, int]],
    vocab_size: int,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = next(head.parameters()).device
    collator = StdinDenseCollator(vocab_size)
    probs_list, labels_list, logits_list = ([], [], [])
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(eval_records), batch_size):
            batch = collator(eval_records[start : start + batch_size])
            logits = head(batch["embs"].to(device))
            probs = torch.softmax(logits, dim=-1).select(dim=-1, index=1).cpu().numpy()
            probs_list.append(probs)
            labels_list.append(batch["labels"].numpy())
            logits_list.append(logits.float().cpu().numpy())
    head.train()
    return (
        np.concatenate(labels_list),
        np.concatenate(probs_list),
        np.concatenate(logits_list, axis=0),
    )


class EpochAndSaveCallback(TrainerCallback):
    def __init__(self, base_model_path: str, dataset: StdinCachedIterableDataset):
        self.base_model_path = base_model_path
        self.dataset = dataset

    def on_epoch_end(self, args, state, control, model, **kwargs):
        ep = int(round(state.epoch))
        msg = f"[Epoch {ep}/{int(args.num_train_epochs)}] step={state.global_step}/{state.max_steps}"
        if self.dataset.eval_cache and state.is_world_process_zero:
            base_head = model.module if hasattr(model, "module") else model
            y_true, p_spam, eval_logits = _eval_confusion_matrix(
                base_head, self.dataset.eval_cache, self.dataset.vocab_size
            )
            msg += (
                " | EVAL "
                + f"{format_cm_line(y_true, p_spam, 0.5)} | {format_margin_summary(y_true, eval_logits[:, 1] - eval_logits[:, 0])}"
            )
        print(msg, flush=True)

    def on_train_end(self, args, state, control, model, **kwargs):
        if not state.is_world_process_zero:
            return
        base_head = model.module if hasattr(model, "module") else model
        if self.dataset.eval_cache:
            y_true, p_spam, eval_logits = _eval_confusion_matrix(
                base_head, self.dataset.eval_cache, self.dataset.vocab_size
            )
            print(
                f"\n=== Held-Out Eval Confusion Matrix Sweep (n={len(y_true)}) ===",
                flush=True,
            )
            for th in (
                0.1,
                0.2,
                0.3,
                0.5,
                0.7,
                0.8,
                0.9,
                0.95,
                0.98,
                0.99,
                0.995,
                0.999,
            ):
                print(format_cm_line(y_true, p_spam, th), flush=True)
            margins = (eval_logits[:, 1] - eval_logits[:, 0]).tolist()
            print(
                "=== Pre-Softmax Logit Margin (logit_spam - logit_ham) ===", flush=True
            )
            for line in format_margin_tails(y_true, margins):
                print(line, flush=True)
        tok_src = (
            self.base_model_path
            if os.path.isfile(os.path.join(self.base_model_path, "tokenizer.json"))
            else "models/ettin-encoder-17m"
        )
        tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
        has_bias = base_head.bias is not None
        if self.dataset.sparse_mode == "learned":
            full_model = ModernBertWithSparseAndSpamHeadModel.from_pretrained(
                self.base_model_path, local_files_only=True
            )
            full_model.config.spam_bias = has_bias
            if not has_bias:
                full_model.spam_head = nn.Linear(
                    full_model.config.vocab_size,
                    2,
                    bias=False,
                    device=full_model.activation_head.weight.device,
                )
        else:
            base_cfg = AutoConfig.from_pretrained(tok_src, local_files_only=True)
            cfg = BagOfTokensSpamConfig(
                vocab_size=self.dataset.vocab_size,
                sparse_mode=self.dataset.sparse_mode,
                invalid_token_ids=collect_invalid_token_ids(tok, base_cfg),
                spam_bias=has_bias,
            )
            full_model = BagOfTokensSpamModel(cfg)
        full_model.spam_head.load_state_dict(
            {k: v.detach().cpu() for k, v in base_head.state_dict().items()}
        )
        full_model.save_pretrained(args.output_dir)
        tok.save_pretrained(args.output_dir)
        print(f"Saved merged spam model to {args.output_dir}", flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(
        description="Train spam_head directly as anonymous sparse records stream from stdin."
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
        default=10,
        help="Log training metrics every N optimizer steps (default: 10)",
    )
    parser.add_argument("--l1", type=float, default=0.0)
    parser.add_argument("--ham-weight", type=float, default=10.0)
    parser.add_argument(
        "--bias",
        type=str,
        choices=("true", "false"),
        default="true",
        help="Enable or disable bias term on spam_head (default: true)",
    )
    cli_args = parser.parse_args()
    assert cli_args.grad_accum >= 1, "--grad-accum must be >= 1"
    assert cli_args.batch_size >= 1, "--batch-size must be >= 1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.init()
    dataset = StdinCachedIterableDataset(seed=42)
    vocab_size = dataset.vocab_size
    spam_head = nn.Linear(vocab_size, 2, bias=cli_args.bias == "true").to(device)
    with torch.no_grad():
        spam_head.weight.normal_(mean=0.0, std=0.02)
        if spam_head.bias is not None:
            spam_head.bias.zero_()
    if dataset.sparse_mode == "learned":
        st_path = os.path.join(cli_args.base_model, "model.safetensors")
        if os.path.isfile(st_path):
            from safetensors.torch import load_file

            sd = load_file(st_path, device=str(device))
            if "spam_head.weight" in sd:
                with torch.no_grad():
                    spam_head.weight.copy_(sd["spam_head.weight"])
                    if spam_head.bias is not None and "spam_head.bias" in sd:
                        spam_head.bias.copy_(sd["spam_head.bias"])
    print(
        f"Streaming {len(dataset)} sparse records from stdin (vocab_size={vocab_size}, batch_size={cli_args.batch_size}, grad_accum={cli_args.grad_accum})...",
        flush=True,
    )
    training_args = TrainingArguments(
        output_dir=cli_args.output_dir,
        num_train_epochs=cli_args.epochs,
        per_device_train_batch_size=cli_args.batch_size,
        gradient_accumulation_steps=cli_args.grad_accum,
        learning_rate=cli_args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        logging_steps=cli_args.logging_steps,
        logging_first_step=True,
        save_strategy="epoch",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),
        save_total_limit=1,
        save_only_model=True,
    )
    trainer = StdinSpamTrainer(
        model=spam_head,
        args=training_args,
        train_dataset=dataset,
        data_collator=StdinDenseCollator(vocab_size),
        callbacks=[EpochAndSaveCallback(cli_args.base_model, dataset)],
        l1=cli_args.l1,
        ham_weight=cli_args.ham_weight,
    )
    trainer.train()
    print("\nRepeatedly misclassified samples:", flush=True)
    for (sample_idx, lbl), count in trainer.misclassified.most_common():
        if count >= 2:
            print(f"{count} sample#{sample_idx} (label={lbl})", flush=True)


if __name__ == "__main__":
    main()
