import argparse
import os
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from email_normalization import normalize_email, sample_balanced_dirs, seen_exceptions
from model_definition import SPARSE_MODES, ModernBertWithSparseAndSpamHeadModel


class SpamCollator:
    def __init__(self, tokenizer, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features: list[dict]) -> dict:
        items: list[dict] = []
        for x in features:
            if "text" in x:
                items.append(x)
            else:
                try:
                    with open(x["path"], "rb") as f:
                        mid, text = normalize_email(f.read())
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    if err not in seen_exceptions:
                        seen_exceptions.add(err)
                        print(f"EXCEPTION_TODO::{err}", flush=True)
                    mid, text = ("<error>", "")
                items.append(
                    {"mid": mid, "path": x["path"], "text": text, "label": x["label"]}
                )
        enc = self.tokenizer(
            [x["text"] for x in items],
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=64,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([x["label"] for x in items], dtype=torch.long),
            "meta": [(x["mid"], x["path"]) for x in items],
        }


class SpamTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.misclassified = Counter()

    def compute_loss(
        self, model, inputs, num_items_in_batch=None, return_outputs=False
    ):
        device = next(model.parameters()).device
        labels = inputs["labels"].to(device)
        outputs = model(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
        )
        logits = outputs["spam_logits"]
        loss = torch.nn.functional.cross_entropy(logits, labels)
        with torch.no_grad():
            for (mid, path), pred, label in zip(
                inputs["meta"], logits.argmax(dim=-1), labels
            ):
                if pred != label:
                    self.misclassified[mid, path] += 1
        return (loss, outputs) if return_outputs else loss


def _eval_local_cm(
    model: ModernBertWithSparseAndSpamHeadModel,
    collator: SpamCollator,
    eval_items: list[dict],
    batch_size: int = 32,
) -> tuple[list[int], list[float]]:
    device = next(model.parameters()).device
    y_true: list[int] = []
    p_spam: list[float] = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(eval_items), batch_size):
            batch = collator(eval_items[start : start + batch_size])
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probs = out["spam_probs"].select(dim=-1, index=1).float().cpu().tolist()
            p_spam.extend(probs)
            y_true.extend(batch["labels"].tolist())
    if was_training:
        model.train()
    return (y_true, p_spam)


def _format_cm_line(
    y_true: list[int], p_spam: list[float], threshold: float = 0.5
) -> str:
    tp = sum((1 for yt, ps in zip(y_true, p_spam) if ps >= threshold and yt == 1))
    tn = sum((1 for yt, ps in zip(y_true, p_spam) if ps < threshold and yt == 0))
    fp = sum((1 for yt, ps in zip(y_true, p_spam) if ps >= threshold and yt == 0))
    fn = sum((1 for yt, ps in zip(y_true, p_spam) if ps < threshold and yt == 1))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    fpr = fp / (fp + tn) if fp + tn > 0 else 0.0
    return f"th={threshold:4.2f} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} fpr={fpr:.4f} | CM[TP={tp} FP={fp} TN={tn} FN={fn}]"


class EpochProgressCallback(TrainerCallback):
    def __init__(
        self, collator: SpamCollator, eval_items: list[dict], batch_size: int = 32
    ):
        self.collator = collator
        self.eval_items = eval_items
        self.batch_size = batch_size

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        ep = int(round(state.epoch))
        msg = f"[Epoch {ep}/{int(args.num_train_epochs)}] step={state.global_step}/{state.max_steps}"
        if self.eval_items and model is not None:
            base_model = model.module if hasattr(model, "module") else model
            y_true, p_spam = _eval_local_cm(
                base_model, self.collator, self.eval_items, self.batch_size
            )
            msg += " | EVAL " + _format_cm_line(y_true, p_spam, 0.5)
        print(msg, flush=True)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if not self.eval_items or model is None:
            return
        base_model = model.module if hasattr(model, "module") else model
        y_true, p_spam = _eval_local_cm(
            base_model, self.collator, self.eval_items, self.batch_size
        )
        print(
            f"\n=== Held-Out Eval Confusion Matrix Sweep (n={len(y_true)}) ===",
            flush=True,
        )
        for th in (0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
            print(_format_cm_line(y_true, p_spam, th), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train sparse spam classifier.")
    parser.add_argument(
        "--model",
        "--base-model",
        dest="base_model",
        type=str,
        default="./checkpoints-mmarco/checkpoint-100000",
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max total emails sampled evenly across all ham/spam dirs",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="Gradient accumulation steps"
    )
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--output-dir", type=str, default="./checkpoints-spam")
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Max token length per email (default: 2048)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N balanced records (default: 0)",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.1,
        help="Fraction of additional disjoint balanced records used for eval (default: 0.10)",
    )
    parser.add_argument(
        "--sparse-mode", type=str, choices=list(SPARSE_MODES), default="learned"
    )
    cli_args = parser.parse_args()
    assert cli_args.batch_size >= 1, "--batch-size must be >= 1"
    assert cli_args.grad_accum >= 1, "--grad-accum must be >= 1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        "models/ettin-encoder-17m", local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, "Expected fast tokenizer for ettin-encoder-17m"
    model = ModernBertWithSparseAndSpamHeadModel.from_pretrained(
        cli_args.base_model, local_files_only=True, sparse_mode=cli_args.sparse_mode
    )
    model.setup_for_spam_training().to(device)
    ham_dirs = cli_args.ham or ["./maildir/ham"]
    spam_dirs = cli_args.spam or ["./maildir/spam"]
    assert cli_args.eval_ratio >= 0.0, "--eval-ratio must be >= 0.0"
    if cli_args.limit is not None:
        n_eval_req = int(round(cli_args.limit * cli_args.eval_ratio))
        all_items = sample_balanced_dirs(
            ham_dirs,
            spam_dirs,
            cli_args.limit + n_eval_req,
            seed=42,
            offset=cli_args.offset,
        )
        dataset = all_items[: cli_args.limit]
        eval_dataset = all_items[cli_args.limit :]
    else:
        all_items = sample_balanced_dirs(
            ham_dirs, spam_dirs, None, seed=42, offset=cli_args.offset
        )
        n_eval = int(
            round(len(all_items) * cli_args.eval_ratio / (1.0 + cli_args.eval_ratio))
        )
        dataset = all_items[: len(all_items) - n_eval]
        eval_dataset = all_items[len(all_items) - n_eval :]
    n_ham = sum(1 for x in dataset if x["label"] == 0)
    n_spam = len(dataset) - n_ham
    print(
        f"Sampled {len(dataset)} emails (ham={n_ham}, spam={n_spam}, batch_size={cli_args.batch_size}, grad_accum={cli_args.grad_accum}).",
        flush=True,
    )
    args = TrainingArguments(
        output_dir=cli_args.output_dir,
        num_train_epochs=cli_args.epochs,
        per_device_train_batch_size=cli_args.batch_size,
        gradient_accumulation_steps=cli_args.grad_accum,
        learning_rate=cli_args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        logging_steps=10,
        logging_first_step=True,
        save_strategy="epoch",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
    )
    trainer = SpamTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=SpamCollator(tokenizer, max_length=cli_args.max_length),
        callbacks=[
            EpochProgressCallback(
                SpamCollator(tokenizer, max_length=cli_args.max_length),
                eval_dataset,
                cli_args.batch_size,
            )
        ],
    )
    trainer.train()
    print(
        "\nRepeatedly misclassified emails (likely mislabeled or hard outliers):",
        flush=True,
    )
    for (mid, path), count in trainer.misclassified.most_common():
        if count >= 2:
            print(f"{count} {path} {mid}", flush=True)


if __name__ == "__main__":
    main()
