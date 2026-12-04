import argparse
import os
import sys
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PreTrainedModel,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from email_normalization import (
    normalize_email,
    read_normalized_email,
    sample_balanced_dirs,
    seen_exceptions,
)
from metrics_support import format_cm_line, format_margin_summary, format_margin_tails
from model_definition import (
    SPARSE_MODES,
    BagOfTokensSpamConfig,
    BagOfTokensSpamModel,
    ModernBertWithSparseAndSpamHeadModel,
    collect_invalid_token_ids,
)


class SpamCollator:
    def __init__(
        self, tokenizer, max_length: int = 2048, already_normalized: bool = False
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.already_normalized = already_normalized

    def __call__(self, features: list[dict]) -> dict:
        items: list[dict] = []
        for x in features:
            if "text" in x:
                items.append(x)
            else:
                try:
                    with open(x["path"], "rb") as f:
                        mid, text = (
                            read_normalized_email
                            if self.already_normalized
                            else normalize_email
                        )(f.read())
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
    def __init__(self, *args, l1=0.0, ham_weight=10.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.misclassified = Counter()
        self.l1 = float(l1)
        self.ham_weight = float(ham_weight)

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
        cw = (
            torch.tensor([self.ham_weight, 1.0], device=device, dtype=logits.dtype)
            if self.ham_weight != 1.0
            else None
        )
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=cw)
        if self.l1 > 0.0:
            base_m = model.module if hasattr(model, "module") else model
            active_cols = (outputs["embeddings"] != 0).any(dim=0)
            loss = loss + self.l1 * base_m.spam_head.weight[:, active_cols].abs().sum()
        with torch.no_grad():
            for (mid, path), pred, label in zip(
                inputs["meta"], logits.argmax(dim=-1), labels
            ):
                if pred != label:
                    self.misclassified[mid, path] += 1
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.eval()
        with self.compute_loss_context_manager():
            loss = self.compute_loss(
                model, inputs, num_items_in_batch=num_items_in_batch
            )
        if self.args.n_gpu > 1:
            loss = loss.mean()
        self.accelerator.backward(loss)
        return loss.detach() / self.args.gradient_accumulation_steps


def _eval_local_cm(
    model: PreTrainedModel,
    collator: SpamCollator,
    eval_items: list[dict],
    batch_size: int = 32,
) -> tuple[list[int], list[float], list[float]]:
    device = next(model.parameters()).device
    y_true: list[int] = []
    p_spam: list[float] = []
    margins: list[float] = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(eval_items), batch_size):
            batch = collator(eval_items[start : start + batch_size])
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            logits = out["spam_logits"].float().cpu()
            probs = out["spam_probs"].select(dim=-1, index=1).float().cpu().tolist()
            p_spam.extend(probs)
            y_true.extend(batch["labels"].tolist())
            margins.extend((logits[:, 1] - logits[:, 0]).tolist())
    if was_training:
        model.train()
    return (y_true, p_spam, margins)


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
            y_true, p_spam, margins = _eval_local_cm(
                base_model, self.collator, self.eval_items, self.batch_size
            )
            msg += (
                " | EVAL "
                + format_cm_line(y_true, p_spam, 0.5)
                + " | "
                + format_margin_summary(y_true, margins)
            )
        print(msg, flush=True)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if not self.eval_items or model is None:
            return
        base_model = model.module if hasattr(model, "module") else model
        y_true, p_spam, margins = _eval_local_cm(
            base_model, self.collator, self.eval_items, self.batch_size
        )
        print(
            f"\n=== Held-Out Eval Confusion Matrix Sweep (n={len(y_true)}) ===",
            flush=True,
        )
        for th in (0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
            print(format_cm_line(y_true, p_spam, th), flush=True)
        print("=== Pre-Softmax Logit Margin (logit_spam - logit_ham) ===", flush=True)
        for line in format_margin_tails(y_true, margins):
            print(line, flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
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
    parser.add_argument("--l1", type=float, default=0.0)
    parser.add_argument("--ham-weight", type=float, default=10.0)
    parser.add_argument(
        "--bias",
        type=str,
        choices=("true", "false"),
        default="true",
        help="Enable or disable bias term on spam_head (default: true)",
    )
    parser.add_argument(
        "--already-normalized",
        action="store_true",
        help="Skip normalize_email() for pre-flattened inputs",
    )
    cli_args = parser.parse_args()
    assert cli_args.batch_size >= 1, "--batch-size must be >= 1"
    assert cli_args.grad_accum >= 1, "--grad-accum must be >= 1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_src = (
        cli_args.base_model
        if os.path.isfile(os.path.join(cli_args.base_model, "tokenizer.json"))
        else "models/ettin-encoder-17m"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tok_src, local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, f"Expected fast tokenizer for {tok_src}"
    if cli_args.sparse_mode == "learned":
        model = ModernBertWithSparseAndSpamHeadModel.from_pretrained(
            cli_args.base_model, local_files_only=True
        )
        model.config.spam_bias = cli_args.bias == "true"
        if cli_args.bias == "false":
            model.spam_head = torch.nn.Linear(
                model.config.vocab_size,
                2,
                bias=False,
                device=model.activation_head.weight.device,
            )
            model.post_init()
        model.setup_for_spam_training().to(device)
    else:
        base_cfg = AutoConfig.from_pretrained(tok_src, local_files_only=True)
        cfg = BagOfTokensSpamConfig(
            vocab_size=int(base_cfg.vocab_size),
            sparse_mode=cli_args.sparse_mode,
            invalid_token_ids=collect_invalid_token_ids(tokenizer, base_cfg),
            spam_bias=cli_args.bias == "true",
        )
        model = BagOfTokensSpamModel(cfg).to(device)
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
    trainer = SpamTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=SpamCollator(
            tokenizer,
            max_length=cli_args.max_length,
            already_normalized=cli_args.already_normalized,
        ),
        callbacks=[
            EpochProgressCallback(
                SpamCollator(
                    tokenizer,
                    max_length=cli_args.max_length,
                    already_normalized=cli_args.already_normalized,
                ),
                eval_dataset,
                cli_args.batch_size,
            )
        ],
        l1=cli_args.l1,
        ham_weight=cli_args.ham_weight,
        processing_class=tokenizer,
    )
    trainer.train()
    model.save_pretrained(cli_args.output_dir)
    tokenizer.save_pretrained(cli_args.output_dir)
    print(
        "\nRepeatedly misclassified emails (likely mislabeled or hard outliers):",
        flush=True,
    )
    for (mid, path), count in trainer.misclassified.most_common():
        if count >= 2:
            print(f"{count} {path} {mid}", flush=True)


if __name__ == "__main__":
    main()
