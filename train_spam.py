import argparse
import os
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from email_normalization import normalize_email, sample_balanced_dirs, seen_exceptions
from model_definition import ModernBertWithSparseAndSpamHeadModel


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


class EpochProgressCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        print(
            f"[Epoch {int(round(state.epoch))}/{int(args.num_train_epochs)}] step={state.global_step}/{state.max_steps}",
            flush=True,
        )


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
    cli_args = parser.parse_args()
    assert cli_args.batch_size >= 1, "--batch-size must be >= 1"
    assert cli_args.grad_accum >= 1, "--grad-accum must be >= 1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        "models/ettin-encoder-17m", local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, "Expected fast tokenizer for ettin-encoder-17m"
    model = ModernBertWithSparseAndSpamHeadModel.from_pretrained(
        cli_args.base_model, local_files_only=True
    )
    model.setup_for_spam_training().to(device)
    ham_dirs = cli_args.ham or ["./maildir/ham"]
    spam_dirs = cli_args.spam or ["./maildir/spam"]
    dataset = sample_balanced_dirs(ham_dirs, spam_dirs, cli_args.limit, seed=42)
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
        warmup_steps=150,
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
        data_collator=SpamCollator(tokenizer, max_length=2048),
        callbacks=[EpochProgressCallback()],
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
