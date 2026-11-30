import argparse
import itertools
import os
import random
import re
from collections import Counter
from email import policy
from email.parser import BytesParser
from html import unescape

seen_exceptions: set[str] = set()
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from datasets import Dataset
from model_definition import ModernBertWithSparseAndSpamHeadModel

# Matches the -X headers from formail normalization script
KEEP_HEADERS = (
    "message-id",
    "in-reply-to",
    "references",
    "from",
    "envelope-from",
    "sender",
    "envelope-sender",
    "reply-to",
    "list-id",
    "mailing-list",
    "rt-ticket",
    "rt-originator",
    "to",
    "envelope-to",
    "original-recipient",
    "cc",
    "date",
    "date-warning",
    "subject",
    "total",
    "content-id",
    "content-type",
    "content-language",
    "content-location",
    "content-disposition",
    "content-description",
    "content-transfer-encoding",
    "git-commit-id",
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")


def html_to_text(raw_html: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw_html)
    text = HTML_TAG_RE.sub(" ", text)
    text = unescape(text)
    text = WS_RE.sub(" ", text)
    return BLANK_LINES_RE.sub("\n\n", text).strip()


def _decode_payload(payload: bytes | None, declared_charset: str | None) -> str:
    if not payload:
        return ""
    candidates: list[str] = []
    if declared_charset:
        cleaned = declared_charset.strip().strip('"').strip("'").lower()
        if cleaned.startswith("3d"):
            cleaned = cleaned[2:].strip('"').strip("'")
        candidates.append(cleaned)
        if cleaned.startswith("cp-"):
            candidates.append("cp" + cleaned[3:])
    candidates.extend(["utf-8", "cp1252", "latin-1"])
    seen: set[str] = set()
    for enc in candidates:
        if not enc or enc in seen:
            continue
        seen.add(enc)
        try:
            return payload.decode(enc, errors="strict")
        except LookupError, UnicodeDecodeError:
            continue
    return payload.decode("latin-1", errors="replace")


def normalize_email(raw_bytes: bytes) -> tuple[str, str]:
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    mid = " ".join(str(msg.get("message-id", "")).split()) or "<no-message-id>"

    # 1. Filtered, unfolded headers (equivalent to formail -cz -X ...)
    headers = []
    for key in KEEP_HEADERS:
        for val in msg.get_all(key, []):
            try:
                clean_val = " ".join(str(val).split())
            except Exception:
                clean_val = " ".join(repr(val).split())
            if clean_val:
                headers.append(f"{key}: {clean_val}")

    # 2. Decode both text/plain and text/html parts into one string
    bodies = []
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True)
        if isinstance(payload, bytes):
            content = _decode_payload(payload, part.get_content_charset())
        else:
            content = str(payload or "")
        if ctype == "text/html":
            content = html_to_text(content)
        content = content.replace("\r", "").strip()
        if content:
            bodies.append(content)

    text = ("\n".join(headers) + "\n\n" + "\n\n".join(bodies)).strip()
    return mid, text


def index_maildir(path: str, label: int) -> list[dict]:
    items = []
    subdirs = [
        os.path.join(path, sub)
        for sub in ("cur", "new")
        if os.path.isdir(os.path.join(path, sub))
    ]
    scan_dirs = subdirs if subdirs else [path]
    for folder in scan_dirs:
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                if entry.is_file() and (not entry.name.startswith(".")):
                    items.append({"path": entry.path, "label": int(label)})
    return items


def load_maildir(path: str, label: int) -> list[dict]:
    records = []
    errors = []
    subdirs = [
        os.path.join(path, sub)
        for sub in ("cur", "new")
        if os.path.isdir(os.path.join(path, sub))
    ]
    scan_dirs = subdirs if subdirs else [path]
    for folder in scan_dirs:
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                if not entry.is_file() or entry.name.startswith("."):
                    continue
                try:
                    with open(entry.path, "rb") as f:
                        mid, text = normalize_email(f.read())
                    records.append(
                        {
                            "mid": mid,
                            "path": entry.path,
                            "text": text,
                            "label": int(label),
                        }
                    )
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    errors.append((entry.path, err))
                    if err not in seen_exceptions:
                        seen_exceptions.add(err)
                        print(f"EXCEPTION_TODO::{err}", flush=True)
    return (records, errors)


class SpamTrainer(Trainer):
    def __init__(self, tokenizer=None, max_length=2048, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.misclassified = Counter()

    def compute_loss(
        self, model, inputs, num_items_in_batch=None, return_outputs=False
    ):
        device = next(model.parameters()).device
        batch_items = []
        for x in inputs:
            if "text" in x:
                batch_items.append(x)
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
                batch_items.append(
                    {"mid": mid, "path": x["path"], "text": text, "label": x["label"]}
                )
        enc = self.tokenizer(
            [x["text"] for x in batch_items],
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=64,
            return_tensors="pt",
        ).to(device)
        labels = torch.tensor(
            [x["label"] for x in batch_items], dtype=torch.long, device=device
        )
        outputs = model(**enc)
        logits = outputs["spam_logits"]
        loss = torch.nn.functional.cross_entropy(logits, labels)
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            for item, pred, label in zip(batch_items, preds, labels):
                if pred != label:
                    self.misclassified[item["mid"], item["path"]] += 1
        return (loss, outputs) if return_outputs else loss


def _sample_balanced_dirs(
    ham_dirs: list[str], spam_dirs: list[str], limit: int | None, seed: int = 42
) -> list[dict]:
    rng = random.Random(seed)

    def _draw_class(dirs: list[str], label: int, cap: int | None) -> list[dict]:
        pools = [index_maildir(d, label) for d in dirs]
        total_avail = sum((len(p) for p in pools))
        if cap is None or cap >= total_avail:
            items = [item for p in pools for item in p]
            rng.shuffle(items)
            return items
        drawn: list[dict] = []
        remaining = [list(p) for p in pools if p]
        while remaining and len(drawn) < cap:
            share = max(1, (cap - len(drawn)) // len(remaining))
            next_remaining: list[list[dict]] = []
            for pool in remaining:
                take = min(share, len(pool), cap - len(drawn))
                if take == len(pool):
                    drawn.extend(pool)
                elif take > 0:
                    chosen = set(rng.sample(range(len(pool)), take))
                    drawn.extend((pool[i] for i in chosen))
                    next_remaining.append(
                        [pool[i] for i in range(len(pool)) if i not in chosen]
                    )
            remaining = next_remaining
        rng.shuffle(drawn)
        return drawn

    ham_cap = None if limit is None else limit // 2
    spam_cap = None if limit is None else limit - ham_cap
    ham_items = _draw_class(ham_dirs, 0, ham_cap)
    spam_items = _draw_class(spam_dirs, 1, spam_cap)
    if limit is not None and len(ham_items) + len(spam_items) < limit:
        if len(ham_items) < ham_cap:
            spam_items = _draw_class(spam_dirs, 1, limit - len(ham_items))
        elif len(spam_items) < spam_cap:
            ham_items = _draw_class(ham_dirs, 0, limit - len(spam_items))
    combined = ham_items + spam_items
    rng.shuffle(combined)
    return combined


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
    dataset = _sample_balanced_dirs(ham_dirs, spam_dirs, cli_args.limit, seed=42)
    n_ham = sum((1 for x in dataset if x["label"] == 0))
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
        data_collator=lambda x: x,
        tokenizer=tokenizer,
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
