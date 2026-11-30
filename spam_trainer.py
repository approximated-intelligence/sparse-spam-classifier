import mailbox
import os
import re
from collections import Counter
from email import policy
from email.parser import BytesParser
from html import unescape

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from datasets import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments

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


def normalize_email(raw_bytes: bytes) -> tuple[str, str]:
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    mid = " ".join(str(msg.get("message-id", "")).split()) or "<no-message-id>"

    # 1. Filtered, unfolded headers (equivalent to formail -cz -X ...)
    headers = [
        f"{key}: {clean_val}"
        for key in KEEP_HEADERS
        for val in msg.get_all(key, [])
        if (clean_val := " ".join(str(val).split()))
    ]

    # 2. Decode both text/plain and text/html parts into one string
    bodies = []
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            content = part.get_content()
        except Exception:
            payload = part.get_payload(decode=True)
            charset = part.get_content_charset() or "utf-8"
            content = payload.decode(charset, errors="ignore") if payload else ""

        if ctype == "text/html":
            content = html_to_text(content)
        content = content.replace("\r", "").strip()
        if content:
            bodies.append(content)

    text = ("\n".join(headers) + "\n\n" + "\n\n".join(bodies)).strip()
    return mid, text


def load_maildir(path: str, label: int) -> list[dict]:
    records = []
    mdir = mailbox.Maildir(path, create=False)
    for key in mdir.keys():
        file_path = os.path.join(path, mdir._lookup(key))
        with open(file_path, "rb") as f:
            mid, text = normalize_email(f.read())
        records.append(
            {
                "mid": mid,
                "path": file_path,
                "text": text,
                "label": float(label),
            }
        )
    return records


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
        enc = self.tokenizer(
            [x["text"] for x in inputs],
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=64,
            return_tensors="pt",
        ).to(device)
        labels = torch.tensor(
            [x["label"] for x in inputs], dtype=torch.float32, device=device
        )

        outputs = model(**enc)
        logits = outputs["spam_logits"]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)

        with torch.no_grad():
            preds = (logits > 0.0).float()
            for item, pred, label in zip(inputs, preds, labels):
                if pred != label:
                    self.misclassified[(item["mid"], item["path"])] += 1

        return (loss, outputs) if return_outputs else loss


def main():
    checkpoint_dir = "./checkpoints-mmarco/checkpoint-100000"
    ham_dir = "./maildir/ham"
    spam_dir = "./maildir/spam"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        "models/ettin-encoder-17m", local_files_only=True, use_fast=True
    )
    model = ModernBertWithSparseAndSpamHeadModel.from_pretrained(
        checkpoint_dir, local_files_only=True
    )
    model.setup_for_spam_training().to(device)

    dataset = Dataset.from_list(
        load_maildir(ham_dir, 0) + load_maildir(spam_dir, 1)
    ).shuffle(seed=42)

    args = TrainingArguments(
        output_dir="./checkpoints-spam",
        num_train_epochs=3,
        per_device_train_batch_size=32,
        learning_rate=1e-3,
        lr_scheduler_type="cosine",
        warmup_steps=150,
        logging_steps=100,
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
    )
    trainer.train()

    print("\nRepeatedly misclassified emails (likely mislabeled or hard outliers):", flush=True)
    for (mid, path), count in trainer.misclassified.most_common():
        if count >= 2:
            print(f"{count} {path} {mid}", flush=True)


if __name__ == "__main__":
    main()
