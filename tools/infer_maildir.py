import argparse
import csv
import os
import sys
import time
from itertools import islice
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from transformers import AutoModel, AutoTokenizer

import model_definition
from email_normalization import normalize_email, read_normalized_email


def _iter_maildir(path: str):
    subdirs = [
        os.path.join(path, sub)
        for sub in ("cur", "new")
        if os.path.isdir(os.path.join(path, sub))
    ]
    scan_dirs = subdirs if subdirs else [path]
    for folder in scan_dirs:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.is_file() and (not entry.name.startswith(".")):
                    yield entry.path


def _infer_label(p_spam: float, ham_threshold: float, spam_threshold: float) -> str:
    if p_spam >= spam_threshold:
        return "SPAM"
    if p_spam < ham_threshold:
        return "HAM"
    return "UNC"


def _batched_infer(
    model,
    tokenizer,
    paths_iter,
    max_length: int,
    batch_size: int,
    ham_threshold: float,
    spam_threshold: float,
    include_mids: bool,
    device: torch.device,
    already_normalized: bool = False,
):
    while True:
        chunk = list(islice(paths_iter, batch_size))
        if not chunk:
            break
        mids: list[str] = []
        texts: list[str] = []
        full_paths: list[str] = []
        for path in chunk:
            full_paths.append(os.path.abspath(path))
            try:
                raw = Path(path).read_bytes()
                mid, text = (
                    read_normalized_email if already_normalized else normalize_email
                )(raw)
            except Exception as exc:
                mid, text = (f"<error:{type(exc).__name__}>", "")
            mids.append(mid)
            texts.append(text)
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="longest",
            pad_to_multiple_of=64,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            outputs = model(**enc)
            logits = outputs["spam_logits"].float().cpu().numpy()
            probs = outputs["spam_probs"].float().cpu().numpy()
        batch_rows = []
        for fpath, mid, (p_ham, p_spam), (l_ham, l_spam) in zip(
            full_paths, mids, probs, logits
        ):
            row = {
                "inferred_label": _infer_label(
                    float(p_spam), ham_threshold, spam_threshold
                ),
                "ham_logit": f"{float(l_ham):.6f}",
                "spam_logit": f"{float(l_spam):.6f}",
                "spam_prob": f"{float(p_spam):.6f}",
                "path": fpath,
            }
            if include_mids:
                row["mid"] = mid
            batch_rows.append(row)
        yield batch_rows


def main() -> None:
    _ = model_definition.SPARSE_MODES
    parser = argparse.ArgumentParser(
        description="Stream spam inference on a Maildir with HAM / UNC / SPAM 3-way labeling."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved spam checkpoint directory",
    )
    parser.add_argument(
        "--maildir", type=str, required=True, help="Path to Maildir directory"
    )
    parser.add_argument(
        "--ham-threshold",
        type=float,
        default=0.25,
        help="Below this P(spam) -> HAM (default: 0.25)",
    )
    parser.add_argument(
        "--spam-threshold",
        type=float,
        default=0.75,
        help="At or above this P(spam) -> SPAM (default: 0.75)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum token sequence length (default: 2048)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Inference batch size (default: 32)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of emails to process",
    )
    parser.add_argument(
        "--mids", action="store_true", help="Include Message-ID column in output"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output TSV file path (defaults to stdout)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Log progress to stderr every N emails (default: 500)",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device override (e.g. cpu, cuda)"
    )
    parser.add_argument(
        "--already-normalized",
        action="store_true",
        help="Skip normalize_email() for pre-flattened inputs",
    )
    args = parser.parse_args()
    if args.ham_threshold > args.spam_threshold:
        parser.error("--ham-threshold must be <= --spam-threshold")
    device = torch.device(
        args.device if args.device else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(
        f"Loading model from {args.model} on {device}...", file=sys.stderr, flush=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    model = (
        AutoModel.from_pretrained(args.model, local_files_only=True).to(device).eval()
    )
    paths_iter = _iter_maildir(args.maildir)
    if args.limit is not None:
        paths_iter = islice(paths_iter, args.limit)
    print(
        f"Streaming {args.maildir} (batch_size={args.batch_size}, ham<{args.ham_threshold}, spam>={args.spam_threshold})...",
        file=sys.stderr,
        flush=True,
    )
    fieldnames = ["inferred_label", "ham_logit", "spam_logit", "spam_prob", "path"]
    if args.mids:
        fieldnames.append("mid")
    out_fh = (
        open(args.output, "w", encoding="utf-8", newline="")
        if args.output
        else sys.stdout
    )
    t0 = time.perf_counter()
    processed = 0
    counts = {"HAM": 0, "UNC": 0, "SPAM": 0}
    next_log = args.progress_every
    try:
        writer = csv.DictWriter(
            out_fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        out_fh.flush()
        for batch_rows in _batched_infer(
            model=model,
            tokenizer=tokenizer,
            paths_iter=paths_iter,
            max_length=args.max_length,
            batch_size=args.batch_size,
            ham_threshold=args.ham_threshold,
            spam_threshold=args.spam_threshold,
            include_mids=args.mids,
            device=device,
            already_normalized=args.already_normalized,
        ):
            writer.writerows(batch_rows)
            out_fh.flush()
            for r in batch_rows:
                counts[r["inferred_label"]] += 1
            processed += len(batch_rows)
            if args.progress_every > 0 and processed >= next_log:
                rate = processed / max(time.perf_counter() - t0, 1e-06)
                print(
                    f"Processed {processed} ({rate:.1f} emails/s) | HAM={counts['HAM']} UNC={counts['UNC']} SPAM={counts['SPAM']}",
                    file=sys.stderr,
                    flush=True,
                )
                next_log += args.progress_every
    finally:
        if args.output:
            out_fh.close()
    elapsed = max(time.perf_counter() - t0, 1e-06)
    print(
        f"Done: {processed} emails in {elapsed:.1f}s ({processed / elapsed:.1f} emails/s) | HAM={counts['HAM']} UNC={counts['UNC']} SPAM={counts['SPAM']}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
