import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import struct
import sys
import time

import torch
from transformers import AutoTokenizer

from email_normalization import normalize_email, sample_balanced_dirs
from model_definition import ModernBertWithSparseHeadModel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode emails on CPU and emit clean float32 sparse records on stdout."
    )
    parser.add_argument(
        "--model", type=str, default="./checkpoints-mmarco/checkpoint-100000"
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional local TSV path on mail host mapping sample index -> path and Message-ID",
    )
    parser.add_argument(
        "--macro-batch-size",
        type=int,
        default=128,
        help="Streaming window size for length-sorted micro-batching (default: 128)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N balanced records (e.g. --offset 100000 for disjoint test split)",
    )
    args = parser.parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        "models/ettin-encoder-17m", local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, "Expected fast tokenizer for ettin-encoder-17m"
    model = ModernBertWithSparseHeadModel.from_pretrained(
        args.model, local_files_only=True
    ).to(device)
    model.eval()
    vocab_size = int(model.config.vocab_size)
    assert vocab_size <= 65535, f"vocab_size {vocab_size} exceeds uint16 range"
    records = sample_balanced_dirs(
        args.ham or ["./maildir/ham"],
        args.spam or ["./maildir/spam"],
        args.limit,
        seed=42,
        offset=args.offset,
    )
    print(
        f"Encoding {len(records)} emails on CPU (threads={torch.get_num_threads()}, max_length={args.max_length})...",
        file=sys.stderr,
        flush=True,
    )
    manifest_fh = open(args.manifest, "w", encoding="utf-8") if args.manifest else None
    out = sys.stdout.buffer
    out.write(b"SPSF" + struct.pack("<II", vocab_size, len(records)))
    out.flush()
    t0 = time.monotonic()
    try:
        window_size = max(args.batch_size, args.macro_batch_size)
        for w_start in range(0, len(records), window_size):
            window = records[w_start : w_start + window_size]
            texts: list[str] = []
            for offset, item in enumerate(window):
                try:
                    with open(item["path"], "rb") as f:
                        mid, text = normalize_email(f.read())
                except Exception as exc:
                    print(
                        f"EXCEPTION_TODO::{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    mid, text = ("<error>", "")
                if manifest_fh is not None:
                    manifest_fh.write(
                        f"{w_start + offset}\t{int(item['label'])}\t{item['path']}\t{mid}\n"
                    )
                texts.append(text)
            if manifest_fh is not None:
                manifest_fh.flush()
            raw_ids = tokenizer(
                texts, truncation=True, max_length=args.max_length, padding=False
            )["input_ids"]
            normed = sorted(
                zip(range(len(window)), window, raw_ids), key=lambda r: len(r[-1])
            )
            ordered_out: list[bytes] = [b""] * len(window)
            for b_start in range(0, len(normed), args.batch_size):
                sub = normed[b_start : b_start + args.batch_size]
                enc = tokenizer.pad(
                    {"input_ids": [r[-1] for r in sub]},
                    padding="longest",
                    pad_to_multiple_of=64,
                    return_tensors="pt",
                ).to(device)
                tok_lens = sorted(enc["attention_mask"].sum(dim=1).tolist())
                padded_len = int(enc["input_ids"].shape[-1])
                n_tok = len(tok_lens)
                q50 = tok_lens[n_tok // 2] if n_tok else 0
                q90 = tok_lens[min(n_tok - 1, int(n_tok * 0.9))] if n_tok else 0
                q95 = tok_lens[min(n_tok - 1, int(n_tok * 0.95))] if n_tok else 0
                print(
                    f"Batch tokens: seq_len={padded_len} min={min(tok_lens)} p50={q50} avg={sum(tok_lens) / max(n_tok, 1):.0f} p90={q90} p95={q95} max={max(tok_lens)}",
                    file=sys.stderr,
                    flush=True,
                )
                with torch.inference_mode():
                    embs = model(**enc)["embeddings"]
                for (orig_off, item, _), row in zip(sub, embs):
                    (nz,) = torch.nonzero(row > 0.0, as_tuple=True)
                    ids_bytes = nz.cpu().numpy().astype("<u2").tobytes()
                    vals_bytes = row[nz].float().cpu().numpy().astype("<f4").tobytes()
                    ordered_out[orig_off] = (
                        struct.pack("<BH", int(item["label"]), len(ids_bytes) // 2)
                        + ids_bytes
                        + vals_bytes
                    )
            out.write(b"".join(ordered_out))
            out.flush()
            done = w_start + len(window)
            rate = done / max(1e-06, time.monotonic() - t0)
            print(
                f"Encoded {done}/{len(records)} ({100.0 * done / len(records):.1f}%) | {rate:.1f} emails/s | ETA {(len(records) - done) / max(rate, 1e-06):.0f}s",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if manifest_fh is not None:
            manifest_fh.close()


if __name__ == "__main__":
    main()
