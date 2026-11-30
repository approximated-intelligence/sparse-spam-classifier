import os

os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import struct
import sys
import time

import numpy as np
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
    )
    print(
        f"Encoding {len(records)} emails on CPU (threads={torch.get_num_threads()}, max_length={args.max_length})...",
        file=sys.stderr,
        flush=True,
    )

    manifest_fh = open(args.manifest, "w", encoding="utf-8") if args.manifest else None
    out = sys.stdout.buffer
    # Header: magic (4B), vocab_size (<I), num_records (<I)
    out.write(b"SPSF" + struct.pack("<II", vocab_size, len(records)))
    out.flush()
    t0 = time.monotonic()

    try:
        for i in range(0, len(records), args.batch_size):
            batch = records[i : i + args.batch_size]
            texts = []
            for offset, item in enumerate(batch):
                try:
                    with open(item["path"], "rb") as f:
                        mid, text = normalize_email(f.read())
                except Exception as exc:
                    print(
                        f"EXCEPTION_TODO::{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    mid, text = "<error>", ""
                if manifest_fh is not None:
                    manifest_fh.write(
                        f"{i + offset}\t{int(item['label'])}\t{item['path']}\t{mid}\n"
                    )
                texts.append(text)

            if manifest_fh is not None:
                manifest_fh.flush()

            enc = tokenizer(
                texts,
                padding="longest",
                truncation=True,
                max_length=args.max_length,
                pad_to_multiple_of=64,
                return_tensors="pt",
            ).to(device)

            with torch.inference_mode():
                embs = model(**enc)["embeddings"]

            buf = bytearray()
            for item, row in zip(batch, embs):
                (nz,) = torch.nonzero(row > 0.0, as_tuple=True)
                ids_bytes = nz.cpu().numpy().astype("<u2").tobytes()
                vals_bytes = row[nz].float().cpu().numpy().astype("<f4").tobytes()
                nnz = len(ids_bytes) // 2
                # Record layout: label (uint8), nnz (uint16), ids (<u2[nnz]), vals (<f4[nnz])
                buf.extend(struct.pack("<BH", int(item["label"]), nnz))
                buf.extend(ids_bytes)
                buf.extend(vals_bytes)

            out.write(buf)
            out.flush()

            done = i + len(batch)
            elapsed = max(1e-6, time.monotonic() - t0)
            rate = done / elapsed
            eta = (len(records) - done) / rate if rate > 0 else 0.0
            print(
                f"Encoded {done}/{len(records)} ({100.0 * done / len(records):.1f}%) | {rate:.1f} emails/s | ETA {eta:.0f}s",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if manifest_fh is not None:
            manifest_fh.close()


if __name__ == "__main__":
    main()
