import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import struct
import sys
import time

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer

from email_normalization import (
    normalize_email,
    read_normalized_email,
    sample_balanced_dirs,
)
from model_definition import (
    SPARSE_MODE_TO_ID,
    SPARSE_MODES,
    ModernBertWithSparseHeadModel,
    collect_invalid_token_ids,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode emails on CPU and emit clean float32 sparse records on stdout."
    )
    parser.add_argument(
        "--model", type=str, default="./checkpoints-mmarco/checkpoint-100000"
    )
    parser.add_argument(
        "--sparse-mode", type=str, choices=list(SPARSE_MODES), default="learned"
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=2048)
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
        help="Skip the first N balanced records (default: 0)",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.1,
        help="Fraction of additional disjoint balanced records streamed for eval (default: 0.10)",
    )
    parser.add_argument(
        "--already-normalized",
        action="store_true",
        help="Skip normalize_email() for pre-flattened inputs",
    )
    args = parser.parse_args()
    assert args.eval_ratio >= 0.0, "--eval-ratio must be >= 0.0"
    device = torch.device("cpu")
    tok_src = (
        args.model
        if os.path.isfile(os.path.join(args.model, "tokenizer.json"))
        else "models/ettin-encoder-17m"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tok_src, local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, f"Expected fast tokenizer for {tok_src}"
    if args.sparse_mode == "learned":
        model = ModernBertWithSparseHeadModel.from_pretrained(
            args.model, local_files_only=True
        ).to(device)
        model.eval()
        vocab_size = int(model.config.vocab_size)
        special_ids_arr = np.empty(0, dtype=np.int64)
    else:
        model = None
        cfg = AutoConfig.from_pretrained(tok_src, local_files_only=True)
        vocab_size = int(cfg.vocab_size)
        special_ids_arr = np.array(
            collect_invalid_token_ids(tokenizer, cfg), dtype=np.int64
        )
    assert vocab_size <= 65535, f"vocab_size {vocab_size} exceeds uint16 range"
    ham_dirs = args.ham or ["./maildir/ham"]
    spam_dirs = args.spam or ["./maildir/spam"]
    if args.limit is not None:
        n_eval_req = int(round(args.limit * args.eval_ratio))
        total_fetch = args.limit + n_eval_req
        all_records = sample_balanced_dirs(
            ham_dirs, spam_dirs, total_fetch, seed=42, offset=args.offset
        )
        train_records = all_records[: args.limit]
        eval_records = all_records[args.limit :]
    else:
        all_records = sample_balanced_dirs(
            ham_dirs, spam_dirs, None, seed=42, offset=args.offset
        )
        n_eval = int(
            round(len(all_records) * args.eval_ratio / (1.0 + args.eval_ratio))
        )
        train_records = all_records[: len(all_records) - n_eval]
        eval_records = all_records[len(all_records) - n_eval :]
    records = eval_records + train_records
    print(
        f"Encoding {len(train_records)} train + {len(eval_records)} eval emails on CPU (threads={torch.get_num_threads()}, max_length={args.max_length})...",
        file=sys.stderr,
        flush=True,
    )
    manifest_fh = open(args.manifest, "w", encoding="utf-8") if args.manifest else None
    out = sys.stdout.buffer
    out.write(
        b"SPSF"
        + struct.pack(
            "<BIII",
            SPARSE_MODE_TO_ID[args.sparse_mode],
            vocab_size,
            len(train_records),
            len(eval_records),
        )
    )
    out.flush()
    t0 = time.monotonic()
    try:
        norm_n, norm_mean, norm_m2 = (0, 0.0, 0.0)
        window_size = max(args.batch_size, args.macro_batch_size)
        for w_start in range(0, len(records), window_size):
            window = records[w_start : w_start + window_size]
            texts: list[str] = []
            for offset, item in enumerate(window):
                g_idx = w_start + offset
                split = "eval" if g_idx < len(eval_records) else "train"
                t_item = time.monotonic()
                n_bytes = 0
                try:
                    with open(item["path"], "rb") as f:
                        raw = f.read()
                    n_bytes = len(raw)
                    mid, text = (
                        read_normalized_email
                        if args.already_normalized
                        else normalize_email
                    )(raw)
                except Exception as exc:
                    print(
                        f"EXCEPTION_TODO::{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    mid, text = ("<error>", "")
                dt_item = time.monotonic() - t_item
                if norm_n >= 20:
                    norm_std = (norm_m2 / (norm_n - 1)) ** 0.5
                    if norm_std > 0.0 and dt_item > norm_mean + 3.0 * norm_std:
                        z_sc = (dt_item - norm_mean) / norm_std
                        print(
                            f"SLOW_EMAIL_3SIGMA::z={z_sc:.1f} dt={dt_item:.3f}s (mean={norm_mean:.4f}s std={norm_std:.4f}s) bytes={n_bytes} idx={g_idx} path={item['path']}",
                            file=sys.stderr,
                            flush=True,
                        )
                norm_n += 1
                delta = dt_item - norm_mean
                norm_mean += delta / norm_n
                norm_m2 += delta * (dt_item - norm_mean)
                if manifest_fh is not None:
                    manifest_fh.write(
                        f"{g_idx}\t{split}\t{int(item['label'])}\t{item['path']}\t{mid}\n"
                    )
                texts.append(text)
            if manifest_fh is not None:
                manifest_fh.flush()
            raw_ids = tokenizer(
                texts, truncation=True, max_length=args.max_length, padding=False
            )["input_ids"]
            if args.sparse_mode != "learned":
                ordered_out: list[bytes] = []
                for item, seq_ids in zip(window, raw_ids):
                    arr = np.asarray(seq_ids, dtype=np.int64)
                    if len(special_ids_arr) > 0 and len(arr) > 0:
                        arr = arr[~np.isin(arr, special_ids_arr)]
                    if len(arr) > 0:
                        uids, cnts = np.unique(arr, return_counts=True)
                        match args.sparse_mode:
                            case "binary":
                                vals = np.ones(len(uids), dtype="<f4")
                            case "count":
                                vals = cnts.astype("<f4")
                            case "log1p":
                                vals = np.log1p(cnts).astype("<f4")
                            case "softlog":
                                lg = np.log1p(cnts)
                                vals = (lg / (1.0 + lg)).astype("<f4")
                            case _:
                                raise ValueError(
                                    f"Unsupported sparse_mode: {args.sparse_mode!r}"
                                )
                        ib, vb = (uids.astype("<u2").tobytes(), vals.tobytes())
                    else:
                        ib, vb = (b"", b"")
                    ordered_out.append(
                        struct.pack("<BH", int(item["label"]), len(ib) // 2) + ib + vb
                    )
            else:
                normed = sorted(
                    zip(range(len(window)), window, raw_ids), key=lambda r: len(r[-1])
                )
                ordered_out = [b""] * len(window)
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
                        ib = nz.cpu().numpy().astype("<u2").tobytes()
                        vb = row[nz].float().cpu().numpy().astype("<f4").tobytes()
                        ordered_out[orig_off] = (
                            struct.pack("<BH", int(item["label"]), len(ib) // 2)
                            + ib
                            + vb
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
