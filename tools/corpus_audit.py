import argparse
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transformers import AutoTokenizer

from email_normalization import (
    TIER1_SIGNAL_ORDER,
    index_maildir,
    normalize_email,
    read_normalized_email,
)

DECODED_CS_RE = re.compile("^Decoded-Charset:\\s*(\\S+)", re.M)
SIZE_BUCKET_RE = re.compile("^size-bucket:\\s*(\\S+)", re.M)
import math

ONE_SIDED_SIGMAS = tuple(
    (z, 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))) for z in (1, 2, 3, 4, 5)
)


def _sigma_quantiles(vals: list[int]) -> dict[str, int]:
    if not vals:
        return {
            "min": 0,
            "p50": 0,
            "1s": 0,
            "2s": 0,
            "3s": 0,
            "4s": 0,
            "5s": 0,
            "max": 0,
        }
    s = sorted(vals)
    n = len(s)
    out = {"min": next(iter(s)), "p50": s[n // 2], "max": s[-1]}
    for z, q in ONE_SIDED_SIGMAS:
        out[f"{z}s"] = s[min(n - 1, int(n * q))]
    return out


import itertools
import multiprocessing as mp


def _audit_worker_labeled(task: tuple[int, str, bool]) -> tuple[int, bool, str, str]:
    lbl, path_str, already_norm = task
    try:
        mid, text = (read_normalized_email if already_norm else normalize_email)(
            Path(path_str).read_bytes()
        )
        return (lbl, True, mid, text)
    except Exception:
        return (lbl, False, "<error>", "")


def _new_stats() -> dict:
    return {
        "total": 0,
        "errors": 0,
        "empty_body": 0,
        "missing_mid": 0,
        "has_x_wire": 0,
        "signals": Counter(),
        "charsets": Counter(),
        "buckets": Counter(),
        "markers": Counter(),
        "char_lens": [],
        "tok_lens": [],
    }


def audit_interleaved(
    ham_items: list[dict],
    spam_items: list[dict],
    tokenizer,
    workers: int = 4,
    tok_batch_size: int = 256,
    already_normalized: bool = False,
) -> tuple[dict, dict]:
    stats = {0: _new_stats(), 1: _new_stats()}
    stats[0]["total"] = len(ham_items)
    stats[1]["total"] = len(spam_items)
    text_bufs: dict[int, list[str]] = {0: [], 1: []}

    def _flush(lbl: int) -> None:
        buf = text_bufs[lbl]
        if not buf:
            return
        enc = tokenizer(
            buf,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            verbose=False,
        )
        stats[lbl]["tok_lens"].extend(len(ids) for ids in enc["input_ids"])
        buf.clear()

    interleaved = [
        (int(item["label"]), item["path"], already_normalized)
        for pair in itertools.zip_longest(ham_items, spam_items)
        for item in pair
        if item is not None
    ]
    total_all = len(interleaved)
    t_start = time.monotonic()
    t_last = t_start
    ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context("spawn")
    with ctx.Pool(processes=max(1, workers), maxtasksperchild=2000) as pool:
        for done, (lbl, ok, mid, text) in enumerate(
            pool.imap_unordered(_audit_worker_labeled, interleaved, chunksize=32),
            start=1,
        ):
            st = stats[lbl]
            if not ok:
                st["errors"] += 1
                continue
            if mid == "<no-message-id>":
                st["missing_mid"] += 1
            hdrs, _, body = text.partition("\n\n")
            if "\nX-Wire-" in "\n" + hdrs:
                st["has_x_wire"] += 1
            body_lines = body.splitlines()
            if body_lines and next(iter(body_lines)).startswith("Generated Features:"):
                for flag in (
                    next(iter(body_lines)).removeprefix("Generated Features:").split()
                ):
                    st["signals"][flag] += 1
                body_after_flags = "\n".join(body_lines[2:]).strip()
            else:
                body_after_flags = body.strip()
            if not body_after_flags or body_after_flags == "1":
                st["empty_body"] += 1
            for cs in set(DECODED_CS_RE.findall(body)):
                st["charsets"][cs] += 1
            for b in SIZE_BUCKET_RE.findall(body):
                st["buckets"][b] += 1
            for marker in ("[img-pixel]", "[button:", "[input:", "[data-uri-link:"):
                if marker in body:
                    st["markers"][marker] += 1
            st["char_lens"].append(len(text))
            text_bufs[lbl].append(text)
            if len(text_bufs[lbl]) >= tok_batch_size:
                _flush(lbl)
            now = time.monotonic()
            if now - t_last >= 10.0:
                _flush(0)
                _flush(1)
                rate = done / max(now - t_start, 1e-06)
                parts = []
                for code, name in ((0, "HAM"), (1, "SPAM")):
                    tl = sorted(stats[code]["tok_lens"])
                    p50 = tl[len(tl) // 2] if tl else 0
                    p95 = tl[min(len(tl) - 1, int(len(tl) * 0.95))] if tl else 0
                    parts.append(
                        f"{name}(n={len(tl)} err={stats[code]['errors']} empty={stats[code]['empty_body']} p50={p50} p95={p95})"
                    )
                print(
                    f"[{done}/{total_all} {100.0 * done / max(total_all, 1):.1f}% | {rate:.0f}/s | ETA {(total_all - done) / max(rate, 1e-06):.0f}s] {' | '.join(parts)}",
                    file=sys.stderr,
                    flush=True,
                )
                t_last = now
    _flush(0)
    _flush(1)
    return (stats[0], stats[1])


def _pct(count: int, total: int) -> str:
    return f"{count:6d} ({100.0 * count / max(total, 1):5.2f}%)"


def main() -> None:
    seen_inodes: set[tuple[int, int]] = set()
    parser = argparse.ArgumentParser(
        description="Audit normalize_email behavior, signal rates, charset fallbacks, and token lengths."
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="models/ettin-encoder-17m",
        help="Path to fast tokenizer directory (default: models/ettin-encoder-17m)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional max emails to check per class"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=(
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 4
        ),
        help="Number of parallel worker processes (default: available affinity cores)",
    )
    parser.add_argument(
        "--already-normalized",
        action="store_true",
        help="Skip normalize_email() for pre-flattened inputs",
    )
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, f"Expected fast tokenizer for {args.tokenizer}"
    ham_dirs = args.ham or ["./maildir/ham"]
    spam_dirs = args.spam or ["./maildir/spam"]
    ham_items = [
        item for d in ham_dirs for item in index_maildir(d, 0, seen_inodes=seen_inodes)
    ]
    spam_items = [
        item for d in spam_dirs for item in index_maildir(d, 1, seen_inodes=seen_inodes)
    ]
    if args.limit is not None:
        ham_items = ham_items[: args.limit]
        spam_items = spam_items[: args.limit]
    print(
        f"Indexed HAM={len(ham_items)}, SPAM={len(spam_items)} emails...",
        file=sys.stderr,
        flush=True,
    )
    t0 = time.monotonic()
    ham_stats, spam_stats = audit_interleaved(
        ham_items,
        spam_items,
        tokenizer,
        workers=args.workers,
        already_normalized=args.already_normalized,
    )
    elapsed = time.monotonic() - t0
    nh, ns = (ham_stats["total"], spam_stats["total"])
    print(f"=== Normalization Corpus Audit ({nh + ns} emails in {elapsed:.1f}s) ===")
    print(
        f"{'Metric':<28} {'HAM (n=' + str(nh) + ')':>18} {'SPAM (n=' + str(ns) + ')':>18}"
    )
    print("-" * 66)
    for key, label in (
        ("errors", "Exceptions"),
        ("empty_body", "Empty / header-only body"),
        ("missing_mid", "<no-message-id>"),
        ("has_x_wire", "Has X-Wire-* header"),
    ):
        print(
            f"{label:<28} {_pct(ham_stats[key], nh):>18} {_pct(spam_stats[key], ns):>18}"
        )
    print("\n=== Generated Features (Byte-Level Signals) ===")
    all_flags = list(TIER1_SIGNAL_ORDER) + sorted(
        (set(ham_stats["signals"]) | set(spam_stats["signals"]))
        - set(TIER1_SIGNAL_ORDER)
    )
    for flag in all_flags:
        print(
            f"{flag:<28} {_pct(ham_stats['signals'][flag], nh):>18} {_pct(spam_stats['signals'][flag], ns):>18}"
        )
    print("\n=== HTML & Attachment Markers ===")
    for m in ("[img-pixel]", "[button:", "[input:", "[data-uri-link:"):
        print(
            f"{m:<28} {_pct(ham_stats['markers'][m], nh):>18} {_pct(spam_stats['markers'][m], ns):>18}"
        )
    print("\n=== Decoded-Charset Fallbacks ===")
    all_cs = sorted(set(ham_stats["charsets"]) | set(spam_stats["charsets"]))
    for cs in all_cs:
        print(
            f"{cs:<28} {_pct(ham_stats['charsets'][cs], nh):>18} {_pct(spam_stats['charsets'][cs], ns):>18}"
        )
    print("\n=== Token Length Quantiles & One-Sided Sigma Tails (Untruncated) ===")
    ht = _sigma_quantiles(ham_stats["tok_lens"])
    st = _sigma_quantiles(spam_stats["tok_lens"])
    print(
        f"HAM  tokens: min={ht['min']} p50={ht['p50']} 1s={ht['1s']} 2s={ht['2s']} 3s={ht['3s']} 4s={ht['4s']} 5s={ht['5s']} max={ht['max']}"
    )
    print(
        f"SPAM tokens: min={st['min']} p50={st['p50']} 1s={st['1s']} 2s={st['2s']} 3s={st['3s']} 4s={st['4s']} 5s={st['5s']} max={st['max']}"
    )
    for cap in (512, 1024, 2048, 4096, 8192):
        h_over = sum(1 for x in ham_stats["tok_lens"] if x > cap)
        s_over = sum(1 for x in spam_stats["tok_lens"] if x > cap)
        print(
            f"  > {cap:4d} tokens          {_pct(h_over, nh):>18} {_pct(s_over, ns):>18}"
        )
    print("\n=== Normalized Character Length One-Sided Sigma Tails ===")
    hq = _sigma_quantiles(ham_stats["char_lens"])
    sq = _sigma_quantiles(spam_stats["char_lens"])
    print(
        f"HAM  chars : min={hq['min']} p50={hq['p50']} 1s={hq['1s']} 2s={hq['2s']} 3s={hq['3s']} 4s={hq['4s']} 5s={hq['5s']} max={hq['max']}"
    )
    print(
        f"SPAM chars : min={sq['min']} p50={sq['p50']} 1s={sq['1s']} 2s={sq['2s']} 3s={sq['3s']} 4s={sq['4s']} 5s={sq['5s']} max={sq['max']}"
    )


if __name__ == "__main__":
    main()
