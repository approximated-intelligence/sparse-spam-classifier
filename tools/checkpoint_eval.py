import argparse
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedModel

from email_normalization import (
    normalize_email,
    read_normalized_email,
    sample_balanced_dirs,
)
from model_definition import BagOfTokensSpamModel


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def score_items(
    model: PreTrainedModel,
    tokenizer,
    items: list[dict],
    batch_size: int = 32,
    macro_batch_size: int = 256,
    max_length: int = 2048,
    pad_to: int = 64,
    already_normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    device = next(model.parameters()).device
    n_total = len(items)
    p_spam_all = np.zeros(n_total, dtype=np.float32)
    margins_all = np.zeros(n_total, dtype=np.float32)
    mids_all = ["<pending>"] * n_total
    t0 = time.monotonic()
    t_last = t0
    window_size = max(batch_size, macro_batch_size)
    for w_start in range(0, n_total, window_size):
        window = items[w_start : w_start + window_size]
        texts: list[str] = []
        for off, item in enumerate(window):
            try:
                mid, text = (
                    read_normalized_email if already_normalized else normalize_email
                )(Path(item["path"]).read_bytes())
            except Exception as exc:
                print(
                    f"EXCEPTION_TODO::{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                mid, text = ("<error>", "")
            mids_all[w_start + off] = mid
            texts.append(text)
        raw_ids = tokenizer(
            texts, truncation=True, max_length=max_length, padding=False
        )["input_ids"]
        sorted_sub = sorted(zip(range(len(window)), raw_ids), key=lambda r: len(r[1]))
        for b_start in range(0, len(sorted_sub), batch_size):
            sub = sorted_sub[b_start : b_start + batch_size]
            enc = tokenizer.pad(
                {"input_ids": [r[1] for r in sub]},
                padding="longest",
                pad_to_multiple_of=pad_to,
                return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                out = model(**enc)
                probs = out["spam_probs"].select(dim=-1, index=1).float().cpu().numpy()
                sp_logits = out["spam_logits"].float().cpu()
                batch_margins = (
                    sp_logits.select(dim=-1, index=1)
                    - sp_logits.select(dim=-1, index=0)
                ).numpy()
            for (orig_off, _), prob, margin in zip(sub, probs, batch_margins):
                p_spam_all[w_start + orig_off] = float(prob)
                margins_all[w_start + orig_off] = float(margin)
        done = w_start + len(window)
        now = time.monotonic()
        if now - t_last >= 10.0 or done == n_total:
            rate = done / max(now - t0, 1e-06)
            print(
                f"Evaluated {done}/{n_total} ({100.0 * done / max(n_total, 1):.1f}%) | {rate:.1f} emails/s | ETA {(n_total - done) / max(rate, 1e-06):.0f}s",
                file=sys.stderr,
                flush=True,
            )
            t_last = now
    return (p_spam_all, margins_all, mids_all)


def print_metrics_at_threshold(
    y_true: np.ndarray, p_spam: np.ndarray, threshold: float
) -> None:
    y_pred = (p_spam >= threshold).astype(np.int64)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    fpr = fp / (fp + tn) if fp + tn > 0 else 0.0
    print(
        f"thresh={threshold:5.2f} | acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} fpr={fpr:.4f} | TP={tp} FP={fp} TN={tn} FN={fn}",
        flush=True,
    )


def _recall_at_fpr(
    y_true: np.ndarray, margins: np.ndarray, max_fpr: float
) -> tuple[float, int, int, float]:
    ham = np.sort(margins[y_true == 0])
    spam = margins[y_true == 1]
    max_fp = int(np.floor(max_fpr * len(ham)))
    if max_fp >= len(ham):
        th = float("-inf")
    elif max_fp <= 0:
        th = float(np.nextafter(ham[-1], np.inf))
    else:
        th = float(np.nextafter(ham[len(ham) - 1 - max_fp], np.inf))
    tp = int((spam >= th).sum())
    fp = int((ham >= th).sum())
    return (tp / max(len(spam), 1), tp, fp, th)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained spam checkpoint on a disjoint --offset / --limit Maildir split."
    )
    parser.add_argument(
        "--model",
        "--base-model",
        dest="checkpoint",
        type=str,
        required=True,
        help="Path to saved spam checkpoint (e.g. ./checkpoints-spam/checkpoint-980)",
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument(
        "--offset",
        type=int,
        default=100000,
        help="Skip the first N balanced records (default: 100000)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20000,
        help="Number of balanced evaluation records to score (default: 20000)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--macro-batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-errors", type=int, default=15)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument(
        "--already-normalized",
        action="store_true",
        help="Skip normalize_email() for pre-flattened inputs",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or args.checkpoint, local_files_only=True, use_fast=True
    )
    assert tokenizer.is_fast, f"Expected fast tokenizer for {args.tokenizer}"
    model = AutoModel.from_pretrained(args.checkpoint, local_files_only=True).to(device)
    assert isinstance(model, BagOfTokensSpamModel) or hasattr(model, "spam_head")
    model.eval()
    items = sample_balanced_dirs(
        args.ham or ["./maildir/ham"],
        args.spam or ["./maildir/spam"],
        args.limit,
        seed=args.seed,
        offset=args.offset,
    )
    if not items:
        raise RuntimeError(
            f"No emails returned for offset={args.offset}, limit={args.limit}."
        )
    y_true = np.array([int(x["label"]) for x in items], dtype=np.int64)
    print(
        f"Evaluating {len(items)} emails (offset={args.offset}, ham={int((y_true == 0).sum())}, spam={int((y_true == 1).sum())}, device={device})...",
        flush=True,
    )
    p_spam, margins, mids = score_items(
        model=model,
        tokenizer=tokenizer,
        items=items,
        batch_size=args.batch_size,
        macro_batch_size=args.macro_batch_size,
        max_length=args.max_length,
        already_normalized=args.already_normalized,
    )
    auc = compute_roc_auc(y_true, p_spam)
    print(
        f"\n=== Evaluation Summary (offset={args.offset}, n={len(items)}, ROC-AUC={auc:.5f}) ===",
        flush=True,
    )
    print_metrics_at_threshold(y_true, p_spam, args.threshold)
    print("\n=== Threshold Sweep ===", flush=True)
    for th in (0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        print_metrics_at_threshold(y_true, p_spam, th)
    if args.top_errors > 0:
        y_pred = (p_spam >= args.threshold).astype(np.int64)
        errs = []
        for idx, (item, mid, yt, yp, ps) in enumerate(
            zip(items, mids, y_true, y_pred, p_spam)
        ):
            if yt != yp:
                conf = float(ps) if yp == 1 else float(1.0 - ps)
                errs.append((conf, item, mid, yt, yp, float(ps)))
        errs.sort(key=lambda r: r[0], reverse=True)
        print(
            f"\n=== Top {min(args.top_errors, len(errs))} Highest-Confidence Errors (thresh={args.threshold:.2f}) ===",
            flush=True,
        )
        for _, item, mid, yt, yp, ps in errs[: args.top_errors]:
            kind = "FP (Ham->Spam)" if yp == 1 else "FN (Spam->Ham)"
            print(f"[{kind}] p_spam={ps:.4f} | {item['path']} | {mid}", flush=True)
    from sklearn.metrics import average_precision_score, roc_auc_score

    roc_auc = float(roc_auc_score(y_true, margins))
    pr_auc = float(average_precision_score(y_true, margins))
    print(f"ROC-AUC={roc_auc:.5f} PR-AUC={pr_auc:.5f}", flush=True)
    for target_fpr in (0.01, 0.001, 0.0005, 0.0):
        rec, tp, fp, th_m = _recall_at_fpr(y_true, margins, target_fpr)
        print(
            f"  target_fpr={target_fpr * 100:5.2f}% -> rec={rec * 100:6.2f}% (TP={tp}, FP={fp}, verdict>{th_m:+.2f})",
            flush=True,
        )
    print("\n=== Quadrant Summary (verdict = spam - ham) ===", flush=True)
    for q_lbl, mask in (
        ("Verdict > 0 (SPAM side)", margins > 0),
        ("Verdict <= 0 (HAM side)", margins <= 0),
    ):
        h_c = int((mask & (y_true == 0)).sum())
        s_c = int((mask & (y_true == 1)).sum())
        print(f"  {q_lbl:<26} -> HAM={h_c:5d}  SPAM={s_c:5d}", flush=True)


if __name__ == "__main__":
    main()
