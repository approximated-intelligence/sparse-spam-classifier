import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedModel

from email_normalization import load_maildir, normalize_email, read_normalized_email
from model_definition import BagOfTokensSpamModel


def _quadrant_tag(ham_logit: float, spam_logit: float) -> str:
    if ham_logit >= 0 and spam_logit >= 0:
        return "Q1:Conflict(+h,+s)"
    if ham_logit < 0 and spam_logit >= 0:
        return "Q2:PureSpam(-h,+s)"
    if ham_logit < 0 and spam_logit < 0:
        return "Q3:LowSignal(-h,-s)"
    return "Q4:PureHam(+h,-s)"


def inspect_top_vocab(model: PreTrainedModel, tokenizer, top_n: int = 25) -> None:
    w = model.spam_head.weight.detach().float().cpu()
    diff = w[1] - w[0]
    evid = w[1] + w[0]
    valid = getattr(
        model, "valid_token_mask", torch.ones(w.shape[1], dtype=torch.bool)
    ).cpu()
    ids = [i for i in range(w.shape[1]) if bool(valid[i])]
    print(f"\n=== Top {top_n} Global SPAM Tokens (w_spam - w_ham) ===", flush=True)
    for tid in sorted(ids, key=lambda i: float(diff[i]), reverse=True)[:top_n]:
        print(
            f"  {tokenizer.decode([tid])!r:<28} id={tid:<6d} verdict={float(diff[tid]):+6.3f} evidence={float(evid[tid]):+6.3f}",
            flush=True,
        )
    print(f"\n=== Top {top_n} Global HAM Tokens (w_spam - w_ham) ===", flush=True)
    for tid in sorted(ids, key=lambda i: float(diff[i]))[:top_n]:
        print(
            f"  {tokenizer.decode([tid])!r:<28} id={tid:<6d} verdict={float(diff[tid]):+6.3f} evidence={float(evid[tid]):+6.3f}",
            flush=True,
        )
    print(
        f"\n=== Top {top_n} High-Evidence Shared Tokens (w_spam + w_ham) ===",
        flush=True,
    )
    for tid in sorted(ids, key=lambda i: float(evid[i]), reverse=True)[:top_n]:
        print(
            f"  {tokenizer.decode([tid])!r:<28} id={tid:<6d} verdict={float(diff[tid]):+6.3f} evidence={float(evid[tid]):+6.3f}",
            flush=True,
        )


def score_texts(
    model: PreTrainedModel,
    tokenizer,
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 2048,
    pad_to: int = 64,
) -> tuple[np.ndarray, torch.Tensor]:
    device = next(model.parameters()).device
    all_probs = []
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding="longest",
            truncation=True,
            max_length=max_length,
            pad_to_multiple_of=pad_to,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
            all_probs.append(out["spam_probs"].float().cpu().numpy())
            all_embs.append(out["embeddings"].float().cpu())
    return (np.concatenate(all_probs, axis=0), torch.cat(all_embs, axis=0))


def explain_email(
    model: PreTrainedModel, tokenizer, emb: torch.Tensor, top_k: int = 10
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float, float]]]:
    """
    Compute each active token's contribution to (spam_logit - ham_logit).
    Positive = pushes toward SPAM; negative = pushes toward HAM.
    """
    w = model.spam_head.weight.detach().float().cpu()
    diff_weights = w[1] - w[0]
    nonzero_ids = torch.nonzero(emb > 0.0, as_tuple=True)[0].tolist()
    contribs = []
    for tid in nonzero_ids:
        act = float(emb[tid])
        delta = act * float(diff_weights[tid])
        tok = tokenizer.decode([tid])
        contribs.append((tok, delta, act))
    spam_drivers = sorted(
        [c for c in contribs if c[1] > 0], key=lambda x: x[1], reverse=True
    )[:top_k]
    ham_drivers = sorted([c for c in contribs if c[1] < 0], key=lambda x: x[1])[:top_k]
    return (spam_drivers, ham_drivers)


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


def evaluate_maildir(
    model: PreTrainedModel,
    tokenizer,
    ham_dirs: list[str],
    spam_dirs: list[str],
    threshold: float = 0.5,
    batch_size: int = 32,
    top_errors: int = 10,
    top_k_tokens: int = 8,
    already_normalized: bool = False,
) -> None:
    seen_inodes: set[tuple[int, int]] = set()
    records = []
    load_errors = []
    for d in ham_dirs:
        recs, errs = load_maildir(
            d, 0, already_normalized=already_normalized, seen_inodes=seen_inodes
        )
        records.extend(recs)
        load_errors.extend(errs)
    for d in spam_dirs:
        recs, errs = load_maildir(
            d, 1, already_normalized=already_normalized, seen_inodes=seen_inodes
        )
        records.extend(recs)
        load_errors.extend(errs)
    if not records:
        print("No emails found in Maildir directories.", flush=True)
        return
    texts = [r["text"] for r in records]
    y_true = np.array([int(r["label"]) for r in records], dtype=np.int64)
    probs, embs = score_texts(model, tokenizer, texts, batch_size=batch_size)
    p_spam = probs[:, 1]
    y_pred = (p_spam >= threshold).astype(np.int64)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    auc = compute_roc_auc(y_true, p_spam)
    print(
        f"\n=== Evaluation Summary (threshold={threshold:.2f}, n={len(y_true)}) ===",
        flush=True,
    )
    print(f"Accuracy : {acc:.4f}", flush=True)
    print(f"Precision: {prec:.4f}", flush=True)
    print(f"Recall   : {rec:.4f}", flush=True)
    print(f"F1 Score : {f1:.4f}", flush=True)
    print(f"ROC-AUC  : {auc:.4f}", flush=True)
    print("\nConfusion Matrix:", flush=True)
    print(f"               Pred HAM    Pred SPAM", flush=True)
    print(f"  Actual HAM   {tn:8d}    {fp:9d}", flush=True)
    print(f"  Actual SPAM  {fn:8d}    {tp:9d}", flush=True)
    errors = []
    for idx, (rec_item, yt, yp, ps) in enumerate(zip(records, y_true, y_pred, p_spam)):
        if yt != yp:
            conf = ps if yp == 1 else 1.0 - ps
            errors.append((conf, idx, rec_item, yt, yp, ps))
    errors.sort(reverse=True)
    if errors and top_errors > 0:
        print(
            f"\n=== Top {min(top_errors, len(errors))} Highest-Confidence Errors ===",
            flush=True,
        )
        for conf, idx, rec_item, yt, yp, ps in errors[:top_errors]:
            kind = (
                "FALSE POSITIVE (Ham -> Spam)"
                if yp == 1
                else "FALSE NEGATIVE (Spam -> Ham)"
            )
            spam_toks, ham_toks = explain_email(
                model, tokenizer, embs[idx], top_k=top_k_tokens
            )
            spam_str = ", ".join((f"{t!r}:{d:+.2f}" for t, d, _ in spam_toks)) or "none"
            ham_str = ", ".join((f"{t!r}:{d:+.2f}" for t, d, _ in ham_toks)) or "none"
            print(f"\n[{kind}] p_spam={ps:.4f} (p_ham={1 - ps:.4f})", flush=True)
            print(f"  Path: {rec_item['path']}", flush=True)
            print(f"  MID : {rec_item['mid']}", flush=True)
            print(f"  +Spam tokens: {spam_str}", flush=True)
            print(f"  +Ham  tokens: {ham_str}", flush=True)


def inspect_files(
    model: PreTrainedModel,
    tokenizer,
    file_paths: list[str],
    threshold: float = 0.5,
    top_k_tokens: int = 10,
    already_normalized: bool = False,
) -> None:
    texts = []
    mids = []
    for p in file_paths:
        mid, text = (read_normalized_email if already_normalized else normalize_email)(
            Path(p).read_bytes()
        )
        mids.append(mid)
        texts.append(text)
    probs, embs = score_texts(model, tokenizer, texts, batch_size=len(texts))
    print("\n=== Single Email Predictions ===", flush=True)
    for path, mid, prob, emb in zip(file_paths, mids, probs, embs):
        p_ham, p_spam = (float(prob[0]), float(prob[1]))
        label = "SPAM" if p_spam >= threshold else "HAM"
        spam_toks, ham_toks = explain_email(model, tokenizer, emb, top_k=top_k_tokens)
        spam_str = (
            ", ".join((f"{t!r}:{d:+.2f} (w={a:.2f})" for t, d, a in spam_toks))
            or "none"
        )
        ham_str = (
            ", ".join((f"{t!r}:{d:+.2f} (w={a:.2f})" for t, d, a in ham_toks)) or "none"
        )
        print(f"\nFile: {path} ({mid})", flush=True)
        print(
            f"  Prediction  : {label} (p_ham={p_ham:.2%}, p_spam={p_spam:.2%})",
            flush=True,
        )
        print(f"  +Spam tokens: {spam_str}", flush=True)
        print(f"  +Ham  tokens: {ham_str}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate spam classifier metrics and inspect token-level confidence drivers."
    )
    parser.add_argument(
        "--model",
        "--base-model",
        dest="checkpoint",
        type=str,
        required=True,
        help="Path to saved spam checkpoint directory",
    )
    parser.add_argument(
        "--tokenizer", type=str, default=None, help="Path to tokenizer directory"
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument(
        "--file",
        type=str,
        action="append",
        help="Individual raw email file to score and explain (can pass multiple times)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Spam probability threshold"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for Maildir eval"
    )
    parser.add_argument(
        "--top-errors", type=int, default=10, help="Number of top errors to display"
    )
    parser.add_argument(
        "--top-tokens", type=int, default=8, help="Top contributing tokens per side"
    )
    parser.add_argument(
        "--top-vocab",
        type=int,
        default=0,
        help="Print top N global spam/ham/shared tokens",
    )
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
    model = AutoModel.from_pretrained(args.checkpoint, local_files_only=True).to(device)
    assert isinstance(model, BagOfTokensSpamModel) or hasattr(model, "spam_head")
    model.eval()
    if args.top_vocab > 0:
        inspect_top_vocab(model, tokenizer, top_n=args.top_vocab)
    if args.file:
        inspect_files(
            model=model,
            tokenizer=tokenizer,
            file_paths=args.file,
            threshold=args.threshold,
            top_k_tokens=args.top_tokens,
            already_normalized=args.already_normalized,
        )
    if args.ham and args.spam:
        evaluate_maildir(
            model=model,
            tokenizer=tokenizer,
            ham_dirs=args.ham,
            spam_dirs=args.spam,
            threshold=args.threshold,
            batch_size=args.batch_size,
            top_errors=args.top_errors,
            top_k_tokens=args.top_tokens,
            already_normalized=args.already_normalized,
        )
    elif not args.file and args.top_vocab <= 0:
        parser.error("Provide --ham/--spam, --file, or --top-vocab N.")


if __name__ == "__main__":
    main()
