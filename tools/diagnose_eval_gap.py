import argparse
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from email_normalization import normalize_email, sample_balanced_dirs
from model_definition import BagOfTokensSpamModel


def _eval_slice(
    model, tok, ham_dirs, spam_dirs, offset: int, limit: int, max_length: int
) -> tuple[float, float, float]:
    device = next(model.parameters()).device
    items = sample_balanced_dirs(ham_dirs, spam_dirs, limit, seed=42, offset=offset)
    texts = [normalize_email(Path(x["path"]).read_bytes())[1] for x in items]
    y_true = np.array([int(x["label"]) for x in items], dtype=np.int64)
    raw_ids = tok(texts, truncation=True, max_length=max_length, padding=False)[
        "input_ids"
    ]
    p_spam = np.zeros(len(items), dtype=np.float32)
    for start in range(0, len(items), 64):
        enc = tok.pad(
            {"input_ids": raw_ids[start : start + 64]},
            padding="longest",
            pad_to_multiple_of=64,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            probs = model(**enc)["spam_probs"][:, 1].float().cpu().numpy()
        p_spam[start : start + len(probs)] = probs
    y_pred = (p_spam >= 0.5).astype(np.int64)
    acc = float((y_pred == y_true).mean())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    fpr = fp / max(fp + tn, 1)
    rec = tp / max(tp + fn, 1)
    return (acc, fpr, rec)


def _check_equivalence(model, tok, items: list[dict], max_length: int) -> float:
    device = next(model.parameters()).device
    texts = [normalize_email(Path(x["path"]).read_bytes())[1] for x in items]
    enc = tok(
        texts,
        truncation=True,
        max_length=max_length,
        padding="longest",
        pad_to_multiple_of=64,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        out_model = model(**enc)["spam_logits"].float().cpu()
    special_ids = np.array(
        getattr(model.config, "invalid_token_ids", []), dtype=np.int64
    )
    mode = getattr(model.config, "sparse_mode", "binary")
    embs = torch.zeros((len(texts), model.config.vocab_size), dtype=torch.float32)
    raw_ids = tok(texts, truncation=True, max_length=max_length, padding=False)[
        "input_ids"
    ]
    for i, ids in enumerate(raw_ids):
        arr = np.asarray(ids, dtype=np.int64)
        if len(special_ids) > 0 and len(arr) > 0:
            arr = arr[~np.isin(arr, special_ids)]
        if len(arr) > 0:
            uids, cnts = np.unique(arr, return_counts=True)
            match mode:
                case "binary":
                    vals = np.ones(len(uids), dtype=np.float32)
                case "count":
                    vals = cnts.astype(np.float32)
                case "log1p":
                    vals = np.log1p(cnts).astype(np.float32)
                case "softlog":
                    lg = np.log1p(cnts)
                    vals = (lg / (1.0 + lg)).astype(np.float32)
                case _:
                    raise ValueError(f"Unsupported sparse_mode: {mode!r}")
            embs[i, torch.from_numpy(uids)] = torch.from_numpy(vals)
    with torch.inference_mode():
        out_stdin = model.spam_head(embs.to(device)).float().cpu()
    return float((out_model - out_stdin).abs().max().item())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose train-time vs standalone eval metric discrepancy."
    )
    parser.add_argument(
        "--model", required=True, help="Path to saved checkpoint directory"
    )
    parser.add_argument(
        "--ham",
        action="append",
        required=True,
        help="Ham Maildir directory (repeatable)",
    )
    parser.add_argument(
        "--spam",
        action="append",
        required=True,
        help="Spam Maildir directory (repeatable)",
    )
    parser.add_argument(
        "--limit", type=int, default=1000, help="Emails per slice check (default: 1000)"
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    model = (
        AutoModel.from_pretrained(args.model, local_files_only=True).to(device).eval()
    )
    assert isinstance(model, BagOfTokensSpamModel) or hasattr(model, "spam_head")
    print(
        f"Loaded {model.config.model_type} (sparse_mode={getattr(model.config, 'sparse_mode', 'learned')}) on {device}"
    )
    if hasattr(model.config, "sparse_mode"):
        sample_items = sample_balanced_dirs(
            args.ham, args.spam, min(64, args.limit), seed=42, offset=220000
        )
        max_diff = _check_equivalence(model, tok, sample_items, max_length=2048)
        print(
            f"Forward-pass equivalence (BagOfTokensSpamModel vs encode_sparse_stdout): max_abs_diff = {max_diff:.6e}"
        )
    print(f"\nSlice & Max-Length Matrix (n={args.limit} per check):")
    for label, offset in (
        ("In-sample (offset=0)", 0),
        ("Held-out (offset=220000)", 220000),
    ):
        for max_len in (2048, 512):
            acc, fpr, rec = _eval_slice(
                model,
                tok,
                args.ham,
                args.spam,
                offset=offset,
                limit=args.limit,
                max_length=max_len,
            )
            print(
                f"  {label:<26} max_length={max_len:<4} -> acc={acc:.4f}  fpr={fpr * 100:5.2f}%  rec={rec * 100:5.2f}%"
            )


if __name__ == "__main__":
    main()
