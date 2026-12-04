import argparse
import hashlib
import math
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from email_normalization import (
    TIER1_SIGNAL_ORDER,
    iter_maildir_paths,
    normalize_email,
    read_normalized_email,
)
from model_definition import (
    BagOfTokensSpamConfig,
    BagOfTokensSpamModel,
    collect_invalid_token_ids,
)

SPECIAL_TOKENS = [
    "[PAD]",
    "[img-pixel]",
    "[data-uri-base64]",
    "[base64-blob]",
    "[SEP-LINE]",
    *TIER1_SIGNAL_ORDER,
]
BPE_DROP_PREFIXES = (
    "message-id:",
    "in-reply-to:",
    "references:",
    "x-wire-",
    "content-transfer-encoding:",
    "content-type: text/plain; charset=utf-8",
    "size-bucket:",
)
MIME_PART_IDX_RE = re.compile("^\\d+(?:\\.\\d+)*$")
SEP_RUN_RE = re.compile("\\[SEP:[^\\]]+\\]")


def prepare_text_for_bpe(text: str) -> str:
    """Filter repetitive MIME/ID boilerplate so BPE merges learn real words and spam phrasing."""
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith(BPE_DROP_PREFIXES) or MIME_PART_IDX_RE.match(stripped):
            continue
        kept.append(SEP_RUN_RE.sub("[SEP-LINE]", line))
    return "\n".join(kept)


ANY_DATA_URI_B64_RE = re.compile("data:[\\w.+/-]+;base64,[\\w+/=\\s-]{32,}", re.A)
B64_BLOCK_RE = re.compile(
    "(?:(?<![\\w+/=-])(?:[\\w+/-]{60,80}\\r?\\n){2,}[\\w+/-]{4,}={0,2}(?![\\w+/=-])|(?<![\\w+/=-])[\\w+/-]{64,}={0,2}(?![\\w+/=-]))",
    re.A,
)
NORMALIZER_CHOICES = ("none", "nfc", "nfkc", "nfd", "nfkd")


def _build_normalizer(name: str):
    match name.lower():
        case "none":
            return None
        case "nfc":
            return normalizers.NFC()
        case "nfkc":
            return normalizers.NFKC()
        case "nfd":
            return normalizers.NFD()
        case "nfkd":
            return normalizers.NFKD()
        case _:
            raise ValueError(f"Unsupported normalizer: {name!r}")


def _looks_like_base64(blob: str) -> bool:
    """Verify high-entropy mixed-case/digit base64 (standard or URL-safe) rather than prose, hex, or separators."""
    compact = "".join(blob.split())
    if len(compact) < 64 or len(compact) % 4 != 0:
        return False
    body = compact.rstrip("=")
    if len(compact) - len(body) > 2 or not body:
        return False
    has_upper = any("A" <= ch <= "Z" for ch in body)
    has_lower = any("a" <= ch <= "z" for ch in body)
    has_digit = any("0" <= ch <= "9" for ch in body)
    if not (has_upper and has_lower and has_digit):
        return False
    counts = Counter(body)
    n = len(body)
    entropy = -sum(c / n * math.log2(c / n) for c in counts.values())
    return entropy >= 4.5


def _strip_base64_blobs(text: str) -> str:
    """Replace inline data-URI base64 and high-entropy base64 blocks with placeholders."""
    text = ANY_DATA_URI_B64_RE.sub("[data-uri-base64]", text)
    return B64_BLOCK_RE.sub(
        lambda m: "[base64-blob]" if _looks_like_base64(m.group(0)) else m.group(0),
        text,
    )


def _collect_corpus_files(roots: list[str]) -> list[dict]:
    """Recursively collect unique regular files under Maildir or nested corpus directories, skipping hardlinks."""
    seen_inodes: set[tuple[int, int]] = set()
    return [
        {"path": p, "label": 0}
        for root in roots
        for p in iter_maildir_paths(root, seen_inodes=seen_inodes)
    ]


def iter_dedup_corpus_texts(
    items: list[dict],
    already_normalized: bool = False,
    strip_base64: bool = True,
    progress_every: int = 5000,
):
    """Stream unique corpus texts once (1 epoch), deduplicating by raw/normalized SHA-256."""
    reader = read_normalized_email if already_normalized else normalize_email
    seen_raw_digests: set[bytes] = set()
    seen_norm_digests: set[bytes] = set()
    unique_cnt = 0
    raw_dup_cnt = 0
    norm_dup_cnt = 0
    for idx, item in enumerate(items, start=1):
        try:
            raw = Path(item["path"]).read_bytes()
            raw_digest = hashlib.sha256(raw).digest()
            if raw_digest in seen_raw_digests:
                raw_dup_cnt += 1
                continue
            seen_raw_digests.add(raw_digest)
            _, text = reader(raw)
            if not text:
                continue
            norm_digest = hashlib.sha256(text.encode("utf-8")).digest()
            if norm_digest in seen_norm_digests:
                norm_dup_cnt += 1
                continue
            seen_norm_digests.add(norm_digest)
            cleaned = _strip_base64_blobs(text) if strip_base64 else text
            if cleaned:
                unique_cnt += 1
                yield prepare_text_for_bpe(cleaned)
        except Exception as exc:
            print(
                f"SKIP_ERROR::{type(exc).__name__}: {exc} ({item['path']})",
                file=sys.stderr,
                flush=True,
            )
        if progress_every > 0 and idx % progress_every == 0:
            print(
                f"Scanned {idx}/{len(items)} files | unique={unique_cnt} raw_dup={raw_dup_cnt} norm_dup={norm_dup_cnt}...",
                file=sys.stderr,
                flush=True,
            )
    print(
        f"Finished 1-epoch BPE pass: scanned={len(items)} unique={unique_cnt} raw_dups={raw_dup_cnt} norm_dups={norm_dup_cnt}",
        file=sys.stderr,
        flush=True,
    )


def _print_vocab_stats(tokenizer, check_nfc: bool) -> None:
    """Report learned vocabulary size, token character lengths, longest tokens, and NFC-unreachable tokens."""
    special_ids = set(tokenizer.all_special_ids)
    vocab = tokenizer.get_vocab()
    id_to_piece = {tid: piece for piece, tid in vocab.items()}
    char_lens: list[int] = []
    longest: list[tuple[int, int, str]] = []
    unreachable: list[tuple[int, str, str]] = []
    for tid in sorted(id_to_piece):
        if tid in special_ids:
            continue
        decoded = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if not decoded or "�" in decoded:
            continue
        clen = len(decoded)
        char_lens.append(clen)
        longest.append((clen, tid, decoded))
        if check_nfc:
            nfc_form = unicodedata.normalize("NFC", decoded)
            if nfc_form != decoded or any(
                unicodedata.combining(ch) != 0 for ch in decoded
            ):
                unreachable.append((tid, decoded, nfc_form))
    if not char_lens:
        return
    s_lens = sorted(char_lens)
    n = len(s_lens)
    p50 = s_lens[n // 2]
    p90 = s_lens[min(n - 1, int(n * 0.9))]
    p99 = s_lens[min(n - 1, int(n * 0.99))]
    print(
        f"=== Vocab Stats (total={len(tokenizer)}, non_special={n}, nfc_unreachable={len(unreachable)}) ===",
        flush=True,
    )
    print(
        f"Token char lengths: min={s_lens[0]} p50={p50} p90={p90} p99={p99} max={s_lens[-1]}",
        flush=True,
    )
    top_long = sorted(longest, key=lambda r: (r[0], -r[1]), reverse=True)[:15]
    print(
        "Longest tokens: "
        + ", ".join((f"{t!r}(len={l},id={i})" for l, i, t in top_long)),
        flush=True,
    )
    first_merges = [
        (tid, tokenizer.decode([tid], clean_up_tokenization_spaces=False))
        for tid in sorted(id_to_piece)
        if tid >= len(special_ids) + 256
    ][:15]
    if first_merges:
        print(
            "Earliest merges: "
            + ", ".join((f"{t!r}(id={i})" for i, t in first_merges)),
            flush=True,
        )
    if unreachable:
        print(
            f"WARNING: {len(unreachable)} NFC-unreachable tokens detected:", flush=True
        )
        for tid, dec, nfc_f in unreachable[:20]:
            print(f"  id={tid} text={dec!r} -> NFC={nfc_f!r}", flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(
        description="Train a 1-epoch ByteLevel BPE tokenizer on deduplicated email corpora and emit an initialized BagOfTokensSpamModel directory."
    )
    parser.add_argument(
        "--corpus",
        type=str,
        action="append",
        required=False,
        help="Corpus directory (Maildir or flat directory of emails; repeatable)",
    )
    parser.add_argument(
        "positional_corpus",
        nargs="*",
        help="Optional positional corpus directories or files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/custom-bpe-64k",
        help="Directory to write tokenizer files + empty BagOfTokensSpamModel (default: ./models/custom-bpe-64k)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=65535,
        help="Max BPE vocabulary size, must be <= 65535 for uint16 sparse encoding (default: 65535)",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=30,
        help="Minimum pair frequency for BPE merges (default: 30)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=24,
        help="Maximum character length of a single learned BPE token (default: 16)",
    )
    parser.add_argument(
        "--normalizer",
        type=str,
        choices=NORMALIZER_CHOICES,
        default="nfkc",
        help="Unicode normalization applied before ByteLevel BPE: none, nfc, nfkc, nfd, nfkd (default: nfkc)",
    )
    parser.add_argument(
        "--keep-normalizer",
        action="store_true",
        help="Keep the training Unicode normalizer in saved tokenizer.json instead of resetting to NFC at inference time",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max candidate files to sample from --corpus before deduplication (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --limit is set (default: 42)",
    )
    parser.add_argument(
        "--sparse-mode",
        type=str,
        choices=("binary", "count", "log1p", "softlog"),
        default="binary",
        help="Default sparse_mode stored in the emitted model config (default: binary)",
    )
    parser.add_argument(
        "--already-normalized",
        action="store_true",
        help="Skip normalize_email() for pre-flattened inputs",
    )
    parser.add_argument(
        "--no-strip-base64",
        dest="strip_base64",
        action="store_false",
        default=True,
        help="Disable stripping high-entropy base64 blobs before BPE training (enabled by default)",
    )
    args = parser.parse_args()
    if not len(SPECIAL_TOKENS) <= args.vocab_size <= 65535:
        parser.error("--vocab-size must be between 5 and 65535 (uint16 SPSF limit)")
    corpus_roots = list(args.corpus or []) + list(args.positional_corpus or [])
    if not corpus_roots:
        parser.error("Provide at least one corpus path or --corpus directory")
    items: list[dict] = _collect_corpus_files(corpus_roots)
    if not items:
        raise RuntimeError("No emails found in the specified --corpus directories.")
    if args.limit is not None and args.limit < len(items):
        rng = random.Random(args.seed)
        rng.shuffle(items)
        items = items[: args.limit]
    print(
        f"Training 1-epoch ByteLevel BPE (vocab_size={args.vocab_size}, min_frequency={args.min_frequency}) on up to {len(items)} files (already_normalized={args.already_normalized})...",
        file=sys.stderr,
        flush=True,
    )
    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    _norm = _build_normalizer(args.normalizer)
    if _norm is not None:
        backend.normalizer = _norm
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
        max_token_length=args.max_chars,
    )
    backend.train_from_iterator(
        iter_dedup_corpus_texts(
            items,
            already_normalized=args.already_normalized,
            strip_base64=args.strip_base64,
        ),
        trainer=trainer,
    )
    if not args.keep_normalizer:
        backend.normalizer = None if args.normalizer == "none" else normalizers.NFC()
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", clean_up_tokenization_spaces=False
    )
    actual_vocab_size = len(hf_tokenizer)
    assert actual_vocab_size <= 65535, (
        f"Vocab size {actual_vocab_size} exceeds uint16 limit"
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tokenizer.save_pretrained(out_dir)
    cfg = BagOfTokensSpamConfig(
        vocab_size=actual_vocab_size,
        sparse_mode=args.sparse_mode,
        invalid_token_ids=collect_invalid_token_ids(hf_tokenizer, None),
        spam_bias=True,
    )
    empty_model = BagOfTokensSpamModel(cfg)
    empty_model.save_pretrained(out_dir)
    _chk_cfg = AutoConfig.from_pretrained(out_dir, local_files_only=True)
    _chk_tok = AutoTokenizer.from_pretrained(
        out_dir, local_files_only=True, use_fast=True
    )
    _chk_mdl = AutoModel.from_pretrained(out_dir, local_files_only=True)
    assert int(_chk_cfg.vocab_size) == actual_vocab_size == len(_chk_tok)
    _print_vocab_stats(
        hf_tokenizer, check_nfc=not args.keep_normalizer and args.normalizer != "none"
    )
    assert int(_chk_mdl.spam_head.in_features) == actual_vocab_size
    print(
        f"Saved custom BPE tokenizer + empty BagOfTokensSpamModel (vocab_size={actual_vocab_size}) to {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
