import argparse
import os
import unicodedata

os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer


def find_nfc_unreachable_tokens(tokenizer) -> list[tuple[int, str, str, str]]:
    """Return (token_id, raw_vocab_piece, decoded_text, reason) for tokens unreachable under NFC."""
    special_ids = set(tokenizer.all_special_ids)
    vocab = tokenizer.get_vocab()
    id_to_piece = {tid: piece for piece, tid in vocab.items()}
    unreachable: list[tuple[int, str, str, str]] = []
    for tid in sorted(id_to_piece):
        if tid in special_ids:
            continue
        piece = id_to_piece[tid]
        decoded = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if not decoded or "�" in decoded:
            continue
        nfc_form = unicodedata.normalize("NFC", decoded)
        if nfc_form != decoded:
            unreachable.append((tid, piece, decoded, f"non-NFC (NFC={nfc_form!r})"))
        elif any(unicodedata.combining(ch) != 0 for ch in decoded):
            unreachable.append((tid, piece, decoded, "standalone-combining-mark"))
    return unreachable


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List tokens in a saved tokenizer that are NFKD/non-NFC and unreachable when NFC normalizer is active."
    )
    parser.add_argument(
        "model_dir",
        type=str,
        help="Path to tokenizer / model directory (e.g. ./models/email-bpe-64k)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Max unreachable tokens to print (default: 100, 0 for all)",
    )
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, use_fast=True
    )
    hits = find_nfc_unreachable_tokens(tok)
    print(
        f"Tokenizer: {args.model_dir} | total_vocab={len(tok)} | nfc_unreachable={len(hits)}"
    )
    shown = hits if args.limit <= 0 else hits[: args.limit]
    for tid, piece, decoded, reason in shown:
        codepoints = " ".join(f"U+{ord(c):04X}" for c in decoded)
        print(
            f"  id={tid:<6d} piece={piece!r:<20} text={decoded!r:<16} [{codepoints}] -> {reason}"
        )


if __name__ == "__main__":
    main()
