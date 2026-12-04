import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from email.parser import BytesHeaderParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import (
    EMAIL_POLICY,
    _clean_val,
    _safe_header_get,
    index_maildir,
)


def _extract_mid(path: str) -> tuple[str, str]:
    try:
        with open(path, "rb") as fh:
            head_chunks: list[bytes] = []
            for line in fh:
                if line in (b"\n", b"\r\n"):
                    break
                head_chunks.append(line)
        msg = BytesHeaderParser(policy=EMAIL_POLICY).parsebytes(b"".join(head_chunks))
        mid = _clean_val(_safe_header_get(msg, "message-id", "")) or "<no-message-id>"
        return (path, mid)
    except Exception as exc:
        return (path, f"<error:{type(exc).__name__}>")


def _scan_dirs(dirs: list[str], label: int, workers: int) -> dict[str, list[str]]:
    seen_inodes: set[tuple[int, int]] = set()
    items = []
    for d in dirs:
        items.extend(index_maildir(d, label, seen_inodes=seen_inodes))
    paths = [item["path"] for item in items]
    mid_to_paths: dict[str, list[str]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, mid in pool.map(_extract_mid, paths, chunksize=512):
            if mid != "<no-message-id>" and (not mid.startswith("<error:")):
                mid_to_paths[mid].append(path)
    return mid_to_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find Message-IDs present in both --ham and --spam Maildir directories."
    )
    parser.add_argument(
        "--ham",
        type=str,
        action="append",
        required=True,
        help="Ham Maildir directory (repeatable)",
    )
    parser.add_argument(
        "--spam",
        type=str,
        action="append",
        required=True,
        help="Spam Maildir directory (repeatable)",
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="Number of worker processes (default: 8)"
    )
    parser.add_argument(
        "--tsv",
        type=str,
        default=None,
        help="Optional output TSV path (mid, ham_paths, spam_paths)",
    )
    args = parser.parse_args()
    print(
        "Indexing and extracting Message-IDs from HAM directories...",
        file=sys.stderr,
        flush=True,
    )
    ham_mids = _scan_dirs(args.ham, label=0, workers=args.workers)
    print(
        f"  Unique valid HAM Message-IDs : {len(ham_mids)}", file=sys.stderr, flush=True
    )
    print(
        "Indexing and extracting Message-IDs from SPAM directories...",
        file=sys.stderr,
        flush=True,
    )
    spam_mids = _scan_dirs(args.spam, label=1, workers=args.workers)
    print(
        f"  Unique valid SPAM Message-IDs: {len(spam_mids)}",
        file=sys.stderr,
        flush=True,
    )
    overlap = sorted(set(ham_mids).intersection(spam_mids))
    ham_files = sum(len(ham_mids[m]) for m in overlap)
    spam_files = sum(len(spam_mids[m]) for m in overlap)
    print(
        f"\n=== Cross-Label Duplicate Summary ===\nOverlapping Message-IDs : {len(overlap)}\nAffected HAM files      : {ham_files}\nAffected SPAM files     : {spam_files}\n",
        flush=True,
    )
    tsv_fh = open(args.tsv, "w", encoding="utf-8") if args.tsv else None
    try:
        if tsv_fh:
            tsv_fh.write("message_id\tham_paths\tspam_paths\n")
        for mid in overlap:
            h_list = ham_mids[mid]
            s_list = spam_mids[mid]
            print(f"MID: {mid}")
            for p in h_list:
                print(f"  [HAM ] {p}")
            for p in s_list:
                print(f"  [SPAM] {p}")
            if tsv_fh:
                tsv_fh.write(f"{mid}\t{'|'.join(h_list)}\t{'|'.join(s_list)}\n")
    finally:
        if tsv_fh:
            tsv_fh.close()


if __name__ == "__main__":
    main()
