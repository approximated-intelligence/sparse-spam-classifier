import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from corpus_normalize import _compute_rel_dir, store_and_link

from email_normalization import normalize_email


def _header_sig(payload: bytes) -> tuple[str, str, str]:
    """Extract (Message-ID, Subject, Date) signature from normalized header block."""
    head = payload.split(b"\n\n", 1)[0].decode("utf-8", errors="replace")
    vals = {"message-id": "", "subject": "", "date": ""}
    for line in head.splitlines():
        k, sep, v = line.partition(":")
        low = k.strip().lower()
        if sep and low in vals and (not vals[low]):
            vals[low] = v.strip()
    return (vals["message-id"], vals["subject"], vals["date"])


def _prune_stale(target_dir: Path, cc_dir: Path, new_payload: bytes) -> int:
    """Unlink stale flattened siblings matching header signature and garbage-collect unreferenced CC files."""
    if not target_dir.is_dir():
        return 0
    new_sig = _header_sig(new_payload)
    removed = 0
    for entry in list(target_dir.iterdir()):
        if entry.name.startswith(".") or not entry.is_file():
            continue
        old_bytes = entry.read_bytes()
        if old_bytes == new_payload:
            continue
        old_sig = _header_sig(old_bytes)
        mid_match = bool(new_sig[0]) and new_sig[0] == old_sig[0]
        subj_date_match = (
            not new_sig[0] and new_sig[1:] == old_sig[1:] and any(new_sig[1:])
        )
        if mid_match or subj_date_match:
            cc_candidate = cc_dir / entry.name
            entry.unlink()
            removed += 1
            if cc_candidate.is_file() and cc_candidate.stat().st_nlink <= 1:
                cc_candidate.unlink()
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Surgically refresh flattened corpus files listed in audit.tsv."
    )
    parser.add_argument(
        "tsv",
        type=str,
        help="Path to TSV emitted by corpus_audit_mojibake.py --report-tsv",
    )
    parser.add_argument(
        "dest", type=str, help="Existing flattened destination root (containing CC/)"
    )
    parser.add_argument(
        "--strip-prefix",
        type=str,
        default=None,
        help="Source root prefix stripped during corpus_normalize",
    )
    args = parser.parse_args()
    dest_root = Path(args.dest)
    cc_dir = dest_root / "CC"
    strip_prefix = Path(args.strip_prefix).resolve() if args.strip_prefix else None
    seen_paths: set[str] = set()
    raw_paths: list[Path] = []
    with open(args.tsv, "r", encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 4 and parts[3] not in seen_paths:
                seen_paths.add(parts[3])
                raw_paths.append(Path(parts[3]))
    refreshed = 0
    pruned = 0
    t0 = t_last = time.monotonic()
    for idx, src_path in enumerate(raw_paths, start=1):
        if not src_path.is_file():
            continue
        _, norm = normalize_email(src_path.read_bytes())
        new_payload = (norm if norm.endswith("\n") else norm + "\n").encode("utf-8")
        target_dir = dest_root / _compute_rel_dir(src_path, strip_prefix)
        pruned += _prune_stale(target_dir, cc_dir, new_payload)
        store_and_link(cc_dir, target_dir, new_payload)
        refreshed += 1
        now = time.monotonic()
        if now - t_last >= 2.0:
            rate = idx / max(now - t0, 1e-06)
            eta = (len(raw_paths) - idx) / max(rate, 1e-06)
            print(
                f"Refreshed {idx:,}/{len(raw_paths):,} ({100.0 * idx / max(len(raw_paths), 1):.1f}%) | pruned_stale={pruned:,} | {rate:,.0f}/s | ETA {eta:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            t_last = now
    print(
        f"Done: refreshed={refreshed:,} pruned_stale={pruned:,} in {dest_root}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
