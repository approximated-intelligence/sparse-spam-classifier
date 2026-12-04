import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import normalize_email
from tools.corpus_normalize import _compute_rel_dir, store_and_link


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


def _read_head_sig(path: Path) -> tuple[str, str, str]:
    with open(path, "rb") as fh:
        return _header_sig(fh.read(4096))


def _index_target_dir(target_dir: Path) -> dict[tuple[str, str, str], list[Path]]:
    """Scan a target directory once and map header signatures to existing flattened files."""
    sig_map: dict[tuple[str, str, str], list[Path]] = {}
    if not target_dir.is_dir():
        return sig_map
    with os.scandir(target_dir) as it:
        for entry in it:
            if not entry.name.startswith(".") and entry.is_file(follow_symlinks=False):
                p = Path(entry.path)
                sig = _read_head_sig(p)
                if sig[0]:
                    sig_map.setdefault((sig[0], "", ""), []).append(p)
                elif any(sig[1:]):
                    sig_map.setdefault(("", sig[1], sig[2]), []).append(p)
    return sig_map


def _worker_norm(path_str: str) -> tuple[str, bytes]:
    p = Path(path_str)
    if not p.is_file():
        return (path_str, b"")
    _, norm = normalize_email(p.read_bytes())
    payload = (norm if norm.endswith("\n") else norm + "\n").encode("utf-8")
    return (path_str, payload)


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
    parser.add_argument(
        "--workers",
        type=int,
        default=(
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 8
        ),
    )
    args = parser.parse_args()
    dest_root = Path(args.dest)
    cc_dir = dest_root / "CC"
    strip_prefix = Path(args.strip_prefix).resolve() if args.strip_prefix else None
    seen_paths: set[str] = set()
    raw_paths: list[str] = []
    with open(args.tsv, "r", encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 4 and parts[3] not in seen_paths:
                seen_paths.add(parts[3])
                raw_paths.append(parts[3])
    dir_cache: dict[Path, dict[tuple[str, str, str], list[Path]]] = {}
    refreshed = 0
    pruned = 0
    t0 = t_last = time.monotonic()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    with ctx.Pool(processes=max(1, args.workers), maxtasksperchild=2000) as pool:
        for idx, (path_str, new_payload) in enumerate(
            pool.imap_unordered(_worker_norm, raw_paths, chunksize=64), start=1
        ):
            if not new_payload:
                continue
            target_dir = dest_root / _compute_rel_dir(Path(path_str), strip_prefix)
            if target_dir not in dir_cache:
                dir_cache[target_dir] = _index_target_dir(target_dir)
            sig_map = dir_cache[target_dir]
            sig = _header_sig(new_payload)
            lookup = (sig[0], "", "") if sig[0] else ("", sig[1], sig[2])
            for old_entry in sig_map.pop(lookup, []):
                if old_entry.is_file() and old_entry.read_bytes() != new_payload:
                    cc_cand = cc_dir / old_entry.name
                    old_entry.unlink()
                    pruned += 1
                    if cc_cand.is_file() and cc_cand.stat().st_nlink <= 1:
                        cc_cand.unlink()
            store_and_link(cc_dir, target_dir, new_payload)
            refreshed += 1
            now = time.monotonic()
            if now - t_last >= 2.0:
                rate = idx / max(now - t0, 1e-06)
                print(
                    f"Refreshed {idx:,}/{len(raw_paths):,} ({100.0 * idx / max(len(raw_paths), 1):.1f}%) | pruned_stale={pruned:,} | {rate:,.0f}/s",
                    file=sys.stderr,
                    flush=True,
                )
                t_last = now
    print(
        f"Done: refreshed={refreshed:,} pruned_stale={pruned:,} in {time.monotonic() - t0:.1f}s",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
