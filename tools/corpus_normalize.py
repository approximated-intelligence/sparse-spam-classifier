import argparse
import base64
import hashlib
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import normalize_email


def content_hash_b64_64bit(payload: bytes) -> str:
    digest8 = hashlib.sha256(payload).digest()[:8]
    return base64.b64encode(digest8, altchars=b"+_").decode("ascii")


def write_atomic_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_cc_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def link_to_dir(cc_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / cc_path.name
    if dest_path.exists() or dest_path.is_symlink():
        if dest_path.samefile(cc_path):
            return dest_path
        dest_path.unlink()
    os.link(cc_path, dest_path)
    return dest_path


def store_and_link(
    cc_dir: Path, dest_dir: Path, payload: bytes
) -> tuple[Path, Path, bool]:
    base_name = content_hash_b64_64bit(payload)
    suffix_idx = 0
    while True:
        cc_name = base_name if suffix_idx == 0 else f"{base_name}_{suffix_idx}"
        cc_path = cc_dir / cc_name
        if cc_path.exists():
            if cc_path.read_bytes() == payload:
                deduped = True
                break
            print(
                f"COLLISION DETECTED in CC for {cc_name}: {dest_dir / cc_name} differs in content!",
                file=sys.stderr,
                flush=True,
            )
            suffix_idx += 1
            continue
        write_atomic_bytes(cc_path, payload)
        deduped = False
        break
    dest_path = link_to_dir(cc_path, dest_dir)
    return (cc_path, dest_path, deduped)


def _iter_stdin_paths(null_sep: bool):
    if null_sep:
        data = sys.stdin.buffer.read()
        for raw in data.split(b"\x00"):
            if raw:
                yield Path(os.fsdecode(raw))
    else:
        for line in sys.stdin:
            s = line.rstrip("\r\n")
            if s:
                yield Path(s)


def _compute_rel_dir(src_path: Path, strip_prefix: Path | None) -> Path:
    if strip_prefix is not None:
        try:
            rel = src_path.resolve().relative_to(strip_prefix)
            return rel.parent
        except ValueError:
            pass
    rel_parent = src_path.parent
    if rel_parent.is_absolute():
        rel_parent = Path(*rel_parent.parts[1:])
    return rel_parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="cpio-style email normalizer: reads file paths from stdin, deduplicates into <dest>/CC/<hash12>, and hardlinks <dest>/<rel_dir>/<hash12>."
    )
    parser.add_argument(
        "dest",
        type=str,
        help="Destination root directory prefix (creates <dest>/CC/ and mirrored subdirectories)",
    )
    parser.add_argument(
        "--strip-prefix",
        type=str,
        default=None,
        help="Optional source root prefix to strip from incoming paths (default: keep relative path structure as fed)",
    )
    parser.add_argument(
        "-0",
        "--null",
        action="store_true",
        help="Read NUL-terminated paths from stdin (for find -print0)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Log progress to stderr every N files (default: 1000)",
    )
    args = parser.parse_args()
    dest_root = Path(args.dest)
    cc_dir = dest_root / "CC"
    cc_dir.mkdir(parents=True, exist_ok=True)
    strip_prefix = Path(args.strip_prefix).resolve() if args.strip_prefix else None
    inode_cache: dict[tuple[int, int], Path] = {}
    raw_cache: dict[bytes, Path] = {}
    total = 0
    unique_cc = 0
    raw_hits = 0
    norm_hits = 0
    for src_path in _iter_stdin_paths(args.null):
        try:
            st = src_path.stat()
        except OSError:
            continue
        if not os.path.stat.S_ISREG(st.st_mode):
            print(f"SKIP (not a file): {src_path}", file=sys.stderr, flush=True)
            continue
        inode_key = (st.st_dev, st.st_ino)
        cached_inode_cc = inode_cache.get(inode_key)
        if cached_inode_cc is not None:
            rel_dir = _compute_rel_dir(src_path, strip_prefix)
            link_to_dir(cached_inode_cc, dest_root / rel_dir)
            cc_path = cached_inode_cc
            raw_hits += 1
            total += 1
            continue
        raw_bytes = src_path.read_bytes()
        rel_dir = _compute_rel_dir(src_path, strip_prefix)
        target_dir = dest_root / rel_dir
        raw_digest = hashlib.sha256(raw_bytes).digest()
        cached_cc = raw_cache.get(raw_digest)
        if cached_cc is not None:
            link_to_dir(cached_cc, target_dir)
            cc_path = cached_cc
            raw_hits += 1
        else:
            _, norm = normalize_email(raw_bytes)
            payload = (norm if norm.endswith("\n") else norm + "\n").encode("utf-8")
            cc_path, _, norm_deduped = store_and_link(cc_dir, target_dir, payload)
            raw_cache[raw_digest] = cc_path
            if norm_deduped:
                norm_hits += 1
            else:
                unique_cc += 1
        total += 1
        if args.progress_every > 0 and total % args.progress_every == 0:
            print(
                f"Processed {total} | unique_cc={unique_cc} raw_hits={raw_hits} norm_hits={norm_hits} last={cc_path.name}",
                file=sys.stderr,
                flush=True,
            )
    print(
        f"Done: {total} files -> unique_cc={unique_cc} raw_hits={raw_hits} norm_hits={norm_hits} in {dest_root}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
