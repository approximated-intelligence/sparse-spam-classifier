import argparse
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import index_maildir, normalize_email


def init_maildir(root: Path) -> None:
    for sub in ("tmp", "new", "cur"):
        (root / sub).mkdir(parents=True, exist_ok=True)


def deliver_maildir(root: Path, idx: int, content: str) -> Path:
    name = f"{int(time.time())}.{os.getpid()}_{idx}.{socket.gethostname()}"
    tmp_path = root / "tmp" / name
    new_path = root / "new" / name
    tmp_path.write_text(
        content if content.endswith("\n") else content + "\n", encoding="utf-8"
    )
    os.replace(tmp_path, new_path)
    return new_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview normalized emails on stdout or export them into a single Maildir."
    )
    parser.add_argument(
        "--maildir",
        "--dir",
        dest="dir",
        type=str,
        action="append",
        default=None,
        help="Input Maildir directory",
    )
    parser.add_argument(
        "--file", type=str, action="append", default=None, help="Input email file"
    )
    parser.add_argument(
        "--limit", type=int, default=10, help="Max emails to process (default: 10)"
    )
    parser.add_argument(
        "--out-maildir",
        type=str,
        default=None,
        help="Output Maildir (creates cur/, new/, tmp/)",
    )
    args = parser.parse_args()
    if args.file:
        paths = [Path(p) for p in args.file]
    elif args.dir:
        pool = [Path(item["path"]) for d in args.dir for item in index_maildir(d, -1)]
        paths = pool[: args.limit] if args.limit is not None else pool
    else:
        parser.error("Provide --dir <maildir> or --file <eml>.")
    out_dir = Path(args.out_maildir) if args.out_maildir else None
    if out_dir is not None:
        init_maildir(out_dir)
    norm_cache: dict[tuple[int, int], tuple[str, str]] = {}
    for idx, path in enumerate(paths):
        try:
            st = path.stat()
            key: tuple[int, int] | None = (st.st_dev, st.st_ino)
        except OSError:
            key = None
        if key is not None and key in norm_cache:
            mid, norm = norm_cache[key]
        else:
            mid, norm = normalize_email(path.read_bytes())
            if key is not None:
                norm_cache[key] = (mid, norm)
        if out_dir is not None:
            dest = deliver_maildir(out_dir, idx, norm)
            print(f"[{idx}] -> {dest} ({mid})", flush=True)
        else:
            print("=" * 72, flush=True)
            print(f"[{idx}] {path} | {mid}", flush=True)
            print("-" * 72, flush=True)
            print(norm, flush=True)


if __name__ == "__main__":
    main()
