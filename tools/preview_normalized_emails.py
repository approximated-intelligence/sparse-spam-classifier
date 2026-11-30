import argparse
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import normalize_email, sample_balanced_dirs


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
        description="Preview normalized emails on stdout or export them as valid Maildir messages."
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument("--file", type=str, action="append", default=None)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out-maildir", type=str, default=None)
    args = parser.parse_args()
    items = (
        [{"path": p, "label": -1} for p in args.file]
        if args.file
        else sample_balanced_dirs(
            args.ham or ["./maildir/ham"],
            args.spam or ["./maildir/spam"],
            args.limit,
            seed=42,
        )
    )
    out_dir = Path(args.out_maildir) if args.out_maildir else None
    if out_dir is not None:
        for bucket in ("ham", "spam", "files"):
            init_maildir(out_dir / bucket)
    for idx, item in enumerate(items):
        mid, norm = normalize_email(Path(item["path"]).read_bytes())
        if out_dir is not None:
            bucket = {0: "ham", 1: "spam"}.get(int(item["label"]), "files")
            dest = deliver_maildir(out_dir / bucket, idx, norm)
            print(f"[{idx}] {bucket} -> {dest} ({mid})", flush=True)
        else:
            tag = {0: "HAM", 1: "SPAM"}.get(int(item["label"]), "FILE")
            print("=" * 72, flush=True)
            print(f"[{idx}] {tag} | {item['path']} | {mid}", flush=True)
            print("-" * 72, flush=True)
            print(norm, flush=True)


if __name__ == "__main__":
    main()
