import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import re
import sys

SAMPLE_RE = re.compile(r"sample#(\d+)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve sample#<idx> lines from train_spam_stdin.py back to local Maildir files."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional manifest TSV written by encode_sparse_stdout.py --manifest",
    )
    parser.add_argument("--ham", type=str, action="append", default=None)
    parser.add_argument("--spam", type=str, action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "log_file",
        nargs="?",
        default="-",
        help="Training output log file (or '-' for stdin)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N balanced records (default: 0)",
    )
    args = parser.parse_args()

    manifest: dict[int, tuple[str, str, str]] = {}
    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4:
                    manifest[int(parts[0])] = (parts[1], parts[2], parts[3])
        records = None
    else:
        from email_normalization import normalize_email, sample_balanced_dirs

        records = sample_balanced_dirs(
            args.ham or ["./maildir/ham"],
            args.spam or ["./maildir/spam"],
            args.limit,
            seed=42,
            offset=args.offset,
        )

    fh = (
        sys.stdin
        if args.log_file == "-"
        else open(args.log_file, "r", encoding="utf-8")
    )
    try:
        for line in fh:
            m = SAMPLE_RE.search(line)
            if not m:
                continue
            idx = int(m.group(1))
            if manifest:
                lbl, path, mid = manifest.get(idx, ("?", "<unknown>", "<unknown>"))
            elif records is not None and 0 <= idx < len(records):
                rec = records[idx]
                lbl = str(rec["label"])
                path = rec["path"]
                try:
                    with open(path, "rb") as ef:
                        mid, _ = normalize_email(ef.read())
                except Exception:
                    mid = "<error>"
            else:
                lbl, path, mid = ("?", "<out-of-range>", "<unknown>")
            print(f"{line.rstrip()} -> label={lbl} path={path} mid={mid}", flush=True)
    finally:
        if fh is not sys.stdin:
            fh.close()


if __name__ == "__main__":
    main()
