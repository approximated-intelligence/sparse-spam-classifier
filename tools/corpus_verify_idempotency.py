import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import index_maildir, normalize_email


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify normalize_email round-trip idempotency across Maildir directories."
    )
    parser.add_argument(
        "--maildir",
        "--dir",
        type=str,
        action="append",
        required=True,
        help="Maildir directory to check (can pass multiple times)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional max number of emails to check"
    )
    args = parser.parse_args()
    seen_inodes: set[tuple[int, int]] = set()
    items = [
        item for d in args.dir for item in index_maildir(d, 0, seen_inodes=seen_inodes)
    ]
    if args.limit is not None:
        items = items[: args.limit]
    for idx, item in enumerate(items, start=1):
        p = Path(item["path"])
        m1, t1 = normalize_email(p.read_bytes())
        m2, t2 = normalize_email(t1.encode("utf-8"))
        if (m1, t1) != (m2, t2):
            print(
                f"MISMATCH at [{idx}/{len(items)}] {p} (m1={m1!r}, m2={m2!r})",
                file=sys.stderr,
            )
            diff = list(
                difflib.unified_diff(t1.splitlines(), t2.splitlines(), lineterm="", n=3)
            )
            print("\n".join(diff[:40]), file=sys.stderr)
            sys.exit(1)
    print(f"IDEMPOTENCY_OK (checked={len(items)})")


if __name__ == "__main__":
    main()
