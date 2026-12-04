import csv
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

BUCKETS = (
    "ham_to_spam",
    "spam_to_ham",
    "confused_to_ham",
    "confused_to_spam",
    "confused_to_confused",
)


def main() -> None:
    if len(sys.argv) < 3:
        print(
            "Usage: uv run tools/cleanup_mails.py <disagreements.tsv> <target_base_dir> [--dry-run]",
            file=sys.stderr,
        )
        sys.exit(1)

    tsv_path = Path(sys.argv[1])
    base_dir = Path(sys.argv[2])
    dry_run = "--dry-run" in sys.argv[3:]

    if not dry_run:
        for b in BUCKETS:
            for sub in ("cur", "new", "tmp"):
                (base_dir / b / sub).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    with tsv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            fld = row["folder_label"].strip()
            inf = row["inferred_label"].strip()
            src = Path(row["path"])

            key = f"{fld}_{inf}"
            bucket = {
                "HAM_SPAM": "ham_to_spam",
                "SPAM_HAM": "spam_to_ham",
                "CONFUSED_HAM": "confused_to_ham",
                "CONFUSED_SPAM": "confused_to_spam",
                "CONFUSED_UNC": "confused_to_confused",
            }.get(key)
            if not bucket:
                continue

            if not src.exists():
                counts["skipped_missing"] += 1
                continue

            maildir_sub = (
                src.parent.name if src.parent.name in ("cur", "new") else "cur"
            )
            dest = base_dir / bucket / maildir_sub / src.name
            if dest.exists():
                dest = (
                    base_dir
                    / bucket
                    / maildir_sub
                    / f"{src.stem}_{os.getpid()}_{counts[bucket]}{src.suffix}"
                )

            if not dry_run:
                shutil.move(str(src), str(dest))
            counts[bucket] += 1

    mode = "DRY-RUN" if dry_run else "MOVED"
    for b in (*BUCKETS, "skipped_missing"):
        if counts[b]:
            print(f"[{mode}] {b:<22}: {counts[b]:,}")


if __name__ == "__main__":
    main()
