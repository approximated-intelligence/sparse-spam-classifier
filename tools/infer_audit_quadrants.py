import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

QUADS = ("Q1(+h,+s)", "Q2(-h,+s)", "Q3(-h,-s)", "Q4(+h,-s)")
FOLDERS = ("HAM", "SPAM", "CONFUSED")


def _quadrant(l_ham: float, l_spam: float) -> str:
    if l_ham >= 0.0 and l_spam >= 0.0:
        return "Q1(+h,+s)"
    if l_ham < 0.0 and l_spam >= 0.0:
        return "Q2(-h,+s)"
    if l_ham < 0.0 and l_spam < 0.0:
        return "Q3(-h,-s)"
    return "Q4(+h,-s)"


def _folder_class(path_str: str) -> str:
    parts = [p.lower() for p in Path(path_str).parts[:-1]]
    if any("confused" in p for p in parts):
        return "CONFUSED"
    has_ham = any(
        p == "ham" or p.startswith(("ham_", "ham-")) or p.endswith(("_ham", "-ham"))
        for p in parts
    )
    has_spam = any(
        p == "spam"
        or p.startswith(("spam_", "spam-"))
        or p.endswith(("_spam", "-spam"))
        for p in parts
    )
    if has_ham and has_spam:
        return "CONFUSED"
    if has_ham:
        return "HAM"
    if has_spam:
        return "SPAM"
    return "OTHER"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Analyze an existing infer_maildir TSV across Folder(HAM/SPAM/CONFUSED) x 4 Quadrants x Inferred(HAM/UNC/SPAM)."
    )
    p.add_argument(
        "tsv",
        nargs="?",
        default="-",
        help="Input TSV from infer_maildir.py (or '-' for stdin)",
    )
    p.add_argument(
        "--output-tsv",
        type=str,
        default="corpus_disagreements.tsv",
        help="Sorted TSV of disagreements and CONFUSED resolutions",
    )
    p.add_argument(
        "--include-unc",
        action="store_true",
        help="Also include UNC rows in the output TSV",
    )
    p.add_argument(
        "--include-confused",
        action="store_true",
        help="Also include CONFUSED folder rows in the output TSV",
    )
    args = p.parse_args()
    fh = sys.stdin if args.tsv == "-" else open(args.tsv, "r", encoding="utf-8")
    counts: Counter[tuple[str, str, str]] = Counter()
    disagreements: list[tuple[float, dict[str, str]]] = []
    total = 0
    try:
        for row in csv.DictReader(fh, delimiter="\t"):
            if not row or "inferred_label" not in row or "path" not in row:
                continue
            total += 1
            inf = row["inferred_label"].strip()
            lh = float(row["ham_logit"])
            ls = float(row["spam_logit"])
            vd = float(row["verdict"]) if "verdict" in row else ls - lh
            q = _quadrant(lh, ls)
            fld = _folder_class(row["path"])
            counts[fld, q, inf] += 1
            is_flip = fld in ("HAM", "SPAM") and inf in ("HAM", "SPAM") and (inf != fld)
            is_conf_resolved = fld == "CONFUSED" and inf in ("HAM", "SPAM")
            is_unc = (
                args.include_unc
                and fld in ("HAM", "SPAM", "CONFUSED")
                and (inf == "UNC")
            )
            if is_flip or is_conf_resolved or is_unc:
                out_row = {"folder_label": fld, "quadrant": q, **row}
                disagreements.append((abs(vd), out_row))
    finally:
        if fh is not sys.stdin:
            fh.close()
    active_folders = [
        f
        for f in (*FOLDERS, "OTHER")
        if any(counts[f, q, i] > 0 for q in QUADS for i in ("HAM", "UNC", "SPAM"))
    ]
    print(f"=== Folder x 4 Quadrants x Inferred Matrix (total={total:,}) ===")
    print(
        f"{'Folder':<9} | {'Quadrant':<10} | {'Total':>8} | {'Inf:HAM':>8} | {'Inf:UNC':>8} | {'Inf:SPAM':>8}"
    )
    print("-" * 66)
    for fld in active_folders:
        for q in QUADS:
            c_h, c_u, c_s = (
                counts[fld, q, "HAM"],
                counts[fld, q, "UNC"],
                counts[fld, q, "SPAM"],
            )
            print(
                f"{fld:<9} | {q:<10} | {c_h + c_u + c_s:>8,} | {c_h:>8,} | {c_u:>8,} | {c_s:>8,}"
            )
        print("-" * 66)
    disagreements.sort(key=lambda r: r[0], reverse=True)
    out_p = Path(args.output_tsv)
    if disagreements:
        fieldnames = list(disagreements[0][1].keys())
        with out_p.open("w", encoding="utf-8", newline="") as out_fh:
            out_fh.write("\t".join(fieldnames) + "\n")
            for _, r in disagreements:
                out_fh.write("\t".join(str(r[k]) for k in fieldnames) + "\n")
    print(
        f"Wrote {len(disagreements):,} non-matching / CONFUSED rows (sorted by |verdict| desc) to {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
