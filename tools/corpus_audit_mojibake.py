import argparse
import hashlib
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter, defaultdict
from email.parser import BytesParser
from functools import partial
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import ftfy
except ImportError as exc:
    raise SystemExit("ftfy is required: pip install ftfy") from exc
from charset_normalizer import from_bytes

from email_normalization import (
    EMAIL_POLICY,
    WESTERN_CODEPAGES,
    _safe_header_get,
    index_maildir,
    read_normalized_email,
)


class Finding(NamedTuple):
    path: str
    status: str
    chains: tuple[str, ...] = ()
    snippet: str = ""
    split: str = "all"


RFC2047_WORD_RE = re.compile(b"=\\?([^?]+)\\?([bBqQ])\\?([^?]*)\\?=")
BOUNDARY_PARAM_RE = re.compile(
    b'boundary\\s*=\\s*(?:"([^"]+)"|\\x27([^\\x27]+)\\x27|([^\\s;]+))', re.I
)
CHARSET_PARAM_RE = re.compile(
    b'charset\\s*=\\s*(?:"([^"]+)"|\\x27([^\\x27]+)\\x27|([^\\s;]+))', re.I
)
HEADER_SPLIT_RE = re.compile(b"\\r?\\n\\r?\\n")
UNFOLD_RE = re.compile(b"\\r?\\n[ \\t]+")


def _diff_snippet(before: str, after: str, width: int = 44) -> str:
    idx = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), 0)
    lo = max(0, idx - 14)
    return f"{before[lo : lo + width]!r} -> {after[lo : lo + width]!r}"


def inspect_segment(text: str, prefix: str = "") -> tuple[set[str], str]:
    text = text.replace("\ufeff", "")
    "Pure diagnosis of a single header/body string -> (distinct_chains, first_snippet)."
    suspect_re = re.compile(
        "[\\u0080-\\u00ff\\u0152\\u0153\\u0160\\u0161\\u0178\\u017d\\u017e\\u0192\\u2013-\\u2026\\u2030\\u2039\\u203a\\u20ac\\u2122\\u2500-\\u257f\\ufffd]"
    )
    if not text or not suspect_re.search(text):
        return (set(), "")
    chains: set[str] = set()
    snippet = ""
    box_map = {"├": 195, "┤": 180, "┬": 194, "┴": 193}

    def _fix_box(m: re.Match) -> str:
        try:
            return bytes([box_map[m.group(1)], ord(m.group(2))]).decode("utf-8")
        except UnicodeError:
            return m.group(0)

    cur = re.sub("([\\u251c\\u2524\\u252c\\u2534])([\\x80-\\x9f])", _fix_box, text)
    if cur != text:
        chains.add("cp437_c1_hybrid->utf-8")
        snippet = f"{prefix}{_diff_snippet(text, cur)}"
    cfg = ftfy.TextFixerConfig(
        unescape_html=False,
        uncurl_quotes=False,
        fix_line_breaks=False,
        normalization="NFC",
    )
    for line in cur.split("\n"):
        if not suspect_re.search(line):
            continue
        fixed, expl = ftfy.fix_and_explain(line, cfg)
        if fixed == line:
            continue
        steps = [
            (
                f"{a}->{expl[i + 1][1]}"
                if op == "encode" and i + 1 < len(expl) and (expl[i + 1][0] == "decode")
                else f"{op}:{a}"
                if a
                else op
            )
            for i, (op, a) in enumerate(expl)
            if op != "normalize"
            and (not (i > 0 and expl[i - 1][0] == "encode" and (op == "decode")))
        ]
        chains.add(" + ".join(steps) or "nfc/cleanup")
        snippet = snippet or f"{prefix}{_diff_snippet(line, fixed)}"
    return (chains, snippet)


def _decode_bytes(payload: bytes, declared: str) -> tuple[str, str]:
    """Decode raw MIME payload -> (text, lying_charset_transition_or_empty)."""
    aliases = {
        "utf8": "utf-8",
        "ascii": "us-ascii",
        "latin1": "latin-1",
        "iso-8859-1": "latin-1",
        "windows-1252": "cp1252",
    }
    decl = aliases.get(
        (declared or "").strip().strip("\"'").removeprefix("3d").lower(),
        (declared or "").strip().lower(),
    )
    for enc in ([decl] if decl else []) + ["utf-8"]:
        try:
            text = payload.decode(enc, errors="strict")
            if "\x00" not in text:
                return (text, "")
        except LookupError, UnicodeDecodeError:
            pass
    best = from_bytes(payload, cp_isolation=WESTERN_CODEPAGES).best()
    if best is not None:
        actual = aliases.get(best.encoding.lower(), best.encoding.lower())
        lying = (
            f"{decl or 'missing'}->{actual}"
            if decl
            and actual != decl
            and (not (decl == "us-ascii" and actual == "utf-8"))
            else ""
        )
        return (str(best), lying)
    return (
        payload.decode("latin-1", errors="replace"),
        f"{decl}->latin-1-replace" if decl else "",
    )


def _classify_segments(
    segments: list[tuple[str, str]], lying: set[str]
) -> tuple[str, tuple[str, ...], str]:
    results = [inspect_segment(txt, pfx) for pfx, txt in segments]
    chains = set().union(*(c for c, _ in results))
    snip = next((s for _, s in results if s), "")
    if len(chains) > 1:
        chains.discard("nfc/cleanup")
    ordered = tuple(sorted(chains))
    match len(ordered):
        case n if n > 1:
            return ("inconsistent", ordered, snip)
        case 1:
            return ("mangled", ordered, snip)
        case _:
            return (
                ("lying_only", tuple(sorted(lying)), "") if lying else ("clean", (), "")
            )


def inspect_email(
    task: tuple[str, str], already_normalized: bool
) -> tuple[bytes, Finding]:
    """Read one (split, path) email via EMAIL_POLICY and return (sha256_digest, Finding)."""
    split, path_str = task
    try:
        raw = Path(path_str).read_bytes()
    except Exception as exc:
        return (
            b"",
            Finding(path_str, "error", (f"read:{type(exc).__name__}",), "", split),
        )
    digest = hashlib.sha256(raw).digest()
    if already_normalized:
        _, text = read_normalized_email(raw)
        st, ch, sn = _classify_segments([("", text)], set())
        return (digest, Finding(path_str, st, ch, sn, split))
    try:
        msg = BytesParser(policy=EMAIL_POLICY).parsebytes(raw)
    except Exception as exc:
        return (
            digest,
            Finding(path_str, "error", (f"parse:{type(exc).__name__}",), "", split),
        )
    segs = [
        (f"[{h}] ", val)
        for h in ("subject", "from", "to")
        if (val := _safe_header_get(msg, h))
    ]
    lying: set[str] = set()
    for part in msg.walk():
        if not part.is_multipart() and part.get_content_type() in (
            "text/plain",
            "text/html",
        ):
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes) and payload:
                txt, lie = _decode_bytes(payload, part.get_content_charset() or "")
                segs.append(("", txt))
                if lie:
                    lying.add(lie)
    st, ch, sn = _classify_segments(segs, lying)
    return (digest, Finding(path_str, st, ch, sn, split))


def run_audit(
    paths_iter, total_hint: int, already_normalized: bool, workers: int, tsv_path: str
) -> list[Finding]:
    """Stream (split, path) tasks into worker pool with per-class SHA-256 deduplication."""
    findings: list[Finding] = []
    seen_by_split: dict[str, set[bytes]] = defaultdict(set)
    cached_by_digest: dict[bytes, Finding] = {}
    raw_dups = 0
    scanned = 0
    t0 = t_last = time.monotonic()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    worker = partial(inspect_email, already_normalized=already_normalized)
    tsv_fh = open(tsv_path, "w", encoding="utf-8") if tsv_path else None
    try:
        if tsv_fh:
            tsv_fh.write("split\tstatus\tchains\tpath\tsnippet\n")
        with ctx.Pool(processes=max(1, workers), maxtasksperchild=4000) as pool:
            for digest, item in pool.imap_unordered(worker, paths_iter, chunksize=128):
                scanned += 1
                if digest:
                    if digest in seen_by_split[item.split]:
                        raw_dups += 1
                        continue
                    seen_by_split[item.split].add(digest)
                    if prev := cached_by_digest.get(digest):
                        item = prev._replace(path=item.path, split=item.split)
                    else:
                        cached_by_digest[digest] = item
                findings.append(item)
                if tsv_fh and item.status != "clean":
                    joined = " | ".join(item.chains)
                    clean_snip = item.snippet.replace("\t", " ")
                    tsv_fh.write(
                        f"{item.split}\t{item.status}\t{joined}\t{item.path}\t{clean_snip}\n"
                    )
                now = time.monotonic()
                if now - t_last >= 2.0:
                    rate = scanned / max(now - t0, 1e-06)
                    tot_str = f"/{total_hint:,}" if total_hint > 0 else ""
                    print(
                        f"Audited {scanned:,}{tot_str} | unique={len(findings):,} class_dups={raw_dups:,} ({rate:,.0f} emails/s)...",
                        file=sys.stderr,
                        flush=True,
                    )
                    t_last = now
    finally:
        if tsv_fh:
            tsv_fh.close()
    print(
        f"Audited {scanned:,} files -> unique={len(findings):,} class_dups={raw_dups:,}.",
        file=sys.stderr,
        flush=True,
    )
    return findings


def _fmt_class(f_list: list[Finding], pred) -> str:
    tot = len(f_list)
    if tot == 0:
        return "-"
    cnt = sum(1 for f in f_list if pred(f))
    return f"{cnt:,} ({100.0 * cnt / tot:5.2f}%)"


def print_report(
    findings: list[Finding],
    elapsed: float,
    max_inconsistent: int,
    samples_per_class: int,
) -> None:
    splits = [s for s in ("dir", "ham", "spam") if any(f.split == s for f in findings)]
    by_split = {s: [f for f in findings if f.split == s] for s in splits}
    mangled = Counter(" | ".join(f.chains) for f in findings if f.status == "mangled")
    lying = Counter(" | ".join(f.chains) for f in findings if f.status == "lying_only")
    inconsistent = [f for f in findings if f.status == "inconsistent"]
    samples: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        key = " | ".join(f.chains)
        if f.status == "mangled" and len(samples[key]) < samples_per_class:
            samples[key].append(f)
    hdr_cols = "".join(
        f" {s.upper() + '(n=' + str(len(by_split[s])) + ')':>18}" for s in splits
    )
    print(
        f"\n=== Per-Class Audit Summary ({len(findings):,} class-unique records in {elapsed:.1f}s) ==="
    )
    print(f"  {'status':<16}{hdr_cols}")
    for k in ("clean", "mangled", "inconsistent", "lying_only", "error"):
        row = "".join(
            f" {_fmt_class(by_split[s], lambda f, k=k: f.status == k):>18}"
            for s in splits
        )
        print(f"  {k:<16}{row}")
    print(f"\n=== Consistently Mangled Classes ===\n  {'class':<44}{hdr_cols}")
    for cls, _ in mangled.most_common():
        row = "".join(
            f" {_fmt_class(by_split[s], lambda f, c=cls: f.status == 'mangled' and ' | '.join(f.chains) == c):>18}"
            for s in splits
        )
        print(f"  {cls:<44}{row}")
        for ex in samples[cls]:
            print(
                f"    ex[{ex.split}]: {ex.path}"
                + (f"\n        {ex.snippet}" if ex.snippet else "")
            )
    if lying:
        print(
            f"\n=== Lying Charsets (Decoded Cleanly) ===\n  {'transition':<44}{hdr_cols}"
        )
        for tr, _ in lying.most_common(25):
            row = "".join(
                f" {_fmt_class(by_split[s], lambda f, t=tr: f.status == 'lying_only' and ' | '.join(f.chains) == t):>18}"
                for s in splits
            )
            print(f"  {tr:<44}{row}")
    print(
        f"\n=== Inconsistently Mangled Emails (n={len(inconsistent):,}) ===\n  {'combination':<52}{hdr_cols}"
    )
    for combo, _ in Counter(" | ".join(f.chains) for f in inconsistent).most_common(20):
        row = "".join(
            f" {_fmt_class(by_split[s], lambda f, c=combo: f.status == 'inconsistent' and ' | '.join(f.chains) == c):>18}"
            for s in splits
        )
        print(f"  {combo:<52}{row}")
    shown = inconsistent if max_inconsistent <= 0 else inconsistent[:max_inconsistent]
    for f in shown:
        print(
            f"  [{f.split}][{' + '.join(f.chains)}] {f.path}"
            + (f"\n      {f.snippet}" if f.snippet else "")
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Audit Maildir or flattened corpora for mojibake and lying charsets with per-class stats (--dir, --ham, --spam)."
    )
    p.add_argument(
        "--ham",
        type=str,
        action="append",
        default=[],
        help="Ham Maildir directory (repeatable)",
    )
    p.add_argument(
        "--spam",
        type=str,
        action="append",
        default=[],
        help="Spam Maildir directory (repeatable)",
    )
    p.add_argument(
        "--maildir",
        "--dir",
        dest="dir",
        type=str,
        action="append",
        default=[],
        help="General corpus directory (repeatable)",
    )
    p.add_argument("positional_dirs", nargs="*")
    p.add_argument(
        "--limit", type=int, default=0, help="Max emails to scan per class (0 = all)"
    )
    p.add_argument("--already-normalized", action="store_true")
    p.add_argument(
        "--workers",
        type=int,
        default=(
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 8
        ),
    )
    p.add_argument(
        "--report-tsv", type=str, default="", help="Optional TSV report path"
    )
    p.add_argument("--max-inconsistent", type=int, default=100)
    p.add_argument("--samples", type=int, default=3)
    args = p.parse_args()
    labeled_dirs = (
        [("dir", d) for d in args.dir + args.positional_dirs]
        + [("ham", d) for d in args.ham]
        + [("spam", d) for d in args.spam]
    )
    if not labeled_dirs:
        p.error("Provide at least one --dir, --ham, or --spam <path>.")

    def _stream_tasks(sources: list[tuple[str, str]], limit: int):
        inodes_by_split: dict[str, set[tuple[int, int]]] = defaultdict(set)
        counts_by_split: Counter[str] = Counter()
        total_idx = 0
        t_idx = time.monotonic()
        for split, d in sources:
            if limit > 0 and counts_by_split[split] >= limit:
                continue
            for item in index_maildir(d, 0, seen_inodes=inodes_by_split[split]):
                counts_by_split[split] += 1
                total_idx += 1
                if total_idx % 25000 == 0:
                    print(
                        f"Indexed {total_idx:,} files ({time.monotonic() - t_idx:.1f}s)...",
                        file=sys.stderr,
                        flush=True,
                    )
                yield (split, item["path"])
                if limit > 0 and counts_by_split[split] >= limit:
                    break

    print(
        f"Scanning {len(labeled_dirs)} dir(s) with {args.workers} workers...",
        file=sys.stderr,
        flush=True,
    )
    t0 = time.monotonic()
    findings = run_audit(
        _stream_tasks(labeled_dirs, args.limit),
        0,
        args.already_normalized,
        args.workers,
        args.report_tsv,
    )
    print_report(findings, time.monotonic() - t0, args.max_inconsistent, args.samples)


if __name__ == "__main__":
    main()
