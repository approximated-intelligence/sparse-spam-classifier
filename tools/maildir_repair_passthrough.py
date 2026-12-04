import argparse
import os
import sys
import tempfile
from email import policy
from email.header import Header
from email.parser import BytesParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from email_normalization import (
    EMAIL_POLICY,
    SURROGATE_RE,
    _decode_payload,
    _extract_part_bytes,
    repair_mojibake,
)


def _repair_raw_email(raw_bytes: bytes) -> tuple[bool, bytes]:
    """Return (was_repaired, output_bytes) preserving MIME tree, attachments, and filenames."""
    msg = BytesParser(policy=EMAIL_POLICY).parsebytes(raw_bytes)
    changed = False
    for k, v in list(msg.items()):
        s = str(v)
        if SURROGATE_RE.search(s):
            raw_hdr = s.encode("utf-8", errors="surrogateescape")
            dec, _ = _decode_payload(raw_hdr, None)
            fixed = repair_mojibake(dec)
            msg.replace_header(k, Header(fixed, "utf-8").encode())
            changed = True
        else:
            fixed = repair_mojibake(s)
            if fixed != s:
                msg.replace_header(k, Header(fixed, "utf-8").encode())
                changed = True
    for part in msg.walk():
        if part.is_multipart() or part.get_content_type() not in (
            "text/plain",
            "text/html",
        ):
            continue
        payload = _extract_part_bytes(part)
        if not isinstance(payload, bytes) or not payload:
            continue
        declared = part.get_content_charset()
        text, actual = _decode_payload(payload, declared)
        repaired = repair_mojibake(text)
        decl_norm = (declared or "").strip().strip("\"'").lower()
        needs_part_fix = (
            repaired != text
            or (
                decl_norm not in ("", "utf-8", "utf8", "us-ascii", "ascii")
                and actual != decl_norm
            )
            or (decl_norm in ("", "us-ascii", "ascii") and (not text.isascii()))
        )
        if needs_part_fix:
            new_bytes = repaired.encode("utf-8")
            if "content-transfer-encoding" in part:
                del part["content-transfer-encoding"]
            part.set_payload(new_bytes)
            part["Content-Transfer-Encoding"] = "8bit"
            if "content-type" in part:
                part.set_param("charset", "utf-8")
            else:
                part["Content-Type"] = 'text/plain; charset="utf-8"'
            changed = True
    if not changed:
        return (False, raw_bytes)
    out_policy = policy.default.clone(
        max_line_length=None, linesep="\r\n" if b"\r\n" in raw_bytes[:2048] else "\n"
    )
    return (True, msg.as_bytes(policy=out_policy))


def _write_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), prefix=".tmp_rep_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dest)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _place_linked(
    src: Path, dest: Path, inode_dest: dict[tuple[int, int], Path], st: os.stat_result
) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    key = (st.st_dev, st.st_ino)
    if prev := inode_dest.get(key):
        os.link(prev, dest)
        return "hardlinked_group"
    try:
        os.link(src, dest)
        inode_dest[key] = dest
        return "hardlinked_src"
    except OSError:
        was_rep, data = _repair_raw_email(src.read_bytes())
        _write_atomic(dest, data)
        inode_dest[key] = dest
        return "repaired" if was_rep else "copied"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Passthrough Maildir repair preserving filenames and (st_dev, st_ino) hardlinks."
    )
    p.add_argument("src", type=str, help="Source Maildir or directory root")
    p.add_argument(
        "dest",
        type=str,
        help="Destination root directory (same filesystem recommended for src hardlinking)",
    )
    args = p.parse_args()
    src_root = Path(args.src).resolve()
    dest_root = Path(args.dest).resolve()
    inode_dest: dict[tuple[int, int], Path] = {}
    stats = {"hardlinked_src": 0, "hardlinked_group": 0, "repaired": 0, "copied": 0}
    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(src_root)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            src_file = Path(dirpath) / fname
            try:
                st = src_file.stat()
            except OSError:
                continue
            if not os.path.stat.S_ISREG(st.st_mode):
                continue
            dest_file = dest_root / rel_dir / fname
            key = (st.st_dev, st.st_ino)
            if key in inode_dest:
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                if dest_file.exists() or dest_file.is_symlink():
                    dest_file.unlink()
                os.link(inode_dest[key], dest_file)
                stats["hardlinked_group"] += 1
                continue
            was_rep, data = _repair_raw_email(src_file.read_bytes())
            if was_rep:
                _write_atomic(dest_file, data)
                inode_dest[key] = dest_file
                stats["repaired"] += 1
            else:
                kind = _place_linked(src_file, dest_file, inode_dest, st)
                stats[kind] += 1
    print(f"Done: {stats}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
