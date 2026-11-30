import os
import random
import re
from email import policy
from email.parser import BytesParser

from html_to_markdown import convert_to_markdown

seen_exceptions: set[str] = set()
KEEP_HEADERS = (
    "message-id",
    "in-reply-to",
    "references",
    "from",
    "envelope-from",
    "sender",
    "envelope-sender",
    "reply-to",
    "list-id",
    "mailing-list",
    "rt-ticket",
    "rt-originator",
    "to",
    "envelope-to",
    "original-recipient",
    "cc",
    "date",
    "date-warning",
    "subject",
    "total",
    "content-id",
    "content-type",
    "content-language",
    "content-location",
    "content-disposition",
    "content-description",
    "content-transfer-encoding",
    "git-commit-id",
)
PART_HEADERS = (
    "content-type",
    "content-id",
    "content-disposition",
    "content-location",
    "content-description",
)
BLANK_LINES_RE = re.compile("\\n{3,}")
DATA_URI_RE = re.compile("data:(image/[a-zA-Z0-9.+-]+);base64,[A-Za-z0-9+/=\\s]+")


def html_to_markdown(raw_html: str) -> str:
    text = convert_to_markdown(raw_html)
    text = DATA_URI_RE.sub("data:\\1;base64", text)
    return BLANK_LINES_RE.sub("\n\n", text).strip()


html_to_text = html_to_markdown


def _decode_payload(payload: bytes | None, declared_charset: str | None) -> str:
    if not payload:
        return ""
    candidates: list[str] = []
    if declared_charset:
        cleaned = declared_charset.strip().strip('"').strip("'").lower()
        if cleaned.startswith("3d"):
            cleaned = cleaned[2:].strip('"').strip("'")
        candidates.append(cleaned)
        if cleaned.startswith("cp-"):
            candidates.append("cp" + cleaned[3:])
    candidates.extend(["utf-8", "cp1252", "latin-1"])
    seen: set[str] = set()
    for enc in candidates:
        if not enc or enc in seen:
            continue
        seen.add(enc)
        try:
            return payload.decode(enc, errors="strict")
        except LookupError, UnicodeDecodeError:
            continue
    return payload.decode("latin-1", errors="replace")


def normalize_email(raw_bytes: bytes) -> tuple[str, str]:
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    mid = " ".join(str(msg.get("message-id", "")).split()) or "<no-message-id>"
    headers = []
    for key in KEEP_HEADERS:
        for val in msg.get_all(key, []):
            try:
                clean_val = " ".join(str(val).split())
            except Exception:
                clean_val = " ".join(repr(val).split())
            if clean_val:
                if key in ("content-type", "content-transfer-encoding"):
                    headers.append(f"x-orig-{key}: {clean_val}")
                else:
                    headers.append(f"{key}: {clean_val}")
    headers.append("content-type: text/plain; charset=utf-8")
    headers.append("content-transfer-encoding: 8bit")
    bodies = []
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        if ctype in ("text/plain", "text/html"):
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes):
                content = _decode_payload(payload, part.get_content_charset())
            else:
                content = str(payload or "")
            if ctype == "text/html":
                content = html_to_markdown(content)
            content = content.replace("\r", "").strip()
            if content:
                bodies.append(content)
        else:
            part_lines = []
            for key in PART_HEADERS:
                for val in part.get_all(key, []):
                    try:
                        clean_val = " ".join(str(val).split())
                    except Exception:
                        clean_val = " ".join(repr(val).split())
                    if clean_val:
                        part_lines.append(f"{key}: {clean_val}")
            fname = part.get_filename()
            if fname:
                part_lines.append(f"filename: {' '.join(str(fname).split())}")
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes):
                part_lines.append(f"size: {len(payload)}")
            if part_lines:
                bodies.append("[mime-part]\n" + "\n".join(part_lines))
    text = ("\n".join(headers) + "\n\n" + "\n\n".join(bodies)).strip()
    return (mid, text)


def index_maildir(path: str, label: int) -> list[dict]:
    items = []
    subdirs = [
        os.path.join(path, sub)
        for sub in ("cur", "new")
        if os.path.isdir(os.path.join(path, sub))
    ]
    scan_dirs = subdirs if subdirs else [path]
    for folder in scan_dirs:
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                if entry.is_file() and (not entry.name.startswith(".")):
                    items.append({"path": entry.path, "label": int(label)})
    return items


def load_maildir(path: str, label: int) -> list[dict]:
    records = []
    errors = []
    subdirs = [
        os.path.join(path, sub)
        for sub in ("cur", "new")
        if os.path.isdir(os.path.join(path, sub))
    ]
    scan_dirs = subdirs if subdirs else [path]
    for folder in scan_dirs:
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                if not entry.is_file() or entry.name.startswith("."):
                    continue
                try:
                    with open(entry.path, "rb") as f:
                        mid, text = normalize_email(f.read())
                    records.append(
                        {
                            "mid": mid,
                            "path": entry.path,
                            "text": text,
                            "label": int(label),
                        }
                    )
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    errors.append((entry.path, err))
                    if err not in seen_exceptions:
                        seen_exceptions.add(err)
                        print(f"EXCEPTION_TODO::{err}", flush=True)
    return (records, errors)


def sample_balanced_dirs(
    ham_dirs: list[str], spam_dirs: list[str], limit: int | None, seed: int = 42
) -> list[dict]:
    rng = random.Random(seed)

    def _draw_class(dirs: list[str], label: int, cap: int | None) -> list[dict]:
        pools = [index_maildir(d, label) for d in dirs]
        total_avail = sum((len(p) for p in pools))
        if cap is None or cap >= total_avail:
            items = [item for p in pools for item in p]
            rng.shuffle(items)
            return items
        drawn: list[dict] = []
        remaining = [list(p) for p in pools if p]
        while remaining and len(drawn) < cap:
            share = max(1, (cap - len(drawn)) // len(remaining))
            next_remaining: list[list[dict]] = []
            for pool in remaining:
                take = min(share, len(pool), cap - len(drawn))
                if take == len(pool):
                    drawn.extend(pool)
                elif take > 0:
                    chosen = set(rng.sample(range(len(pool)), take))
                    drawn.extend((pool[i] for i in chosen))
                    next_remaining.append(
                        [pool[i] for i in range(len(pool)) if i not in chosen]
                    )
            remaining = next_remaining
        rng.shuffle(drawn)
        return drawn

    ham_cap = None if limit is None else limit // 2
    spam_cap = None if limit is None else limit - ham_cap
    ham_items = _draw_class(ham_dirs, 0, ham_cap)
    spam_items = _draw_class(spam_dirs, 1, spam_cap)
    if limit is not None and len(ham_items) + len(spam_items) < limit:
        if len(ham_items) < ham_cap:
            spam_items = _draw_class(spam_dirs, 1, limit - len(ham_items))
        elif len(spam_items) < spam_cap:
            ham_items = _draw_class(ham_dirs, 0, limit - len(spam_items))
    combined = ham_items + spam_items
    rng.shuffle(combined)
    return combined
