import io
import os
import random
import re
import zipfile
from email import message_from_bytes as _raw_msg_from_bytes
from email import policy
from email.parser import BytesParser
from urllib.parse import urlsplit

from html_to_markdown import InvalidInputError, convert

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
    "content-transfer-encoding",
    "content-language",
)
KEEP_HEADERS_SET = frozenset(KEEP_HEADERS)
PART_HEADERS_SET = frozenset(PART_HEADERS)
ZERO_WIDTH_RE = re.compile("[\\u200b-\\u200f\\u202a-\\u202e\\ufeff]")
SEPARATOR_RE = re.compile("([=\\-*_~#+.])\\1{3,}")
HIDDEN_CSS_RE = re.compile(
    "display\\s*:\\s*none|visibility\\s*:\\s*hidden|opacity\\s*:\\s*0(?:\\.0+)?\\b|font-size\\s*:\\s*0(?:px|pt|em|%)?|color\\s*:\\s*transparent|text-indent\\s*:\\s*-\\d{3,}px",
    re.I,
)


def _clean_val(val) -> str:
    try:
        raw = " ".join(str(val).split())
    except Exception:
        raw = " ".join(repr(val).split())
    return raw.encode("utf-8", errors="replace").decode("utf-8")


def _compress_separators(text: str) -> str:
    return SEPARATOR_RE.sub(lambda m: f"[SEP:{m.group(1)}x{len(m.group(0))}]", text)


def _detect_utf16_or_32(payload: bytes) -> str | None:
    if payload.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "utf-32"
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    sample = payload[:2048]
    if len(sample) >= 8 and sample.count(b"\x00") > len(sample) // 8:
        even_nuls = sample[0::2].count(0)
        odd_nuls = sample[1::2].count(0)
        if odd_nuls > even_nuls * 3:
            return "utf-16-le"
        if even_nuls > odd_nuls * 3:
            return "utf-16-be"
    return None


def _decode_payload(
    payload: bytes | None, declared_charset: str | None
) -> tuple[str, str]:
    if not payload:
        return ("", "empty")
    candidates: list[str] = []
    if declared_charset:
        cleaned = declared_charset.strip().strip('"').strip("'").lower()
        if cleaned.startswith("3d"):
            cleaned = cleaned[2:].strip('"').strip("'")
        candidates.append(cleaned)
        if cleaned.startswith("cp-"):
            candidates.append("cp" + cleaned[3:])
    bom_enc = _detect_utf16_or_32(payload)
    if bom_enc:
        candidates.append(bom_enc)
    candidates.extend(["utf-8", "cp1252", "latin-1"])
    seen: set[str] = set()
    for enc in candidates:
        if not enc or enc in seen:
            continue
        seen.add(enc)
        try:
            text = payload.decode(enc, errors="strict")
            if "\x00" in text and enc in ("cp1252", "latin-1"):
                continue
            return (text, enc)
        except LookupError, UnicodeDecodeError:
            continue
    return (payload.decode("latin-1", errors="replace"), "latin-1-replace")


BLANK_LINES_RE = re.compile("\\n(?:[ \\t\\xa0]*\\n){2,}")
TRAILING_WS_RE = re.compile("[ \\t\\xa0]+$", re.M)


def _compress_whitespace(text: str) -> str:
    text = text.replace("\r", "")
    text = TRAILING_WS_RE.sub("", text)
    return BLANK_LINES_RE.sub("\n\n", text).strip()


DATA_URI_RE = re.compile("data:(image/[a-zA-Z0-9.+-]+);base64,[A-Za-z0-9+/=\\s]+")


def _format_href(raw_href: str) -> str:
    if not raw_href.lower().startswith(("http://", "https://")):
        return raw_href
    parsed = urlsplit(raw_href)
    if len(parsed.query) > 80:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}?{parsed.query[:80]}..."
    return raw_href


class _TrackingPixelVisitor:
    def _get_attrs(self, ctx) -> dict[str, str]:
        attrs = getattr(ctx, "attributes", None)
        raw = attrs() if callable(attrs) else attrs or {}
        return {
            str(k).lower(): _clean_val(v)
            for k, v in raw.items()
            if v is not None and _clean_val(v)
        }

    def visit_image(self, ctx, src: str, alt: str | None, title: str | None) -> dict:
        raw_src = (src or "").strip()
        clean_alt = " ".join((alt or "").split())
        attr_map = self._get_attrs(ctx)
        w = attr_map.get("width", "").rstrip("px").strip()
        h = attr_map.get("height", "").rstrip("px").strip()
        style = attr_map.get("style", "")
        if not clean_alt and (
            w in ("0", "1") or h in ("0", "1") or HIDDEN_CSS_RE.search(style)
        ):
            return {"type": "custom", "output": "[img-pixel]"}
        if raw_src.startswith("data:"):
            raw_src = DATA_URI_RE.sub("data:\\1;base64", raw_src)
        clean_title = " ".join((title or "").split())
        extra_parts = [
            f'{k}="{attr_map[k]}"'
            for k in ("width", "height", "data-src", "id", "class", "onerror", "onload")
            if k in attr_map
        ]
        if not raw_src and (not extra_parts):
            extra_parts = [f'{k}="{v}"' for k, v in attr_map.items()]
        target = raw_src or (" ".join(extra_parts) if extra_parts else "<no-src>")
        if raw_src and extra_parts:
            target = f"{raw_src} {' '.join(extra_parts)}"
        title_part = f' "{clean_title}"' if clean_title else ""
        return {"type": "custom", "output": f"![{clean_alt}]({target}{title_part})"}

    def visit_button(self, ctx, text: str) -> dict:
        attr_map = self._get_attrs(ctx)
        label = (
            _clean_val(text)
            or attr_map.get("value", "")
            or attr_map.get("aria-label", "")
        )
        extras = [
            f'{k}="{attr_map[k]}"'
            for k in ("type", "name", "value", "formaction", "onclick")
            if k in attr_map
        ]
        return {
            "type": "custom",
            "output": f"[button: {label}{(' ' + ' '.join(extras) if extras else '')}]",
        }

    def visit_input(self, ctx) -> dict:
        attr_map = self._get_attrs(ctx)
        keys = (
            ("name", "value")
            if attr_map.get("type", "").lower() == "hidden"
            else (
                "type",
                "name",
                "value",
                "placeholder",
                "src",
                "formaction",
                "onclick",
            )
        )
        extras = [f'{k}="{attr_map[k]}"' for k in keys if k in attr_map]
        return (
            {"type": "custom", "output": f"[input: {' '.join(extras)}]"}
            if extras
            else {"type": "continue"}
        )

    def visit_link(self, ctx, href: str, text: str, title: str | None) -> dict:
        attr_map = self._get_attrs(ctx)
        js_attrs = [f'{k}="{v}"' for k, v in attr_map.items() if k.startswith("on")]
        raw_href = (href or "").strip()
        clean_text = _clean_val(text)
        if raw_href.lower().startswith("data:"):
            mime = raw_href.split(";", 1).pop(0) if ";" in raw_href else "data:unknown"
            return {
                "type": "custom",
                "output": f"[{clean_text}]([data-uri-link:{mime}])",
            }
        fmt_href = _format_href(raw_href)
        if (
            not js_attrs
            and fmt_href == raw_href
            and (not raw_href.lower().startswith("javascript:"))
        ):
            return {"type": "continue"}
        title_part = f' "{_clean_val(title)}"' if title and _clean_val(title) else ""
        extra = f" [{' '.join(js_attrs)}]" if js_attrs else ""
        return {
            "type": "custom",
            "output": f"[{clean_text}]({fmt_href}{title_part}){extra}",
        }


HTML_TITLE_RE = re.compile("<title[^>]*>(.*?)</title>", re.I | re.S)
HTML_LANG_RE = re.compile(
    "<html\\b[^>]*\\blang\\s*=\\s*[\\x22\\x27]?([^\\x22\\x27\\s>]+)", re.I
)
HTML_BASE_RE = re.compile(
    "<base\\b[^>]*\\bhref\\s*=\\s*[\\x22\\x27]?([^\\x22\\x27\\s>]+)", re.I
)
HTML_META_TAG_RE = re.compile("<meta\\b([^>]+)>", re.I)
HTML_ATTR_RE = re.compile(
    "([a-zA-Z_:][-a-zA-Z0-9_:.]*)\\s*=\\s*(?:\\x22([^\\x22]*)\\x22|\\x27([^\\x27]*)\\x27|([^\\s\\x22\\x27>]+))"
)
HTML_FORM_RE = re.compile("<form\\b", re.I)
HTML_SCRIPT_RE = re.compile("<script\\b", re.I)


def _extract_html_meta(raw_html: str) -> list[str]:
    lines: list[str] = []
    lang_m = HTML_LANG_RE.search(raw_html)
    if lang_m:
        lines.append(f"html-lang: {_clean_val(lang_m.group(1))}")
    title_m = HTML_TITLE_RE.search(raw_html)
    if title_m:
        title_txt = _clean_val(re.sub("<[^>]+>", " ", title_m.group(1)))
        if title_txt:
            lines.append(f"html-title: {title_txt}")
    base_m = HTML_BASE_RE.search(raw_html)
    if base_m:
        lines.append(f"base-href: {_clean_val(base_m.group(1))}")
    for tag_m in HTML_META_TAG_RE.finditer(raw_html):
        attrs = {
            m.group(1).lower(): (m.group(2) or m.group(3) or m.group(4) or "").strip()
            for m in HTML_ATTR_RE.finditer(tag_m.group(1))
        }
        key = (
            attrs.get("name") or attrs.get("http-equiv") or attrs.get("property") or ""
        ).lower()
        val = _clean_val(attrs.get("content", ""))
        if key in ("generator", "progid", "refresh", "content-language") and val:
            lines.append(f"meta-{key}: {val}")
    hidden_cnt = len(HIDDEN_CSS_RE.findall(raw_html))
    if hidden_cnt:
        lines.append(f"html-hidden-styles: {hidden_cnt}")
    form_cnt = len(HTML_FORM_RE.findall(raw_html))
    if form_cnt:
        lines.append(f"html-forms: {form_cnt}")
    script_cnt = len(HTML_SCRIPT_RE.findall(raw_html))
    if script_cnt:
        lines.append(f"html-scripts: {script_cnt}")
    return lines


def html_to_markdown(raw_html: str, signals: set[str] | None = None) -> str:
    extra_meta = _extract_html_meta(raw_html)
    try:
        text = convert(raw_html, visitor=_TrackingPixelVisitor()).content
    except InvalidInputError:
        if signals is not None:
            signals.add("corrupt-html")
        return ""
    text = DATA_URI_RE.sub("data:\\1;base64", text)
    text = _compress_whitespace(text)
    if not extra_meta:
        return text
    if text.startswith("---\n"):
        end_idx = text.find("\n---", 4)
        if end_idx != -1:
            existing = text[4:end_idx]
            rest = text[end_idx + 4 :].lstrip("\n")
            merged = "---\n" + existing + "\n" + "\n".join(extra_meta) + "\n---"
            return f"{merged}\n\n{rest}".strip() if rest else merged
    return "---\n" + "\n".join(extra_meta) + "\n---\n\n" + text


html_to_text = html_to_markdown


def _size_bucket(n_bytes: int) -> str:
    if n_bytes == 0:
        return "empty"
    if n_bytes < 10240:
        return "tiny"
    if n_bytes < 1048576:
        return "medium"
    return "large"


def _part_header_lines(part, path: str) -> list[str]:
    lines: list[str] = [path]
    for raw_name, val in _safe_header_items(part):
        if raw_name.lower() in PART_HEADERS_SET:
            cleaned = _clean_val(val)
            if cleaned:
                lines.append(f"{raw_name}: {cleaned}")
    ctype = part.get_content_type()
    if not part.is_multipart() and ctype not in ("text/plain", "text/html"):
        payload = part.get_payload(decode=True)
        if isinstance(payload, bytes):
            lines.append(f"size-bucket: {_size_bucket(len(payload))}")
    return lines


def _charset_mismatch(declared: str | None, actual: str) -> bool:
    if not declared or actual in ("empty", "latin-1-replace"):
        return actual == "latin-1-replace"
    norm = declared.strip().strip("\"'").removeprefix("3d").strip("\"'").lower()
    aliases = {
        "utf8": "utf-8",
        "ascii": "us-ascii",
        "latin1": "latin-1",
        "iso-8859-1": "latin-1",
        "windows-1252": "cp1252",
    }
    return aliases.get(norm, norm) != aliases.get(actual, actual)


def _flatten_parts(
    part,
    path: str = "1",
    depth: int = 0,
    md_cache: dict[int, tuple[str, str]] | None = None,
) -> list[str]:
    ctype = part.get_content_type()
    meta = _part_header_lines(part, path)
    if ctype == "message/rfc822":
        blocks: list[str] = ["\n".join(meta)] if meta else []
        for idx, sub in enumerate(part.iter_parts(), start=1):
            sub_path = f"{path}.{idx}"
            sub_meta: list[str] = [sub_path]
            for raw_name, val in _safe_header_items(sub):
                low = raw_name.lower()
                if (
                    low in ("from", "to", "subject", "date", "message-id")
                    or low in PART_HEADERS_SET
                ):
                    cleaned = _clean_val(val)
                    if cleaned:
                        sub_meta.append(f"{raw_name}: {cleaned}")
            blocks.append("\n".join(sub_meta))
            if sub.is_multipart():
                for c_idx, child in enumerate(sub.iter_parts(), start=1):
                    blocks.extend(
                        _flatten_parts(
                            child, f"{sub_path}.{c_idx}", depth + 2, md_cache
                        )
                    )
            else:
                blocks.extend(_flatten_parts(sub, sub_path, 0, md_cache))
        return blocks
    if part.is_multipart():
        blocks: list[str] = ["\n".join(meta)] if meta else []
        if part.preamble:
            preamble = _compress_separators(
                _compress_whitespace(part.preamble.replace("\r", "").strip())
            )
            if preamble:
                blocks.append(f"{path}.preamble\n\n{preamble}")
        for idx, sub in enumerate(part.iter_parts(), start=1):
            blocks.extend(_flatten_parts(sub, f"{path}.{idx}", depth + 1, md_cache))
        if part.epilogue:
            epilogue = _compress_separators(
                _compress_whitespace(part.epilogue.replace("\r", "").strip())
            )
            if epilogue:
                blocks.append(f"{path}.epilogue\n\n{epilogue}")
        return blocks
    if ctype in ("text/plain", "text/html"):
        declared = part.get_content_charset()
        if md_cache is not None and id(part) in md_cache:
            content, actual = md_cache[id(part)]
        else:
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes):
                content, actual = _decode_payload(payload, declared)
            else:
                content, actual = (str(payload or ""), "none")
            content = ZERO_WIDTH_RE.sub("", content)
            if ctype == "text/html":
                content = html_to_markdown(content)
            content = _compress_separators(
                _compress_whitespace(content.replace("\r", "").strip())
            )
        if _charset_mismatch(declared, actual):
            meta.append(f"Decoded-Charset: {actual}")
        if meta and content:
            return ["\n".join(meta) + "\n\n" + content]
        if content:
            return [content]
    return ["\n".join(meta)] if meta else []


RFC2047_RE = re.compile("=\\?[^?]+\\?[bBqQ]\\?[^?]+\\?=")
BIDI_RE = re.compile("[\\u202a-\\u202e\\u2066-\\u2069]")
SURROGATE_RE = re.compile("[\\ud800-\\udfff]")
ENTITY_OBF_RE = re.compile("(?:&#x?[0-9a-fA-F]+;){3,}")
HTML_COMMENT_RE = re.compile("<!--(.*?)-->", re.S)
DANGER_EXTS = (
    ".exe",
    ".scr",
    ".bat",
    ".cmd",
    ".com",
    ".js",
    ".vbs",
    ".wsf",
    ".hta",
    ".lnk",
    ".iso",
    ".img",
    ".html",
    ".htm",
    ".svg",
)


def _has_mixed_script_word(text: str) -> bool:
    for word in re.findall("[A-Za-z\\u0400-\\u04ff\\u0370-\\u03ff]{3,}", text):
        has_latin = bool(re.search("[A-Za-z]", word))
        has_non_latin = bool(re.search("[\\u0400-\\u04ff\\u0370-\\u03ff]", word))
        if has_latin and has_non_latin:
            return True
    return False


def _inspect_zip_bytes(data: bytes, signals: set[str]) -> None:
    if not data or not data.startswith(b"PK"):
        return
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                if info.flag_bits & 1:
                    signals.add("encrypted-zip")
                if info.filename.lower().endswith(DANGER_EXTS):
                    signals.add("zip-nested-danger")
    except Exception:
        pass


TIER1_SIGNAL_ORDER = (
    "raw-8bit-header",
    "zw-chars",
    "homoglyph",
    "entity-obfuscation",
    "large-comments",
    "encrypted-zip",
    "zip-nested-danger",
    "encrypted-pdf",
    "pdf-active-content",
    "corrupt-html",
)
PDF_ENCRYPT_RE = re.compile(b"/Encrypt\\b")
PDF_ACTIVE_RE = re.compile(b"/(?:JavaScript|JS|Launch|RichMedia|EmbeddedFile)\\b")


def _inspect_pdf_bytes(data: bytes, signals: set[str]) -> None:
    if not data or not data.lstrip().startswith(b"%PDF-"):
        return
    if PDF_ENCRYPT_RE.search(data):
        signals.add("encrypted-pdf")
    if PDF_ACTIVE_RE.search(data):
        signals.add("pdf-active-content")


def _safe_header_get(msg, name: str, default: str = "") -> str:
    try:
        val = msg.get(name, default)
        return default if val is None else str(val)
    except Exception:
        target = name.lower()
        for k, raw_v in msg.raw_items():
            if k.lower() == target:
                return str(raw_v)
        return default


def _safe_header_items(msg) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for k, raw_v in msg.raw_items():
        try:
            val = str(msg.policy.header_fetch_parse(k, raw_v))
        except Exception:
            val = str(raw_v)
        out.append((k, val))
    return out


def _collect_x_signals(
    raw_bytes: bytes, msg, md_cache: dict[int, tuple[str, str]] | None = None
) -> list[str]:
    signals: set[str] = set()
    if any((SURROGATE_RE.search(str(v)) for _, v in _safe_header_items(msg))):
        signals.add("raw-8bit-header")
    hdr_text = f"{_clean_val(_safe_header_get(msg, 'from', ''))} {_clean_val(_safe_header_get(msg, 'subject', ''))}"
    if _has_mixed_script_word(hdr_text):
        signals.add("homoglyph")
    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype, cte = (
            part.get_content_type(),
            _clean_val(_safe_header_get(part, "content-transfer-encoding", "")).lower(),
        )
        fname = (part.get_filename() or "").lower()
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes):
            continue
        if ctype in (
            "application/zip",
            "application/x-zip-compressed",
        ) or fname.endswith(".zip"):
            _inspect_zip_bytes(payload, signals)
        if ctype == "application/pdf" or fname.endswith(".pdf"):
            _inspect_pdf_bytes(payload, signals)
        if ctype in ("text/plain", "text/html"):
            content, actual = _decode_payload(payload, part.get_content_charset())
            if ZERO_WIDTH_RE.search(content) or BIDI_RE.search(content):
                signals.add("zw-chars")
            if _has_mixed_script_word(content):
                signals.add("homoglyph")
            if ctype == "text/html":
                if ENTITY_OBF_RE.search(content):
                    signals.add("entity-obfuscation")
                if any(
                    len(m.group(1)) > 200 for m in HTML_COMMENT_RE.finditer(content)
                ):
                    signals.add("large-comments")
                if md_cache is not None:
                    cleaned = ZERO_WIDTH_RE.sub("", content)
                    md_text = _compress_separators(
                        _compress_whitespace(
                            html_to_markdown(cleaned, signals).replace("\r", "").strip()
                        )
                    )
                    md_cache[id(part)] = (md_text, actual)
    return [s for s in TIER1_SIGNAL_ORDER if s in signals]


def _is_flattened_body(body: str) -> bool:
    lines = body.splitlines()
    if lines and next(iter(lines)).startswith("Generated Features:"):
        lines.pop(0)
        if not lines or lines.pop(0) != "":
            return False
    if not lines or lines.pop(0) != "1":
        return False
    if not lines or next(iter(lines)) == "":
        return True
    first_hdr = lines.pop(0)
    head, sep, _ = first_hdr.partition(":")
    return bool(sep) and head.lower() in PART_HEADERS_SET


def _wire_header_map(raw_bytes: bytes) -> dict[str, list[str]]:
    wire: dict[str, list[str]] = {}
    for raw_name, raw_val in _raw_msg_from_bytes(raw_bytes).items():
        low = raw_name.lower()
        raw_str = str(raw_val)
        if (
            low in KEEP_HEADERS_SET
            and (not low.startswith("content-"))
            and RFC2047_RE.search(raw_str)
            or low.startswith("x-wire-")
        ):
            cleaned = _clean_val(raw_str)
            if cleaned:
                wire.setdefault(low, []).append(cleaned)
    return wire


def normalize_email(raw_bytes: bytes) -> tuple[str, str]:
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    mid = _clean_val(_safe_header_get(msg, "message-id", "")) or "<no-message-id>"
    if (
        msg.get_content_type() == "text/plain"
        and (msg.get_content_charset() or "").lower() == "utf-8"
        and (
            _clean_val(_safe_header_get(msg, "content-transfer-encoding", "")).lower()
            == "8bit"
        )
    ):
        payload = msg.get_payload(decode=True)
        body = (
            (
                payload.decode("utf-8", errors="replace")
                if isinstance(payload, bytes)
                else str(msg.get_payload() or "")
            )
            .replace("\r", "")
            .strip()
        )
        if _is_flattened_body(body):
            raw_text = raw_bytes.decode("utf-8", errors="replace").replace("\r", "")
            raw_hdrs, sep, _ = raw_text.partition("\n\n")
            if sep:
                return (mid, (raw_hdrs.strip() + "\n\n" + body).strip())
    headers: list[str] = []
    wire_map = _wire_header_map(raw_bytes)
    for raw_name, val in _safe_header_items(msg):
        low = raw_name.lower()
        if low in KEEP_HEADERS_SET and (not low.startswith("content-")):
            cleaned = _clean_val(val)
            if cleaned:
                headers.append(f"{raw_name}: {cleaned}")
                if low in wire_map and wire_map[low]:
                    raw_wire = wire_map[low].pop(0)
                    if raw_wire != cleaned and f"x-wire-{low}" not in wire_map:
                        headers.append(f"X-Wire-{raw_name}: {raw_wire}")
    headers.append("Content-Type: text/plain; charset=utf-8")
    headers.append("Content-Transfer-Encoding: 8bit")
    md_cache: dict[int, tuple[str, str]] = {}
    x_sigs = _collect_x_signals(raw_bytes, msg, md_cache)
    part_blocks = _flatten_parts(msg, md_cache=md_cache)
    if x_sigs:
        part_blocks.insert(0, f"Generated Features: {' '.join(x_sigs)}")
    out_text = ("\n".join(headers) + "\n\n" + "\n\n".join(part_blocks)).strip()
    return (mid, out_text.encode("utf-8", errors="replace").decode("utf-8"))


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
        total_avail = sum(len(p) for p in pools)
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
                    drawn.extend(pool[i] for i in chosen)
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
