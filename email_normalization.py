import io
import os
import random
import re
import zipfile
from email import policy
from email.parser import BytesParser
from urllib.parse import urlsplit

import ftfy
from charset_normalizer import from_bytes

WESTERN_CODEPAGES = [
    "utf-8",
    "cp850",
    "cp437",
    "latin-1",
    "iso-8859-15",
    "cp1252",
    "mac_roman",
]
FTFY_CFG = ftfy.TextFixerConfig(
    unescape_html=False,
    uncurl_quotes=False,
    fix_line_breaks=False,
    normalization="NFC",
    remove_control_chars=True,
)


def repair_mojibake(text: str, signals: set[str] | None = None) -> str:
    """Repair mojibake and strip non-whitespace Cc controls via ftfy while preserving HTML tags."""
    if not text:
        return ""
    fixed = ftfy.fix_text(text, FTFY_CFG)
    if fixed != text and signals is not None:
        signals.add("mojibake-repaired")
    return fixed


from email.headerregistry import HeaderRegistry

from html_to_markdown import InvalidInputError, convert

EMAIL_POLICY = policy.default.clone(
    header_factory=HeaderRegistry(use_default_map=False)
)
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
        s = str(val)
    except Exception:
        s = repr(val)
    if any(56448 <= ord(ch) <= 56575 for ch in s):
        raw_bytes = s.encode("utf-8", errors="surrogateescape")
        s, _ = _decode_payload(raw_bytes, None)
    collapsed = " ".join(s.split())
    return repair_mojibake(collapsed).encode("utf-8", errors="replace").decode("utf-8")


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


HTML_BYTES_CHARSET_RE = re.compile(
    b'<meta\\b[^>]*(?:charset\\s*=\\s*["\\x27]?\\s*([a-zA-Z0-9._-]+)|content\\s*=\\s*["\\x27][^"\\x27]*charset=([a-zA-Z0-9._-]+))',
    re.I,
)


def _extract_part_bytes(part) -> bytes | None:
    """Return CTE-decoded bytes, falling back to raw wire payload if CTE header lied."""
    payload = part.get_payload(decode=True)
    if isinstance(payload, bytes):
        return payload
    raw = part.get_payload(decode=False)
    if isinstance(raw, str) and raw:
        return raw.encode("latin-1", errors="surrogateescape")
    return None


def _decode_payload(
    payload: bytes | None, declared_charset: str | None
) -> tuple[str, str]:
    if not payload:
        return ("", "empty")
    candidates: list[str] = []
    for cs in (declared_charset,):
        if cs:
            cleaned = cs.strip().strip('"').strip("'").lower()
            if cleaned.startswith("3d"):
                cleaned = cleaned[2:].strip('"').strip("'")
            candidates.append(cleaned)
            if cleaned.startswith("cp-"):
                candidates.append("cp" + cleaned[3:])
    if m_meta := HTML_BYTES_CHARSET_RE.search(payload[:2048]):
        meta_raw = next((g for g in m_meta.groups() if g is not None), b"")
        if meta_raw:
            candidates.append(meta_raw.decode("ascii", errors="ignore").lower())
    if bom_enc := _detect_utf16_or_32(payload):
        candidates.append(bom_enc)
    candidates.append("utf-8")
    seen: set[str] = set()
    for enc in candidates:
        if not enc or enc in seen:
            continue
        seen.add(enc)
        try:
            text = payload.decode(enc, errors="strict")
            if "\x00" in text and enc not in (
                "utf-16",
                "utf-16-le",
                "utf-16-be",
                "utf-32",
            ):
                continue
            return (text, enc)
        except LookupError, UnicodeDecodeError:
            continue
    best = from_bytes(payload, cp_isolation=WESTERN_CODEPAGES).best()
    if best is not None:
        return (str(best), best.encoding.lower().replace("_", "-"))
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
            mime = raw_href.split(";", 1)[0] if ";" in raw_href else "data:unknown"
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
        payload = _extract_part_bytes(part)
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
            payload = _extract_part_bytes(part)
            if isinstance(payload, bytes):
                content, actual = _decode_payload(payload, declared)
                content = repair_mojibake(content, None)
            else:
                content, actual = (str(payload or ""), "none")
            content = ZERO_WIDTH_RE.sub("", content)
            if ctype == "text/html":
                content = html_to_markdown(content)
                content = repair_mojibake(content, None)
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
    "mojibake-repaired",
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
    val = msg.get(name, default)
    return default if val is None else str(val)


def _safe_header_items(msg) -> list[tuple[str, str]]:
    return [(k, str(v)) for k, v in msg.items()]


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
        payload = _extract_part_bytes(part)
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
            content = repair_mojibake(content, signals)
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
    idx = 0
    if idx < len(lines) and lines[idx].startswith("Generated Features:"):
        idx += 1
        if idx >= len(lines) or lines[idx] != "":
            return False
        idx += 1
    if idx >= len(lines) or lines[idx] != "1":
        return False
    idx += 1
    if idx >= len(lines) or lines[idx] == "":
        return True
    head, sep, _ = lines[idx].partition(":")
    return bool(sep) and head.lower() in PART_HEADERS_SET


def _wire_header_map(msg) -> dict[str, list[str]]:
    wire: dict[str, list[str]] = {}
    for raw_name, raw_val in msg.raw_items():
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
    msg = BytesParser(policy=EMAIL_POLICY).parsebytes(raw_bytes)
    mid = _clean_val(_safe_header_get(msg, "message-id", "")) or "<no-message-id>"
    if (
        msg.get_content_type() == "text/plain"
        and (msg.get_content_charset() or "").lower() == "utf-8"
        and (
            _clean_val(_safe_header_get(msg, "content-transfer-encoding", "")).lower()
            == "8bit"
        )
    ):
        payload = _extract_part_bytes(msg)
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
    wire_map = _wire_header_map(msg)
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


def read_normalized_email(raw_bytes: bytes) -> tuple[str, str]:
    text = repair_mojibake(
        raw_bytes.decode("utf-8", errors="replace").replace("\r", "").strip()
    )
    hdr_block, _, _ = text.partition("\n\n")
    mid = "<no-message-id>"
    for line in hdr_block.splitlines():
        if line.lower().startswith("message-id:"):
            val = _clean_val(line.partition(":")[2])
            if val:
                mid = val
            break
    return (mid, text)


def iter_maildir_paths(path: str, seen_inodes: set[tuple[int, int]] | None = None):
    """Recursively yield unique regular file paths under a Maildir or nested directory, skipping hardlinks."""
    if seen_inodes is None:
        seen_inodes = set()
    if os.path.isfile(path):
        if os.path.basename(path).startswith("."):
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        key = (st.st_dev, st.st_ino)
        if key not in seen_inodes:
            seen_inodes.add(key)
            yield path
        return
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            full_path = os.path.join(dirpath, fname)
            try:
                st = os.stat(full_path)
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            yield full_path


def index_maildir(
    path: str, label: int, seen_inodes: set[tuple[int, int]] | None = None
) -> list[dict]:
    return [
        {"path": p, "label": int(label)}
        for p in iter_maildir_paths(path, seen_inodes=seen_inodes)
    ]


def load_maildir(
    path: str,
    label: int,
    already_normalized: bool = False,
    seen_inodes: set[tuple[int, int]] | None = None,
) -> list[dict]:
    records = []
    errors = []
    for entry_path in iter_maildir_paths(path, seen_inodes=seen_inodes):
        try:
            with open(entry_path, "rb") as f:
                mid, text = (
                    read_normalized_email if already_normalized else normalize_email
                )(f.read())
            records.append(
                {"mid": mid, "path": entry_path, "text": text, "label": int(label)}
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            errors.append((entry_path, err))
            if err not in seen_exceptions:
                seen_exceptions.add(err)
                print(f"EXCEPTION_TODO::{err}", flush=True)
    return (records, errors)


def sample_balanced_dirs(
    ham_dirs: list[str],
    spam_dirs: list[str],
    limit: int | None,
    seed: int = 42,
    offset: int = 0,
) -> list[dict]:
    rng = random.Random(seed)
    seen_inodes: set[tuple[int, int]] = set()

    def _ordered_class(dirs: list[str], label: int) -> list[dict]:
        pools = [index_maildir(d, label, seen_inodes=seen_inodes) for d in dirs]
        for p in pools:
            rng.shuffle(p)
        out: list[dict] = []
        idx = 0
        while True:
            added = False
            for p in pools:
                if idx < len(p):
                    out.append(p[idx])
                    added = True
            if not added:
                break
            idx += 1
        return out

    ham_all = _ordered_class(ham_dirs, 0)
    spam_all = _ordered_class(spam_dirs, 1)
    balanced: list[dict] = []
    for i in range(max(len(ham_all), len(spam_all))):
        if i < len(ham_all):
            balanced.append(ham_all[i])
        if i < len(spam_all):
            balanced.append(spam_all[i])
    sliced = balanced[offset : None if limit is None else offset + limit]
    rng.shuffle(sliced)
    return sliced
