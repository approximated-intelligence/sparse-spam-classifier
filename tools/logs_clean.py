import re
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TQDM_RE = re.compile(r"^\s*\d+%\|.*$")


def clean_text(raw: str) -> str:
    out_lines: list[str] = []
    for chunk in raw.splitlines():
        final_seg = ANSI_RE.sub("", chunk.rsplit("\r", 1)[-1]).strip()
        if not final_seg or TQDM_RE.match(final_seg):
            continue
        out_lines.append(final_seg)
    return "\n".join(out_lines) + "\n"


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        sys.stdout.write(clean_text(sys.stdin.read()))
        return
    for p in paths:
        cleaned = clean_text(p.read_text(encoding="utf-8", errors="replace"))
        out_path = p.with_suffix(".clean.log")
        out_path.write_text(cleaned, encoding="utf-8")
        print(f"Wrote {out_path} ({len(cleaned.splitlines())} lines)")


if __name__ == "__main__":
    main()
