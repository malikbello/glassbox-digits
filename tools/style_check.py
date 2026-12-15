"""House style gate: no em dashes in sources, docs or the built page."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EM = chr(0x2014)
files = [p for d in ("web", "tools", "test", "film", "dist") for p in (ROOT / d).rglob("*")
         if p.is_file() and p.suffix in {".py", ".js", ".cjs", ".html", ".md"} and "plates" not in p.parts]
files.append(ROOT / "README.md")
bad = [str(p.relative_to(ROOT)) for p in files if EM in p.read_text(encoding="utf-8")]
if bad:
    sys.exit("em dash found in: " + ", ".join(bad))
print(f"style ok: {len(files)} files, no em dashes")
