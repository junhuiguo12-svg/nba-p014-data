"""Automatic version bumping helper for NBA P-014 HTML dashboards."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from scripts.config import CHICAGO_TZ, DATA_DIR

VERSIONS_FILE = DATA_DIR / "html_versions.json"


def _load_versions(path: Path = VERSIONS_FILE) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _inc_minor(ver: str) -> str:
    m = re.fullmatch(r"v?(\d+)\.(\d+)", ver.strip())
    if not m:
        return "v1.1"
    major, minor = int(m.group(1)), int(m.group(2))
    return f"v{major}.{minor + 1}"


def next_version(key: str, default: str = "v1.0", path: Path = VERSIONS_FILE) -> tuple[str, str]:
    """Increment and persist version for a named HTML artifact. Returns (version, updated_cst)."""
    versions = _load_versions(path)
    prev = versions.get(key, {}).get("version")
    new_ver = _inc_minor(prev) if prev else default
    updated_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST")
    versions[key] = {"version": new_ver, "updated_cst": updated_cst}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
    return new_ver, updated_cst


def bump_html_badge(html_path: Path, key: str = "tracker.html") -> tuple[str, str]:
    """Auto-bump the version badge inside an existing HTML file (e.g. tracker.html).

    Looks for:
      - `<!-- VERSION: vX.Y -->`
      - `<span class="ver-badge" id="appVersion">vX.Y</span>`
      - `id="appVersionMeta">...`
    """
    text = html_path.read_text(encoding="utf-8")
    m = re.search(r"<!--\s*VERSION:\s*(v\d+\.\d+)\s*-->", text)
    if m:
        new_ver = _inc_minor(m.group(1))
    else:
        new_ver, _ = next_version(key, default="v2.0")

    updated_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST")

    # Persist in central registry too
    versions = _load_versions()
    versions[key] = {"version": new_ver, "updated_cst": updated_cst}
    VERSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    VERSIONS_FILE.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")

    text = re.sub(
        r"<!--\s*VERSION:\s*v\d+\.\d+\s*-->",
        f"<!-- VERSION: {new_ver} -->",
        text,
        count=1,
    )
    text = re.sub(
        r'(<span class="ver-badge" id="appVersion">)v\d+\.\d+(</span>)',
        rf"\g<1>{new_ver}\g<2>",
        text,
        count=1,
    )
    meta_label = (
        f"Version {new_ver} · Updated {updated_cst}"
        if key.endswith("_en.html")
        else f"版本 {new_ver} · 更新于 {updated_cst}"
    )
    text = re.sub(
        r'(<div class="ver-meta" id="appVersionMeta">).*?(</div>)',
        rf"\g<1>{meta_label}\g<2>",
        text,
        count=1,
    )
    html_path.write_text(text, encoding="utf-8")
    return new_ver, updated_cst


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m scripts.html_version <path/to/file.html>")
        raise SystemExit(1)
    target = Path(sys.argv[1])
    ver, ts = bump_html_badge(target, key=target.name)
    print(f"Bumped {target} -> {ver} ({ts})")
