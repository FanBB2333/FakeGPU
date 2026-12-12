"""Build public Pages from a reviewed homepage and historical counts alone.

The archive is frozen. Never fetch raw reports, logs or artifacts at build
time. Keep the original and review-copy digests in separate private records.
"""

from __future__ import annotations

import json
from pathlib import Path
import posixpath
import re

from .check_release_privacy import check_payload


_DEVICE_UUID = re.compile(rb"[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}", re.I)
_EMAIL = re.compile(rb"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")


# Only reviewed URLs and titles are used. The archive stores counts only.
_INDEX = "test-results/index.html"
_LEGACY = "test/report.html"
_REPORTS = {
    _LEGACY: "Archived test run",
    "test-results/framework-compat/report.html": "Framework compatibility",
    "test-results/framework-compat-phase3/report.html": "Framework compatibility, phase 3",
    "test-results/peak-vram-check/report.html": "Peak memory checks",
    "test-results/precommit/report-2.11.0.html": "Pre-commit checks for PyTorch 2.11.0",
    "test-results/torch-patch-matrix/report.html": "PyTorch compatibility matrix",
    **{
        f"test-results/torch-patch-matrix/{version}/report.html": f"PyTorch {version}"
        for version in (
            "2.6.0-pilot", "2.6.0-afterfix", "2.6.0", "2.7.1", "2.8.0", "2.9.1",
            "2.10.0", "2.11.0", "2.11.0-rerun", "2.11.0-rerun2",
        )
    },
}


_FIELDS = {"passed", "failed", "skipped", "xfailed"}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate report field")
    return obj


def _load_counts(data: bytes) -> dict[str, dict[str, int]]:
    counts = json.loads(data, object_pairs_hook=_unique_object)
    if not isinstance(counts, dict) or counts.keys() != _REPORTS.keys():
        raise ValueError("Unexpected archive URLs")
    for row in counts.values():
        if (
            not isinstance(row, dict) or row.keys() != _FIELDS
            or any(type(n) is not int or not 0 <= n <= 999 for n in row.values())
            or not sum(row.values())
        ):
            raise ValueError("Invalid report counts")
    return counts


_REVIEW_STYLE = """
body{max-width:52rem;margin:clamp(2rem,6vw,5rem) auto;padding:0 1rem;
    font:1rem/1.6 system-ui;background:#f3eee6;color:#2e2925}
h1{font:400 clamp(2rem,6vw,3.25rem)/1.1 Georgia,serif;margin:.75rem 0 2rem}
h2{font-size:1.1rem}
small,a{color:#4f6377;font-weight:600}
a{text-underline-offset:.2em}
a:focus-visible{outline:2px solid;outline-offset:.2rem}
ul{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr));
    gap:.6rem;padding:0;list-style:none}
li{background:#faf6f0;border:1px solid #d0c5b5;border-radius:.8rem;padding:1rem}
li a{display:block}
footer{font-size:.95rem;border-top:1px solid #d0c5b5;margin-top:2rem;padding-top:1rem}
@media(prefers-color-scheme:dark){
    body{background:#1d1a18;color:#ede6dc}li{background:#262220}
    li,footer{border-color:#4a423d}small,a{color:#9fb2c2}}
"""


def _page(url: str, title: str, body: str) -> bytes:
    home = posixpath.relpath("index.html", posixpath.dirname(url))
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>FakeGPU · {title}</title>"
        f"<style>{_REVIEW_STYLE}</style>"
        f'<header><a href="{home}">← FakeGPU home</a></header>'
        "<main><p><small>Redacted historical review copy</small></p>"
        f"<h1>{title}</h1>{body}</main>"
        "<footer>These results describe archived runs only. "
        "Original logs and machine details are withheld.</footer></html>\n"
    ).encode()


def _review_copy(url: str, counts: dict[str, int]) -> bytes:
    heading = "<h2>Reported tests</h2>"
    if not url.startswith("test-results/framework-compat"):
        heading = "<h2>Displayed status rows</h2><p>Includes both suite summaries and individual rows.</p>"
    expected = "expected failure" if counts["xfailed"] == 1 else "expected failures"
    index = posixpath.relpath(_INDEX, posixpath.dirname(url))
    return _page(
        url,
        _REPORTS[url],
        f"{heading}<ul><li>{counts['passed']} passed</li>"
        f"<li>{counts['failed']} failed</li><li>{counts['skipped']} skipped</li>"
        f"<li>{counts['xfailed']} {expected} (XFAIL)</li></ul>"
        f'<p><a href="{index}">All archived summaries</a></p>',
    )


def _read(root: Path, name: str) -> bytes:
    path = root / name
    if root.is_symlink() or path.resolve() != root.resolve() / name or not path.is_file():
        raise ValueError("Missing or linked site input")
    return path.read_bytes()


def check_site(site: Path, expected: dict[str, bytes]) -> None:
    """Check the exact directory handed to the upload action."""
    if site.is_symlink():
        raise ValueError("Linked Pages output")
    files = set()
    for path in site.rglob("*"):
        if path.is_symlink():
            raise ValueError("Linked Pages output")
        if path.is_dir():
            continue
        name = path.relative_to(site).as_posix()
        if name not in expected or not path.is_file():
            raise ValueError("Unexpected Pages file")
        data = path.read_bytes()
        if (
            data != expected[name] or check_payload(name, data)
            or _DEVICE_UUID.search(data) or _EMAIL.search(data)
        ):
            raise ValueError("Pages content failed review")
        files.add(name)
    if files != expected.keys():
        raise ValueError("Incomplete Pages output")


def build_site(root: Path) -> None:
    site = root / "_site"
    pages = {"index.html": _read(root / "website", "index.html")}
    counts = _load_counts(_read(root / "website", "archive-counts.json"))
    links = "".join(
        f'<li><a href="{posixpath.relpath(url, "test-results")}">{title}</a></li>'
        for url, title in _REPORTS.items()
    )
    for url in _REPORTS:
        pages[url] = _review_copy(url, counts[url])
    pages[_INDEX] = _page(_INDEX, "Archived test reports", f"<ul>{links}</ul>")
    # A repeated build may reuse an identical site. Never overwrite or adopt
    # unreviewed files or links that happen to be present at the upload path.
    if not site.exists():
        site.mkdir()
        for name, data in pages.items():
            target = site / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
    check_site(site, pages)
    print(f"Reviewed {len(pages)} public pages.")


if __name__ == "__main__":
    build_site(Path.cwd())
