"""Offline coverage for redacted public archives and the Pages upload."""

import json
from pathlib import Path
import re
from urllib.parse import urljoin

import pytest
import yaml

from scripts.validation.build_public_site import (
    _INDEX,
    _LEGACY,
    _REPORTS,
    build_site,
    check_site,
)


ROOT = Path(__file__).resolve().parents[1]
COUNTS = (ROOT / "website/archive-counts.json").read_bytes()


@pytest.fixture
def archive_source(tmp_path):
    source = tmp_path / "website"
    source.mkdir()
    (source / "index.html").write_bytes(b"public homepage")
    counts = source / "archive-counts.json"
    counts.write_bytes(COUNTS)
    return counts


def test_pages_only_use_reviewed_counts(tmp_path, archive_source):
    private = b"<script>private_machine</script>"
    for name in ("_archive", "_reports", "website"):
        path = tmp_path / name / _LEGACY
        path.parent.mkdir(parents=True)
        path.write_bytes(private)
    build_site(tmp_path)
    build_site(tmp_path)
    site = tmp_path / "_site"
    assert {p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()} == {
        "index.html", _INDEX, *_REPORTS
    }
    for url in [*_REPORTS, _INDEX]:
        public = (site / url).read_bytes()
        assert b"Redacted" in public
        assert not any(token in public for token in (b"private_", b"GPU-", b"<script>", b"/home/"))
        destinations = {urljoin(url, href) for href in re.findall(r'href="([^"]+)"', public.decode())}
        assert destinations == {"index.html", *(_REPORTS if url == _INDEX else [_INDEX])}
    assert b"1 expected failure (XFAIL)" in (site / _LEGACY).read_bytes()
    assert b"1 skipped" in (site / "test-results/framework-compat/report.html").read_bytes()
    assert b"11 passed" in (site / "test-results/framework-compat-phase3/report.html").read_bytes()
    (site / _LEGACY).write_bytes(private)
    with pytest.raises(ValueError, match="failed review"):
        build_site(tmp_path)


@pytest.mark.parametrize("invalid", [True, -1, 1000, 1.5, "private", None, [], {}])
def test_pages_reject_non_count_data(tmp_path, archive_source, invalid):
    doc = json.loads(COUNTS)
    doc[_LEGACY]["passed"] = invalid
    archive_source.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        build_site(tmp_path)
    assert not (tmp_path / "_site").exists()


@pytest.mark.parametrize("damage", ["missing", "unexpected", "text", "duplicate", "empty", "missing_field"])
def test_pages_reject_unreviewed_records(tmp_path, archive_source, damage):
    data = json.loads(COUNTS)
    if damage == "missing":
        del data[_LEGACY]
    elif damage == "unexpected":
        data["../private.html"] = data[_LEGACY]
    elif damage == "text":
        data[_LEGACY]["header"] = "private"
    elif damage == "empty":
        data[_LEGACY] = dict.fromkeys(data[_LEGACY], 0)
    elif damage == "missing_field":
        del data[_LEGACY]["failed"]
    text = json.dumps(data)
    if damage == "duplicate":
        text = text.replace('"passed":', '"passed": 1, "passed":', 1)
    archive_source.write_text(text)
    with pytest.raises(ValueError):
        build_site(tmp_path)
    assert not (tmp_path / "_site").exists()


def test_pages_reject_linked_source_and_injected_files(tmp_path, archive_source):
    copy = archive_source.rename(tmp_path / "copy.json")
    archive_source.symlink_to(copy)
    with pytest.raises(ValueError, match="linked site input"):
        build_site(tmp_path)
    archive_source.unlink()
    copy.rename(archive_source)
    build_site(tmp_path)
    (tmp_path / "_site" / "raw.log").write_bytes(b"unreviewed")
    with pytest.raises(ValueError, match="Unexpected"):
        build_site(tmp_path)


def test_pages_checkout_only_current_source_and_publish_only_validated_directory():
    workflow = yaml.load((ROOT / ".github/workflows/pages.yml").read_text(), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["build"]["steps"]
    checkouts = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
    assert len(checkouts) == 1 and "ref" not in checkouts[0].get("with", {})
    assert checkouts[0]["with"]["persist-credentials"] == "false"
    assert workflow["jobs"]["build"]["if"] == "github.ref == 'refs/heads/main'"
    uploads = [s for s in steps if s.get("uses", "").startswith("actions/upload-pages-artifact@")]
    assert len(uploads) == 1 and uploads[0]["with"]["path"] == "_site"
    assert steps[steps.index(uploads[0]) - 1]["run"].strip() == "python3 -m scripts.validation.build_public_site"


def test_pages_rechecks_written_content_and_rejects_links(tmp_path):
    path = tmp_path / "index.html"
    data = b"/Users/" + b"private_owner/results"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="failed review"):
        check_site(tmp_path, {"index.html": data})
    with pytest.raises(ValueError, match="failed review"):
        check_site(tmp_path, {"index.html": b"public"})
    path.unlink()
    path.symlink_to(tmp_path / "private")
    with pytest.raises(ValueError, match="Linked"):
        check_site(tmp_path, {"index.html": b"public"})


@pytest.mark.parametrize("prefix", [b"", b"GPU-", b"MIG-"])
def test_pages_rejects_device_identifiers_on_the_homepage(tmp_path, prefix):
    data = prefix + b"-".join(b"a" * width for width in (8, 4, 4, 4, 12))
    (tmp_path / "index.html").write_bytes(data)
    with pytest.raises(ValueError, match="failed review"):
        check_site(tmp_path, {"index.html": data})


def test_pages_rejects_linked_upload_directory(tmp_path):
    target = tmp_path / "private"
    target.mkdir()
    (target / "index.html").write_bytes(b"public")
    site = tmp_path / "_site"
    site.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Linked"):
        check_site(site, {"index.html": b"public"})


def test_pages_rejects_personal_contact_details(tmp_path):
    data = b"machine-owner" + b"@" + b"example.invalid"
    (tmp_path / "index.html").write_bytes(data)
    with pytest.raises(ValueError, match="failed review"):
        check_site(tmp_path, {"index.html": data})
