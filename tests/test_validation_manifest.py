from __future__ import annotations

import json
import gzip
import shutil
import sys
from pathlib import Path

import pytest

from fakegpu.validation import (
    MANIFEST_SCHEMA_VERSION,
    ValidationManifestError,
    load_validation_manifest,
    main,
    run_validation_manifest,
)


def _write_manifest(
    path: Path, cases: list[dict], defaults: dict | None = None
) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "defaults": defaults or {},
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_validation_manifest_expands_matrix_and_checks_json(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "name": "matrix",
                "matrix": {"value": [1, 2]},
                "command": [
                    "{python}",
                    "-c",
                    (
                        "import json,os,pathlib;"
                        "pathlib.Path(os.environ['OUT']).write_text("
                        "json.dumps(dict(value=int(os.environ['VALUE']))));"
                        "print('value=' + os.environ['VALUE'])"
                    ),
                ],
                "env": {
                    "OUT": "{report_dir}/result.json",
                    "VALUE": "{value}",
                },
                "expect": {
                    "stdout_contains": "value={value}",
                    "files_exist": "{report_dir}/result.json",
                    "json_checks": [
                        {
                            "path": "{report_dir}/result.json",
                            "pointer": "/value",
                            "op": "eq",
                            "value": "{value}",
                        }
                    ],
                },
            }
        ],
    )
    # JSON placeholders are strings. Compare against strings written by the
    # probe so the manifest remains format-agnostic.
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["cases"][0]["command"][2] = (
        "import json,os,pathlib;"
        "pathlib.Path(os.environ['OUT']).write_text("
        "json.dumps(dict(value=os.environ['VALUE'])));"
        "print('value=' + os.environ['VALUE'])"
    )
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    code, report = run_validation_manifest(
        manifest,
        report_dir=tmp_path / "report",
        strict=True,
    )
    assert code == 0
    assert report["status"] == "passed"
    assert report["counts"]["passed"] == 2
    assert [item["matrix"]["value"] for item in report["executions"]] == [1, 2]
    assert (tmp_path / "report" / "validation_report.json").is_file()
    assert (tmp_path / "report" / "validation_report.md").is_file()


def test_prerequisites_use_the_case_working_directory_and_environment(tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "manifest-python").symlink_to(sys.executable)
    (tools / "case_setting.py").write_text("VALUE = 'loaded'\n")
    manifest = _write_manifest(tmp_path / "manifest.json", [{
        "name": "local-tool",
        "env": {"CASE_SETTING": "loaded"},
        "requires": {
            "commands": ["manifest-python", "./tools/manifest-python"],
            "env": ["CASE_SETTING"],
            "python_modules": ["case_setting"],
        },
        "command": ["manifest-python", "-c",
                    "import case_setting, os; assert case_setting.VALUE == os.environ['CASE_SETTING']"],
    }], defaults={"env": {"PATH": "tools", "PYTHONPATH": "tools"}})
    code, report = run_validation_manifest(manifest, report_dir=tmp_path / "report", strict=True)
    assert code == 0
    assert report["executions"][0]["status"] == "passed"


def test_validation_manifest_skip_is_optional_or_strict(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "name": "missing",
                "command": [sys.executable, "-c", "raise SystemExit(99)"],
                "requires": {"commands": ["fakegpu-command-that-does-not-exist"]},
            }
        ],
    )
    code, report = run_validation_manifest(
        manifest,
        report_dir=tmp_path / "normal",
    )
    assert code == 0
    assert report["counts"]["skipped"] == 1

    code, report = run_validation_manifest(
        manifest,
        report_dir=tmp_path / "strict",
        strict=True,
    )
    assert code == 1
    assert report["status"] == "failed"


def test_validation_manifest_records_expectation_failure(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        f'schema_version = "{MANIFEST_SCHEMA_VERSION}"\n\n'
        "[[cases]]\n"
        'name = "failure"\n'
        f"command = [{json.dumps(sys.executable)}, \"-c\", "
        '"print(\'actual\')"]\n\n'
        "[cases.expect]\n"
        'stdout_contains = "expected"\n',
        encoding="utf-8",
    )
    code, report = run_validation_manifest(
        manifest,
        report_dir=tmp_path / "report",
    )
    assert code == 1
    result = report["executions"][0]
    assert result["status"] == "failed"
    assert "stdout does not contain" in result["failures"][0]
    assert Path(result["stdout_log"]).read_text(encoding="utf-8") == "actual\n"


def test_validation_manifest_records_command_that_cannot_start(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {"name": "ok", "command": [sys.executable, "-c", "pass"]},
            {"name": "missing", "command": ["fakegpu-no-such-binary-xyz"]},
        ],
    )
    code, report = run_validation_manifest(
        manifest,
        report_dir=tmp_path / "report",
    )
    assert code == 1
    assert [item["status"] for item in report["executions"]] == ["passed", "failed"]
    missing = report["executions"][1]
    assert missing["exit_code"] is None
    assert missing["failures"][0].startswith("command could not be started:")
    assert (tmp_path / "report" / "validation_report.json").is_file()


@pytest.mark.parametrize(
    ("case_fields", "defaults", "message"),
    [
        ({"timeout_seconds": None}, None, "timeout_seconds must be positive"),
        ({}, {"timeout_seconds": "soon"}, "defaults.timeout_seconds must be a number"),
        ({}, {"env": ["A"]}, "defaults.env must be an object"),
        ({}, {"expect": 5}, "defaults.expect must be an object"),
    ],
)
def test_validation_manifest_rejects_unusable_values_before_running(
    tmp_path: Path, case_fields: dict, defaults: dict | None, message: str
) -> None:
    marker = tmp_path / "ran"
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "name": "case",
                "command": [sys.executable, "-c", f"open({str(marker)!r}, 'w')"],
                **case_fields,
            }
        ],
        defaults,
    )
    with pytest.raises(ValidationManifestError, match=message):
        run_validation_manifest(manifest, report_dir=tmp_path / "report")
    assert not marker.exists()


def test_validation_manifest_rejects_unreadable_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"\xff\xfe{}")
    with pytest.raises(ValidationManifestError, match="cannot read manifest"):
        load_validation_manifest(manifest)


def test_validation_manifest_records_non_numeric_expectations(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "name": "case",
                "command": [sys.executable, "-c", "pass"],
                "expect": {"exit_code": "zero", "duration_seconds_max": "soon"},
            }
        ],
    )
    code, report = run_validation_manifest(manifest, report_dir=tmp_path / "report")
    assert code == 1
    assert report["executions"][0]["failures"] == [
        "expect.exit_code must be an integer",
        "expect.duration_seconds_max must be a number",
    ]
    assert (tmp_path / "report" / "validation_report.json").is_file()


def test_validation_manifest_dry_run_and_case_selection(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {"name": "one", "command": [sys.executable, "-c", "pass"]},
            {"name": "two", "command": [sys.executable, "-c", "pass"]},
        ],
    )
    code, report = run_validation_manifest(
        manifest,
        report_dir=tmp_path / "report",
        selected_cases=["two"],
        dry_run=True,
    )
    assert code == 0
    assert report["counts"]["dry_run"] == 1
    assert report["executions"][0]["case"] == "two"


def test_validation_manifest_rejects_unknown_placeholder(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [
            {
                "name": "bad-placeholder",
                "command": [sys.executable, "-c", "{missing}"],
            }
        ],
    )
    with pytest.raises(ValidationManifestError, match="unknown manifest placeholder"):
        run_validation_manifest(manifest, report_dir=tmp_path / "report")


@pytest.mark.parametrize("compressed", [False, True])
def test_validation_cli_json_output(tmp_path: Path, capsys, compressed: bool) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.json",
        [{"name": "ok", "command": [sys.executable, "-c", "pass"]}],
    )
    if compressed:
        packed = tmp_path / "manifest.json.gz"
        packed.write_bytes(gzip.compress(manifest.read_bytes()))
        manifest = packed
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--report-dir",
                str(tmp_path / "report"),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"


def test_invalid_compressed_manifest_keeps_public_error_type(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json.gz"
    manifest.write_bytes(gzip.compress(b"{invalid"))
    with pytest.raises(ValidationManifestError, match="cannot parse"):
        load_validation_manifest(manifest)


@pytest.mark.parametrize("case", [
    "llm-attention-architecture",
    "speculative-serving-calibration",
    "vllm-runtime-budget",
    "diffusion-local-architecture",
])
def test_research_fixtures_can_reuse_report_directory(tmp_path: Path, case: str) -> None:
    pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    manifest = root / "tests" / "data" / "research_validation.yaml"
    for _ in range(2):
        code, report = run_validation_manifest(
            manifest, report_dir=tmp_path / "report", selected_cases=[case], strict=True,
        )
        failures = [(item["id"], item["failures"]) for item in report["executions"]]
        assert code == 0, failures
        assert report["counts"]["passed"] > 0
        assert report["counts"]["failed"] == 0


def test_builtin_smoke_runtime_query_matches_loaded_catalog(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    code, report = run_validation_manifest(
        root / "tests" / "data" / "validation_smoke.yaml",
        report_dir=tmp_path / "report",
        selected_cases=["runtime-query"],
        strict=True,
    )
    assert code == 0, [item["failures"] for item in report["executions"]]
    assert report["counts"]["passed"] == 1


def test_checked_in_yaml_manifest_loads() -> None:
    pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    smoke_manifest = load_validation_manifest(
        root / "tests" / "data" / "validation_smoke.yaml"
    )
    assert {case["name"] for case in smoke_manifest["cases"]} == {
        "allocator-api",
        "profile-doctor",
        "runtime-query",
        "workspace-catalog",
    }
    research_manifest = load_validation_manifest(
        root / "tests" / "data" / "research_validation.yaml"
    )
    assert {case["name"] for case in research_manifest["cases"]} == {
        "calibration-reliability",
        "diffusion-generation",
        "diffusion-local-architecture",
        "diffusion-shape-optimizations",
        "distributed-training-plan",
        "heterogeneous-serving-request-set",
        "kv-cache-allocation",
        "llm-attention-architecture",
        "online-serving-kv-pool",
        "speculative-serving-calibration",
        "vllm-runtime-budget",
    }


@pytest.mark.skipif(
    shutil.which("python3") is None,
    reason="python3 command unavailable",
)
def test_validation_manifest_schema_accepts_example() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    schema = json.loads(
        (root / "schemas" / "validation_manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    for manifest_name in (
        "validation_smoke.yaml",
        "research_validation.yaml",
    ):
        manifest = yaml.safe_load(
            (root / "tests" / "data" / manifest_name).read_text(
                encoding="utf-8"
            )
        )
        jsonschema.validate(manifest, schema)
