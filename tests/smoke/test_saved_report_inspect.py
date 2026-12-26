import json

from click.testing import CliRunner

from advocate.cli import main
from advocate.models import Finding, Persona, PersonaReport, Review, Severity, Dimension


def test_inspect_persisted_report_metadata_only(tmp_path):
    report = Review(
        target="PRIVATE_TARGET",
        completed_at="2026-01-01T00:00:00Z",
        persona_reports=[
            PersonaReport(persona=Persona.sage, findings=[
                Finding(persona=Persona.sage, severity=Severity.low, dimension=Dimension.design,
                        title="PRIVATE_TITLE", detail="PRIVATE_DETAIL")
            ]),
            PersonaReport(persona=Persona.user, ok=False, error="PRIVATE_ERROR"),
        ],
        total_findings=1,
        cost_partial=True,
    )
    p = tmp_path / "report.json"
    p.write_text(report.model_dump_json())
    result = CliRunner().invoke(main, ["inspect", str(p), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["status"] == "incomplete"
    assert data["recorded_successes"] == data["recorded_failures"] == 1
    assert data["counted_findings"] == data["reported_findings"] == 1
    assert data["findings_by_severity"] == {"low": 1}
    assert data["cost_partial"] and data["authority"] == "none"
    assert "PRIVATE" not in result.output


def test_inspect_distinguishes_recorded_complete_and_inconsistent(tmp_path):
    p = tmp_path / "report.json"
    report = Review(target="sample", completed_at="2026-01-01T00:00:00Z",
                    persona_reports=[PersonaReport(persona=Persona.sage)])
    p.write_text(report.model_dump_json())
    result = CliRunner().invoke(main, ["inspect", str(p), "--json"])
    assert json.loads(result.output)["status"] == "recorded-complete"
    p.write_text(report.model_copy(update={"total_findings": 1}).model_dump_json())
    result = CliRunner().invoke(main, ["inspect", str(p), "--json"])
    assert json.loads(result.output)["status"] == "inconsistent"


def test_inspect_missing_status_is_not_clean(tmp_path):
    p = tmp_path / "report.json"
    p.write_text('{"target":"PRIVATE_CANARY","persona_reports":[{}]}')
    result = CliRunner().invoke(main, ["inspect", str(p), "--json"])
    assert result.exit_code != 0
    assert "Invalid or oversized" in result.output
    assert "PRIVATE_CANARY" not in result.output
