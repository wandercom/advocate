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
            PersonaReport(persona=Persona.user, ok=False, error="PRIVATE_ERROR", estimated_cost_usd=None),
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


def cost_fixture(costs, total, partial):
    return Review(target="PRIVATE_TARGET", completed_at="2026-01-01T00:00:00Z",
                  persona_reports=[PersonaReport(persona=Persona.sage, estimated_cost_usd=cost)
                                   for cost in costs], total_cost_usd=total, cost_partial=partial).model_dump(mode="json")


def inspect_json(tmp_path, packet):
    p = tmp_path / "cost-report.json"
    p.write_text(json.dumps(packet))
    before = p.read_bytes()
    result = CliRunner().invoke(main, ["inspect", str(p), "--json"])
    assert p.read_bytes() == before
    assert "PRIVATE" not in result.output
    return result


def test_inspect_cost_valid_zero_known_and_partial(tmp_path):
    for costs, total, partial in (([0.0], 0.0, False), ([0.01, 0.02], 0.03, False),
                                 ([0.01, None], 0.01, True), ([None], 0.0, True)):
        result = inspect_json(tmp_path, cost_fixture(costs, total, partial))
        assert result.exit_code == 0, result.output
        summary = json.loads(result.output)
        assert summary["status"] == "recorded-complete"
        assert summary["cost_consistency"] == "consistent"
        assert summary["known_estimated_cost_usd"] == total
        assert summary["reported_estimated_cost_usd"] == total
        assert summary["cost_partial"] is partial
        assert summary["reported_cost_partial"] is partial


def test_inspect_cost_contradictions_disclosed(tmp_path):
    for costs, total, partial, actual, effective_partial in (
        ([None], 0.0, False, 0.0, True), ([0.01], 0.0, False, 0.01, False),
        ([0.01], 0.02, False, 0.01, False), ([0.0], 0.0, True, 0.0, False),
    ):
        result = inspect_json(tmp_path, cost_fixture(costs, total, partial))
        assert result.exit_code == 0, result.output
        summary = json.loads(result.output)
        assert summary["status"] == summary["cost_consistency"] == "inconsistent"
        assert summary["known_estimated_cost_usd"] == actual
        assert summary["reported_estimated_cost_usd"] == total
        assert summary["cost_partial"] is effective_partial
        assert summary["reported_cost_partial"] is partial


def test_inspect_legacy_missing_cost_is_unknown_not_zero(tmp_path):
    packet = cost_fixture([0.0], 0.0, False)
    del packet["persona_reports"][0]["estimated_cost_usd"]
    result = inspect_json(tmp_path, packet)
    summary = json.loads(result.output)
    assert summary["cost_consistency"] == "unknown"
    assert summary["known_estimated_cost_usd"] is None
    assert summary["cost_partial"] is True
    assert summary["status"] == "recorded-complete"
    assert summary["reported_estimated_cost_usd"] == 0.0
    assert summary["reported_cost_partial"] is False
    del packet["total_cost_usd"], packet["cost_partial"]
    result = inspect_json(tmp_path, packet)
    summary = json.loads(result.output)
    assert summary["reported_estimated_cost_usd"] is None
    assert summary["reported_cost_partial"] is None
    assert summary["cost_consistency"] == "unknown"
    packet["persona_reports"][0]["estimated_cost_usd"] = 0.0
    result = inspect_json(tmp_path, packet)
    summary = json.loads(result.output)
    assert summary["known_estimated_cost_usd"] == 0.0
    assert summary["cost_partial"] is True


def test_inspect_nonfinite_negative_or_overflow_cost_refuses_redacted(tmp_path):
    for costs, total in (([-0.01], 0.0), ([float("inf")], 0.0),
                         ([float("nan")], 0.0), ([1e308, 1e308], 0.0),
                         ([0.0], -0.01), ([0.0], float("inf"))):
        result = inspect_json(tmp_path, cost_fixture(costs, total, False))
        assert result.exit_code != 0
        assert "Invalid or oversized" in result.output
