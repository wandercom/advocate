"""CLI entry point for Advocate."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click


@click.group()
def main() -> None:
    """advocate -- Six-persona adversarial review engine."""


@main.command()
@click.argument("target", required=False)
@click.option("--provider", type=click.Choice(["anthropic", "openai", "gemini"]),
              default="anthropic", envvar="ADVOCATE_PROVIDER", help="LLM provider.")
@click.option("--model", default=None, envvar="ADVOCATE_MODEL", help="Override model name.")
@click.option("--persona", "-p", multiple=True,
              help="Run specific persona(s) only. Can be repeated.")
@click.option("--output", "-o", type=click.Path(), default=None,
              help="Write JSON output to file.")
@click.option("--html", type=click.Path(), default=None,
              help="Write HTML report to file.")
@click.option("--sequential", is_flag=True, default=False,
              help="Run personas sequentially instead of in parallel.")
@click.option("--no-color", is_flag=True, default=False,
              help="Disable terminal colors.")
@click.option("--stdin", "use_stdin", is_flag=True, default=False,
              help="Read input from stdin.")
def review(target: str | None, provider: str, model: str | None,
           persona: tuple[str, ...], output: str | None, html: str | None,
           sequential: bool, no_color: bool, use_stdin: bool) -> None:
    """Review a file, directory, or stdin input.

    \b
    Examples:
      advocate review src/main.py
      advocate review ./my-project/
      echo "some design doc" | advocate review --stdin
      advocate review src/auth.py -p red_team -p adversarial
    """
    async def _review() -> None:
        from advocate.engine import load_input, review as run_review
        from advocate.models import Persona
        from advocate.provider import create_provider, is_transient_error, model_error_hint
        from advocate.report import print_review, write_json, write_html

        # Load input
        if use_stdin or target is None:
            if sys.stdin.isatty() and target is None:
                click.echo("Error: provide a target path or use --stdin.", err=True)
                sys.exit(1)
            content = sys.stdin.read()
            target_name = "<stdin>"
            target_type = "stdin"
        else:
            content, target_name, target_type = load_input(target)

        if not content.strip():
            click.echo("Error: empty input.", err=True)
            sys.exit(1)

        # Truncation guard with explicit consent
        if len(content) > 200_000:
            click.echo(f"Input is {len(content):,} chars ({len(content)//1000}k). "
                        f"Will truncate to 200k for LLM context limits.", err=True)
            if sys.stdin.isatty() and not click.confirm("Continue with truncation?", default=True):
                sys.exit(0)
            content = content[:200_000] + "\n\n[... truncated ...]"

        # Persona selection
        persona_map = {p.value: p for p in Persona}
        selected: list[Persona] | None = None
        if persona:
            selected = []
            for name in persona:
                if name not in persona_map:
                    click.echo(f"Error: unknown persona '{name}'. Choose from: {list(persona_map)}", err=True)
                    sys.exit(1)
                selected.append(persona_map[name])

        # Create provider
        llm = create_provider(provider, model)
        n = len(selected) if selected else len(list(Persona))
        mode = "sequentially" if sequential else "in parallel"
        click.echo(f"Reviewing {target_name} with {n} personas ({mode}, {provider}:{llm.model})...")

        try:
            await llm.preflight()
        except Exception as exc:
            click.echo("", err=True)
            if is_transient_error(exc):
                # preflight() already retried this a couple of times with
                # backoff -- a transient error surfacing here means the API
                # is still busy, not that the model name is wrong. Report
                # that distinctly so operators don't chase a nonexistent
                # model-rejection.
                click.echo(f"REVIEW NOT STARTED: {provider} overloaded, try again", err=True)
                click.echo(f"{provider}:{llm.model} -> {exc}", err=True)
            else:
                click.echo("REVIEW NOT STARTED: model preflight failed", err=True)
                click.echo(f"{provider}:{llm.model} -> {exc}", err=True)
                click.echo(model_error_hint(provider, llm.model), err=True)
            sys.exit(2)

        # Run review
        result = await run_review(
            content=content,
            target=target_name,
            target_type=target_type,
            llm=llm,
            personas=selected,
            parallel=not sequential,
        )

        # Output
        print_review(result, color=not no_color)

        if output:
            write_json(result, Path(output))
            click.echo(f"JSON: {output}")

        if html:
            write_html(result, Path(html))
            click.echo(f"HTML: {html}")

        failed_reports = result.failed_reports()
        if failed_reports:
            click.echo(
                f"REVIEW INCOMPLETE: {len(failed_reports)}/{len(result.persona_reports)} personas failed",
                err=True,
            )
            sys.exit(2)

    asyncio.run(_review())


@main.command("inspect")
@click.argument("report", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Write metadata summary as JSON.")
def inspect_report(report: Path, as_json: bool) -> None:
    """Inspect an explicitly selected saved report without contacting a provider."""
    import json
    import math
    from collections import Counter

    from advocate.models import Review

    try:
        if not report.is_file():
            raise ValueError("not a regular file")
        with report.open("rb") as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("report too large")
        document = json.loads(raw)
        required = {"completed_at", "persona_reports", "total_findings"}
        if not isinstance(document, dict) or not required <= document.keys():
            raise ValueError("missing report fields")
        if not isinstance(document["persona_reports"], list) or any(
            not isinstance(row, dict) or not {"persona", "ok", "findings"} <= row.keys()
            for row in document["persona_reports"]
        ):
            raise ValueError("missing persona fields")
        review = Review.model_validate_json(raw, strict=True)
        reported_cost = review.total_cost_usd if "total_cost_usd" in document else None
        reported_partial = review.cost_partial if "cost_partial" in document else None
        if reported_cost is not None and (not math.isfinite(reported_cost) or reported_cost < 0):
            raise ValueError("invalid estimated cost")

        # Use explicitly recorded fields, not model defaults for older reports.
        known_costs = []
        missing_persona_cost = False
        unknown_persona_cost = False
        for raw_row, row in zip(document["persona_reports"], review.persona_reports):
            if "estimated_cost_usd" not in raw_row:
                missing_persona_cost = True
            elif row.estimated_cost_usd is None:
                unknown_persona_cost = True
            else:
                cost = row.estimated_cost_usd
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError("invalid persona estimated cost")
                known_costs.append(cost)
        known_subtotal = sum(known_costs, 0.0)
        if not math.isfinite(known_subtotal):
            raise ValueError("invalid estimated subtotal")
        missing_cost_metadata = (missing_persona_cost or reported_cost is None
                                 or reported_partial is None)
        # Definite contradictions remain inconsistent even when other metadata is missing.
        cost_conflict = (
            reported_cost is not None and (
                reported_cost < known_subtotal or
                (not missing_persona_cost and reported_cost != known_subtotal)
            )
        ) or (
            reported_partial is not None and (
                (unknown_persona_cost and not reported_partial) or
                (not missing_persona_cost and reported_partial != unknown_persona_cost)
            )
        )
        cost_consistency = (
            "inconsistent" if cost_conflict else
            "unknown" if missing_cost_metadata else "consistent"
        )
        cost_partial = unknown_persona_cost or missing_cost_metadata
        if not known_costs and missing_persona_cost:
            # The legacy record supplied no numeric persona subtotal at all.
            known_subtotal = None
    except (OSError, ValueError, RecursionError):
        # Never echo raw persisted findings or provider errors in diagnostics.
        raise click.ClickException("Invalid or oversized Advocate report.") from None

    findings = review.all_findings()
    failed = len(review.failed_reports())
    records = len(review.persona_reports)
    counted = len(findings)
    status = (
        "inconsistent" if counted != review.total_findings or cost_conflict else
        "incomplete" if failed or not records or not review.completed_at else
        "recorded-complete"
    )
    summary = {
        "schema": "advocate-saved-report-summary/1",
        "status": status,
        "persona_records": records,
        "recorded_successes": records - failed,
        "recorded_failures": failed,
        "reported_findings": review.total_findings,
        "counted_findings": counted,
        "findings_by_severity": dict(sorted(Counter(f.severity.value for f in findings).items())),
        "disagreements": len(review.disagreements),
        "cost_partial": cost_partial,
        "known_estimated_cost_usd": known_subtotal,
        "reported_estimated_cost_usd": reported_cost,
        "reported_cost_partial": reported_partial,
        "cost_consistency": cost_consistency,
        "scope": "saved-report-only",
        "authority": "none",
    }
    if as_json:
        click.echo(json.dumps(summary, sort_keys=True))
    else:
        click.echo(f"Saved report: {status}")
        click.echo(f"Persona records: {records - failed} successful, {failed} failed")
        click.echo(f"Findings: {counted} counted, {review.total_findings} reported")
        if cost_consistency != "consistent":
            subtotal = "unknown" if known_subtotal is None else str(known_subtotal)
            click.echo(f"Cost metadata: {cost_consistency}; known subtotal (USD): {subtotal}")
        click.echo("This describes recorded results only; it is not an approval or a new review.")


@main.command()
def personas() -> None:
    """List all available personas."""
    from advocate.models import Persona
    from advocate.personas import PERSONA_META

    for p in Persona:
        meta = PERSONA_META[p]
        click.echo(f"  {p.value:15s}  {meta['name']}")
        click.echo(f"  {'':15s}  {meta['tagline']}")
        click.echo(f"  {'':15s}  Success: {meta['success']}")
        click.echo(f"  {'':15s}  Dimensions: {', '.join(d.value for d in meta['dimensions'])}")
        click.echo()


if __name__ == "__main__":
    main()
