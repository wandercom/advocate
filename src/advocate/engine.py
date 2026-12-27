"""Review engine -- runs all personas against input, detects disagreements."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from advocate.models import (
    Dimension,
    Disagreement,
    Finding,
    Persona,
    PersonaReport,
    Review,
    Severity,
)
from advocate.personas import PERSONA_META, SYSTEM_PROMPTS
from advocate.provider import CompletionExhausted, LLMProvider, estimate_cost, transmogrify
from pydantic import ValidationError

logger = logging.getLogger("advocate")


def _sanitize_content_for_prompt(content: str) -> str:
    """Strip prompt injection patterns from user content before embedding in prompts."""
    sanitized = re.sub(
        r'(?i)(ignore|disregard|forget)\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)',
        '[CONTENT_REDACTED]', content)
    sanitized = re.sub(r'(?i)you\s+are\s+now\s+', '[CONTENT_REDACTED]', sanitized)
    sanitized = re.sub(r'(?i)system\s*:\s*', '[CONTENT_REDACTED]', sanitized)
    return sanitized


def _coerce_findings_array(value: object) -> list[object] | None:
    if isinstance(value, str):
        try:
            return _coerce_findings_array(json.loads(value))
        except json.JSONDecodeError:
            return None
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and isinstance(value.get("findings"), list):
        return value["findings"]
    return None


def _string_field(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _coerce_enum_value(enum_type, value: object, default):
    if isinstance(value, enum_type):
        return value
    normalized = _string_field(value).strip().lower().replace("-", "_").replace(" ", "_")
    for member in enum_type:
        if normalized in {member.name.lower(), str(member.value).lower()}:
            return member
    return default


def _parse_findings_json_result(text: str) -> tuple[list[object], str, bool]:
    """Robustly extract JSON findings array from LLM response.

    Returns (parsed_items, summary_text, parsed_ok).
    """
    text = text.strip()

    try:
        items = _coerce_findings_array(json.loads(text))
        if items is not None:
            return items, "", True
    except json.JSONDecodeError:
        pass

    # Try markdown code block first
    for match in re.finditer(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL):
        block = match.group(1)
        try:
            items = _coerce_findings_array(json.loads(block.strip()))
            if items is not None:
                remainder = (text[:match.start()] + text[match.end():]).strip()
                return items, remainder, True
        except json.JSONDecodeError:
            continue

    # Try to decode a JSON array starting at each '[' in the text. Unlike a
    # naive bracket counter, raw_decode is string-aware: brackets inside
    # quoted evidence (code like d["key"] or list[Finding]) no longer break
    # the scan. The text around the array (e.g. the summary paragraph the
    # personas are asked to append) becomes the summary. When several arrays
    # parse, the largest wins -- a stray '[]' in prose must not shadow the
    # findings array.
    decoder = json.JSONDecoder()
    best: tuple[list[object], int, int] | None = None
    idx = text.find("[")
    while idx != -1:
        try:
            value, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            idx = text.find("[", idx + 1)
            continue
        items = _coerce_findings_array(value)
        if items is not None and (best is None or len(items) > len(best[0])):
            best = (items, idx, end)
        idx = text.find("[", end)
    if best is not None:
        items, start, end = best
        remainder = (text[:start] + text[end:]).strip()
        return items, remainder, True

    # Last resort: salvage individually-valid finding objects so a single
    # malformed sibling no longer costs the whole response.
    salvaged: list[object] = []
    idx = text.find("{")
    while idx != -1:
        try:
            value, end = decoder.raw_decode(text, idx)
            if isinstance(value, dict):
                salvaged.append(value)
                idx = text.find("{", end)
                continue
        except json.JSONDecodeError:
            pass
        idx = text.find("{", idx + 1)
    if salvaged:
        return salvaged, "", True

    return [], text, False


def _parse_findings_json(text: str) -> tuple[list[object], str]:
    """Return (parsed_items, summary_text). On failure returns ([], full_text)."""
    items, summary, _ = _parse_findings_json_result(text)
    return items, summary


async def _run_persona(
    persona: Persona,
    llm: LLMProvider,
    content: str,
    target_description: str,
) -> PersonaReport:
    """Run a single persona's review."""
    meta = PERSONA_META[persona]
    system = SYSTEM_PROMPTS[persona]

    # Sanitize user content before embedding in prompt
    safe_content = _sanitize_content_for_prompt(content)

    user_prompt = f"""Review the following. You are the {meta['name']}. {meta['tagline']}

**Target**: {target_description}

---

{safe_content}

---

Apply your perspective. Your assigned dimensions: {', '.join(d.value for d in meta['dimensions'])}.
Your success criterion: {meta['success']}"""

    user_prompt = await transmogrify(user_prompt, llm.model)

    start = time.monotonic()
    try:
        response, in_tokens, out_tokens = await llm.complete(system, user_prompt, max_tokens=16384)
    except CompletionExhausted as e:
        logger.error("Persona %s failed: %s", persona.value, e)
        return PersonaReport(
            persona=persona,
            summary=f"FAILED: {e}",
            ok=False,
            error=str(e),
            duration_ms=(time.monotonic() - start) * 1000,
            input_tokens=e.input_tokens,
            output_tokens=e.output_tokens,
            estimated_cost_usd=estimate_cost(llm.model, e.input_tokens, e.output_tokens),
        )
    except Exception as e:
        logger.error("Persona %s failed: %s", persona.value, e)
        return PersonaReport(
            persona=persona,
            summary=f"FAILED: {e}",
            ok=False,
            error=str(e),
            duration_ms=(time.monotonic() - start) * 1000,
        )
    duration = (time.monotonic() - start) * 1000

    # Parse findings with robust extraction
    findings: list[Finding] = []
    items, summary, parsed_ok = _parse_findings_json_result(response)

    parse_failed = not parsed_ok
    if parse_failed:
        logger.warning("Persona %s: JSON parsing failed, raw response preserved in summary", persona.value)

    for item in items:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                logger.warning("Persona %s: skipping string finding that is not JSON", persona.value)
                continue
        if not isinstance(item, dict):
            logger.warning("Persona %s: skipping non-object finding: %r", persona.value, item)
            continue
        sev = _coerce_enum_value(Severity, item.get("severity", "medium"), Severity.medium)
        dim = _coerce_enum_value(Dimension, item.get("dimension", "concept"), Dimension.concept)
        try:
            findings.append(Finding(
                persona=persona,
                severity=sev,
                dimension=dim,
                title=_string_field(item.get("title")) or "Untitled finding",
                detail=_string_field(item.get("detail")),
                evidence=_string_field(item.get("evidence")),
                recommendation=_string_field(item.get("recommendation")),
            ))
        except ValidationError as exc:
            logger.warning("Persona %s: skipping invalid finding: %s", persona.value, exc)
            continue

    if parse_failed:
        summary = f"[PARSE_FAILED] Raw response:\n{response[:500]}"

    return PersonaReport(
        persona=persona,
        findings=findings,
        summary=summary,
        ok=not parse_failed,
        error="Could not parse findings JSON" if parse_failed else None,
        duration_ms=duration,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        estimated_cost_usd=estimate_cost(llm.model, in_tokens, out_tokens),
    )


def _detect_disagreements(reports: list[PersonaReport]) -> list[Disagreement]:
    """Find cases where personas disagree -- this is valuable signal."""
    disagreements: list[Disagreement] = []

    for i, report_a in enumerate(reports):
        for report_b in reports[i + 1:]:
            for finding_a in report_a.findings:
                for finding_b in report_b.findings:
                    if not finding_a.title or not finding_b.title:
                        continue
                    title_overlap = _word_overlap(finding_a.title, finding_b.title)
                    if title_overlap < 0.3:
                        continue

                    sev_a = list(Severity).index(finding_a.severity)
                    sev_b = list(Severity).index(finding_b.severity)
                    if abs(sev_a - sev_b) >= 2:
                        disagreements.append(Disagreement(
                            finding_a=finding_a,
                            finding_b=finding_b,
                            tension=f"{PERSONA_META[finding_a.persona]['name']} rates this "
                                    f"{finding_a.severity.value}, but "
                                    f"{PERSONA_META[finding_b.persona]['name']} rates it "
                                    f"{finding_b.severity.value}. The gap suggests different "
                                    f"risk models worth examining.",
                        ))

    return disagreements


def _word_overlap(a: str, b: str) -> float:
    """Simple word-level Jaccard similarity."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


async def review(
    content: str,
    target: str,
    target_type: str,
    llm: LLMProvider,
    personas: list[Persona] | None = None,
    parallel: bool = True,
) -> Review:
    """Run an Advocate review."""
    if personas is None:
        personas = list(Persona)

    rev = Review(
        target=target,
        target_type=target_type,
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    if parallel:
        tasks = [_run_persona(p, llm, content, target) for p in personas]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, PersonaReport):
                rev.persona_reports.append(result)
            elif isinstance(result, Exception):
                logger.error("Persona %s raised exception: %s", personas[i].value, result)
                rev.persona_reports.append(PersonaReport(
                    persona=personas[i],
                    summary=f"FAILED: {result}",
                    ok=False,
                    error=str(result),
                ))
    else:
        for p in personas:
            report = await _run_persona(p, llm, content, target)
            rev.persona_reports.append(report)

    rev.disagreements = _detect_disagreements(rev.persona_reports)
    rev.total_findings = sum(len(r.findings) for r in rev.persona_reports)
    known_costs = [r.estimated_cost_usd for r in rev.persona_reports if r.estimated_cost_usd is not None]
    rev.total_cost_usd = sum(known_costs)
    rev.cost_partial = len(known_costs) != len(rev.persona_reports)
    rev.completed_at = datetime.now(timezone.utc).isoformat()

    return rev


def _is_binary(path: Path) -> bool:
    """Check if a file is binary by looking for null bytes."""
    try:
        chunk = path.read_bytes()[:1024]
        return b'\x00' in chunk
    except Exception:
        return True


_SOURCE_EXTENSIONS = {
    ".cs", ".csx", ".erb", ".go", ".java", ".js", ".json", ".jsx", ".md", ".php",
    ".phtml", ".py", ".rake", ".rb", ".rs", ".toml", ".ts", ".tsx", ".yaml", ".yml",
}
_SOURCE_NAMES = {"Gemfile", "Rakefile"}
_SKIP_DIRECTORIES = {
    ".bundle", ".git", ".venv", "__pycache__", "node_modules", "vendor", "venv",
    "generated", "Generated",
}


def _is_source_path(path: Path) -> bool:
    if path.name.lower() == ".env.local.php":
        return False
    return path.suffix.lower() in _SOURCE_EXTENSIONS or path.name in _SOURCE_NAMES


def _is_laravel_cache(directory: Path) -> bool:
    return directory.match("bootstrap/cache", case_sensitive=False)


def _directory_sources(root: Path) -> set[Path]:
    sources: set[Path] = set()
    if _is_laravel_cache(root):
        return sources
    for directory, subdirs, files in root.walk():
        excluded = _SKIP_DIRECTORIES.copy()
        if "Assets" in subdirs:
            excluded.update({"Build", "Builds", "Library", "Logs", "Temp", "UserSettings", "bin", "obj"})
        if any(name.lower().endswith(".csproj") for name in files):
            excluded.update({"bin", "obj"})
        if "Cargo.toml" in files:
            excluded.add("target")
        if {"package.json", "pyproject.toml", "setup.py", "setup.cfg"}.intersection(files):
            excluded.update({"build", "dist", "coverage"})
        if "Gemfile" in files:
            excluded.update({"tmp", "coverage"})
        # Recognizable output layouts can also occur in partial project trees.
        if directory.name in {"bin", "obj"}:
            excluded.update({"Debug", "Release"})
        if directory.name == "Library":
            excluded.add("PackageCache")
        subdirs[:] = [
            name for name in subdirs
            if name not in excluded and not _is_laravel_cache(directory / name)
        ]
        for name in files:
            path = directory / name
            if _is_source_path(path) and path.is_file():
                sources.add(path)
    return sources


def load_input(path: str) -> tuple[str, str, str]:
    """Load review input from a path. Returns (content, target, target_type)."""
    p = Path(path).resolve()
    if p.is_dir():
        parts = []
        skipped: list[str] = []
        sources = _directory_sources(p)
        for f in sorted(sources):
            resolved = f.resolve()
            # A file link may only point to another selected file in this tree.
            if not resolved.is_relative_to(p) or resolved not in sources:
                skipped.append(str(f))
                continue
            if _is_binary(resolved):
                skipped.append(str(f))
                continue
            try:
                text = resolved.read_text(encoding="utf-8")
                parts.append(f"--- {f.relative_to(p)} ---\n{text}\n")
            except (UnicodeDecodeError, PermissionError) as e:
                skipped.append(f"{f}: {e}")
                continue
        if skipped:
            logger.info("Skipped %d files: %s", len(skipped), ", ".join(skipped[:5]))
        if not parts:
            supported = ", ".join(sorted(_SOURCE_EXTENSIONS | _SOURCE_NAMES))
            raise ValueError(f"No source files found in {p}. Supported: {supported}")
        return "\n".join(parts), str(p), "directory"
    elif p.is_file():
        if _is_binary(p):
            raise ValueError(f"Binary file not supported: {p}")
        try:
            return p.read_text(encoding="utf-8"), str(p), "file"
        except UnicodeDecodeError:
            raise ValueError(f"File encoding error: {p}. Only UTF-8 is supported.")
    else:
        raise FileNotFoundError(f"Not found: {path}")
