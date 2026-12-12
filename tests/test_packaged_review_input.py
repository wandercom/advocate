"""Observe Advocate's installed console entry point at the offline Anthropic boundary."""

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest


# Only the external SDK is substituted. Record the actual message bodies the CLI
# delivers, and return an empty review so every request in the invocation is seen.
_SDK = """
import json
import os
from types import SimpleNamespace

def _record(messages: object, system: object) -> SimpleNamespace:
    with open(os.environ["REVIEW_RECORD"], "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"messages": messages, "system": system}) + "\\n")
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"findings": []}')],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )

class Anthropic:
    def __init__(self, **options: object) -> None:
        self.messages = self

    def create(self, *, messages: object, system: object = None, **options: object) -> SimpleNamespace:
        return _record(messages, system)

class AsyncAnthropic(Anthropic):
    async def create(self, *, messages: object, system: object = None, **options: object) -> SimpleNamespace:
        return _record(messages, system)
"""


def _review(tmp_path: Path, cwd: Path, target: str, stdin: str = "") -> str:
    cli = shutil.which("advocate", path=sysconfig.get_path("scripts"))
    assert cli, "Install the Advocate wheel in the environment running pytest"
    sdk = tmp_path / "offline-sdk"
    sdk.mkdir()
    (sdk / "anthropic.py").write_text(_SDK, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    record = tmp_path / "requests.jsonl"
    result = subprocess.run(
        [cli, "review", target, "--provider", "anthropic", "--persona", "red_team"],
        input=stdin,
        text=True,
        capture_output=True,
        timeout=20,
        cwd=cwd,
        env={
            "HOME": str(home),
            "PATH": os.defpath,
            "PYTHONPATH": str(sdk),
            "PYTHONNOUSERSITE": "1",
            "ANTHROPIC_API_KEY": "offline-test-value",
            "REVIEW_RECORD": str(record),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert record.is_file(), "The CLI did not deliver any messages to the reviewer"
    return record.read_text(encoding="utf-8")


def _write(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def test_mixed_directory_sends_app_source_and_excludes_unreviewable_content(tmp_path: Path) -> None:
    """A missing stack drops a source marker. A broad walk leaks an excluded marker."""
    project = tmp_path / "project"
    _write(project, "Cargo.toml", '[package]\nname = "reports"\nversion = "0.1.0"\nedition = "2021"')
    sources = {
        "app/service.php": '<?php function invoice() { return "MARKER"; }',
        "app/Controllers/Receipt.PHp": '<?php const RECEIPT = "MARKER";',
        "app/models/quote.rb": 'class Quote; LABEL = "MARKER"; end',
        "lib/schedule.RB": 'SCHEDULE = "MARKER"',
        "Gemfile": 'gem "MARKER"',
        "Rakefile": 'task :report do; puts "MARKER"; end',
        "Assets/Player.cs": 'class Player { public string Label = "MARKER"; }',
        "Assets/World.Cs": 'class World { public string Label = "MARKER"; }',
        "web/view.ts": 'export const label = "MARKER";',
        "tools/report.py": 'label = "MARKER"',
        "src/lib.rs": 'pub const LABEL: &str = "MARKER";',
        "cmd/main.go": 'package main\nconst label = "MARKER"\nfunc main() {}',
        "src/bin/summarize.rs": 'fn main() { println!("MARKER"); }',
        "index.php": '<?php echo "MARKER";',
        "bootstrap/app.php": '<?php return new App("MARKER");',
    }
    included = {}
    for index, (name, source) in enumerate(sources.items()):
        marker = f"appmarker{index:02d}end"
        included[name] = marker
        _write(project, name, source.replace("MARKER", marker))
    excluded = {
        "misc/unknown.opaque": "UnsupportedPayload",
        "config/credentials": "ExtensionlessSettingsPayload",
        ".env": "PrivateSettingValue",
        "vendor/bundle/gems/helper/lib/init.rb": "ThirdPartyBundleInit",
        "vendor/composer/loader.php": "ComposerVendorAutoload",
        "Library/PackageCache/package/Runtime.cs": "UnityCachedSource",
        "obj/Debug/App.AssemblyInfo.cs": "GeneratedAssemblyInfo",
        "node_modules/library/index.ts": "InstalledLibrarySource",
    }
    for name, marker in excluded.items():
        _write(project, name, marker)
    _write(project, ".env.local.php", "<?php return ['APP_ENV' => 'LocalEnvironmentOnly'];")
    _write(
        project,
        "bootstrap/cache/config.php",
        "<?php return ['app' => ['name' => 'CompiledAppNameOnly']];",
    )
    _write(
        project,
        "bootstrap/cache/services.php",
        "<?php return ['providers' => ['CachedExampleProvider'], 'eager' => ['CachedExampleProvider'], "
        "'deferred' => [], 'when' => []];",
    )
    (project / "web" / "library.ts").symlink_to("../node_modules/library/index.ts")
    (project / "Assets" / "packed.cs").write_bytes(b"\x00\xffBinaryAssetPayload")
    _write(project, "tools/packed.py", 'label = "Utf8NulPayload"\x00')
    outside = tmp_path / "private.py"
    outside.write_text("OutsideProjectPayload", encoding="utf-8")
    (project / "app" / "linked.py").symlink_to(outside)

    messages = _review(tmp_path, tmp_path, str(project))
    missing = [name for name, marker in included.items() if marker not in messages]
    forbidden = {
        **excluded,
        ".env.local.php": "LocalEnvironmentOnly",
        "bootstrap/cache/config.php": "CompiledAppNameOnly",
        "bootstrap/cache/services.php": "CachedExampleProvider",
        "Assets/packed.cs": "BinaryAssetPayload",
        "tools/packed.py": "Utf8NulPayload",
        "app/linked.py": "OutsideProjectPayload",
    }
    leaked = [name for name, marker in forbidden.items() if marker in messages]
    assert not (missing or leaked), f"Missing sources: {missing}\nSent excluded inputs: {leaked}"


@pytest.mark.parametrize("mode", ["file", "stdin", "patch-file"])
def test_direct_input_sends_only_the_selected_content(tmp_path: Path, mode: str) -> None:
    """Explicit source and patch inputs must reach review without sweeping in siblings."""
    folder = tmp_path / "work"
    _write(folder, "neighbor.py", "NeighborOnlyValue")
    if mode == "file":
        marker = "SelectedRubySource"
        target = folder / "report.rb"
        _write(folder, target.name, f"puts '{marker}'")
        messages = _review(tmp_path, folder, str(target))
    else:
        marker = "ChangedByPatch"
        patch = (
            "diff --git a/report.rb b/report.rb\n--- a/report.rb\n+++ b/report.rb\n"
            f"@@ -1 +1 @@\n-old\n+{marker}\n"
        )
        if mode == "stdin":
            messages = _review(tmp_path, folder, "--stdin", patch)
        else:
            target = folder / "changes.opaque"
            target.write_text(patch, encoding="utf-8")
            messages = _review(tmp_path, folder, str(target))
    assert marker in messages
    assert "NeighborOnlyValue" not in messages
