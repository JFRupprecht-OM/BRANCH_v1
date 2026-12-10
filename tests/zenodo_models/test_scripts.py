"""Offline checks of the PowerShell transfer scripts; nothing contacts Zenodo."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "tools" / "zenodo_models"
PS1_FILES = tuple(sorted(SCRIPTS.glob("*.ps1")))
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")


def _run_powershell(command: str) -> str:
    environment = {key: value for key, value in os.environ.items() if key != "ZENODO_TOKEN"}
    completed = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(f"PowerShell failed: {completed.stderr}")
    return completed.stdout


class TransferScriptStaticTests(unittest.TestCase):
    def test_expected_scripts_exist(self) -> None:
        self.assertEqual(
            {path.name for path in PS1_FILES},
            {"ZenodoCommon.ps1", "zenodo_download.ps1", "zenodo_status.ps1", "zenodo_upload.ps1"},
        )

    def test_scripts_are_ascii_and_free_of_forbidden_operations(self) -> None:
        forbidden = (
            "/actions/publish",
            "actions/",
            "-Method Delete",
            "-X DELETE",
            "--request DELETE",
            "--location",
            "'-L'",
            "--insecure",
            "'-k'",
            "ssl-no-revoke",
            "SkipCertificateCheck",
            "ServerCertificateValidationCallback",
            "communities",
            "Write-Host $env:ZENODO_TOKEN",
            "Get-ChildItem env:",
            "Bearer $env:ZENODO_TOKEN\" -",
        )
        for path in PS1_FILES:
            raw = path.read_bytes()
            with self.subTest(path=path.name):
                raw.decode("ascii")
                text = raw.decode("ascii")
                for token in forbidden:
                    self.assertNotIn(token, text)

    def test_transfers_use_the_pinned_windows_curl_with_the_header_on_stdin(self) -> None:
        common = (SCRIPTS / "ZenodoCommon.ps1").read_text(encoding="ascii")
        self.assertIn("Join-Path $env:SystemRoot 'System32\\curl.exe'", common)
        self.assertIn("--header '@-'", common)
        self.assertIn("-MaximumRedirection 0", common)
        # A UTF-8 BOM on curl's stdin corrupts the header line (Zenodo answers 400).
        self.assertIn("[Console]::InputEncoding = $noBom", common)
        self.assertIn("New-Object System.Text.UTF8Encoding($false)", common)
        for name in ("zenodo_upload.ps1", "zenodo_download.ps1"):
            text = (SCRIPTS / name).read_text(encoding="ascii")
            with self.subTest(script=name):
                self.assertNotIn("curl.exe", text.replace("Windows curl.exe", ""))
                self.assertIn("Invoke-ZenodoCurlTransfer", text)


@unittest.skipUnless(POWERSHELL, "PowerShell is not available")
class TransferScriptPowerShellTests(unittest.TestCase):
    def test_every_script_parses_without_errors(self) -> None:
        for path in PS1_FILES:
            with self.subTest(path=path.name):
                command = (
                    "$errors = $null; "
                    f"[void][System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$null, [ref]$errors); "
                    "$errors.Count"
                )
                self.assertEqual(_run_powershell(command).strip(), "0")

    def test_pure_helpers_enforce_the_destination_rules(self) -> None:
        common = SCRIPTS / "ZenodoCommon.ps1"
        cases = {
            "ok": {"id": 23762033, "submitted": False, "state": "unsubmitted",
                   "links": {"bucket": "https://zenodo.org/api/files/30f2aea3-e125-4360-850c-6762bcbcf7ff"}},
            "published_edit": {"id": 23762033, "submitted": True, "state": "inprogress",
                               "links": {"bucket": "https://zenodo.org/api/files/x"}},
            "wrong_id": {"id": 1, "submitted": False, "state": "unsubmitted",
                         "links": {"bucket": "https://zenodo.org/api/files/x"}},
            "string_submitted": {"id": 23762033, "submitted": "false", "state": "unsubmitted",
                                 "links": {"bucket": "https://zenodo.org/api/files/x"}},
            "foreign_bucket": {"id": 23762033, "submitted": False, "state": "unsubmitted",
                               "links": {"bucket": "https://evil.example/api/files/x"}},
            "no_bucket": {"id": 23762033, "submitted": False, "state": "unsubmitted", "links": {}},
        }
        payload = json.dumps(cases).replace("'", "''")
        command = (
            f". '{common}'; "
            f"$cases = '{payload}' | ConvertFrom-Json; "
            "$result = [ordered]@{}; "
            "foreach ($p in $cases.PSObject.Properties) { $result[$p.Name] = (Test-ZenodoDraftState $p.Value '23762033').Count }; "
            "$result['md5'] = ConvertTo-ZenodoMd5 'md5:0123456789ABCDEF0123456789abcdef'; "
            "$result['segment'] = ConvertTo-ZenodoFileSegment 'zenodo_branch_models_20261029_abcd1234.zip'; "
            "$bad = @(); foreach ($n in @('../x.zip', 'a/b.zip', 'a b.zip', '')) { try { [void](ConvertTo-ZenodoFileSegment $n); $bad += 'accepted' } catch { $bad += 'refused' } }; "
            "$result['bad_segments'] = $bad; "
            "try { [void](Get-ZenodoToken); $result['token'] = 'present' } catch { $result['token'] = 'refused' }; "
            "$result | ConvertTo-Json -Compress"
        )
        result = json.loads(_run_powershell(command))
        self.assertEqual(result["ok"], 0)
        for label in ("published_edit", "wrong_id", "string_submitted", "foreign_bucket", "no_bucket"):
            with self.subTest(case=label):
                self.assertGreater(result[label], 0)
        self.assertEqual(result["md5"], "0123456789abcdef0123456789abcdef")
        self.assertEqual(result["segment"], "zenodo_branch_models_20261029_abcd1234.zip")
        self.assertEqual(result["bad_segments"], ["refused"] * 4)
        self.assertEqual(result["token"], "refused")


if __name__ == "__main__":
    unittest.main()
