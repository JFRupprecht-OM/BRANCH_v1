# Zenodo snapshot of the promoted models

This tool builds the Zenodo folder of the four promoted models (owner decisions
D33, D37, D44, D46) as one reproducible ZIP, moves it to and from a private,
never-published Zenodo draft, and installs a downloaded snapshot into the
model cache. The transfer scripts follow the owner's skill
`zenodo-private-backup` (v2).

| Step | Command | Writes |
|---|---|---|
| Build | `python -m tools.zenodo_models build --output-dir DIR` | `DIR/zenodo_branch_models_<date>_<sha8>.zip` and `.zip.json` |
| Check the draft | `tools/zenodo_models/zenodo_status.ps1 -DraftId ID` | nothing |
| Upload | `tools/zenodo_models/zenodo_upload.ps1 -ZipPath ZIP -DraftId ID` | one file in the draft; a journal beside the ZIP |
| Download | `tools/zenodo_models/zenodo_download.ps1 -DraftId ID -RemoteName NAME -OutputPath ZIP` | `ZIP` and its journal |
| Install | `python -m branch.models import-snapshot ZIP` | the content-addressed model cache |

## Snapshot layout

```text
zenodo_branch_models_<YYYYMMDD>/
  README.md            overview, licence, checksum and install instructions
  LICENSE              copyright line + CC BY-NC 4.0 legal code (CC-BY-NC-4.0.txt, SHA-256 pinned)
  SHA256SUMS.txt       sha256sum format, every other file
  models/<alias>/      age-default, bud-default, seg-default, seg-soma-default
    model.safetensors          byte copy of the registry-cached artifact
    release_record.json        byte copy of the registry-pinned release record
    runtime_specification.json model/inference/post-processing contracts (informational)
    README.md                  model card generated from the registry and the release record
```

The build verifies each cached artifact (`inspect_artifact`, clean converter),
loads each release record through `load_promotion_record`, and re-hashes the
model bytes while it streams them into the archive. Entries are stored
uncompressed, sorted, and stamped with the release date, so the same inputs,
date and Python minor version give the same ZIP bytes. Nothing is overwritten;
the output directory may not lie inside the model cache. The licensor line is
the author list of `Development_Method_Revtex/main.tex` (owner decision
2026-10-29; a test keeps them in agreement).

The release records are copied unchanged, so their `publication` blocks still
describe the state when they were frozen; the READMEs say so. The registry
`url` fields stay `null`: a ZIP in a private draft cannot serve
`python -m branch.models fetch`, which needs an unauthenticated URL serving the
exact safetensors bytes. Use `import-snapshot` instead.

## Token and safety rules

- Create a personal access token at
  https://zenodo.org/account/settings/applications/tokens/new/ with
  `deposit:write` only (no `deposit:actions`).
- Set it for the current PowerShell process only, from a hidden prompt, and run
  the scripts (or start Claude Code) from that window:

  ```powershell
  $sec = Read-Host -AsSecureString "Zenodo token"
  $env:ZENODO_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
  Remove-Variable sec
  ```

  Never type the token into a command, a file or a chat, and never store it as
  a user or machine environment variable. Revoke it when the transfer is done.
- The scripts send the token only to `https://zenodo.org`, through
  `%SystemRoot%\System32\curl.exe` with the header on standard input
  (`--header @-`) or `Invoke-RestMethod -MaximumRedirection 0`. Redirects are
  not followed and TLS verification stays on.
- Before every transfer the draft must be the exact ID, `submitted` must be
  the boolean `false`, `state` must be `unsubmitted`, and `links.bucket` must
  be on `https://zenodo.org/api/files/`.
- The upload refuses an existing remote name and checks again right before the
  PUT, because the legacy bucket PUT replaces a file of the same name. It never
  creates a draft, publishes, submits to a community, changes sharing, deletes
  or retries. After the PUT it compares Zenodo's size and MD5 with the local
  file. On any failure it stops; clean-up of a partial remote file is done by
  the owner in the Zenodo web page.
- The download writes `<OutputPath>.part`, checks size and MD5 (and SHA-256
  with `-ExpectedSha256`), then renames without overwriting. It never extracts.
- A 2.4 GB transfer can outlast a 10-minute agent tool call: start it as a
  detached process with logs, and wait for it.

## Installing a downloaded snapshot

```powershell
python -m branch.models import-snapshot C:\path\zenodo_branch_models_20261029_838a9345.zip
python -m branch.models verify age-default
```

`import-snapshot` reads the ZIP (or an extracted folder) without extracting it,
checks every file against `SHA256SUMS.txt`, every release record and model
against the registry, and installs each model through the same lock, staging,
inspection, clean-converter and atomic-rename path as `fetch`. A conflicting
cached file is quarantined and the import stops. Use the top-level
`--registry` and `--model-root` options to target another cache.
