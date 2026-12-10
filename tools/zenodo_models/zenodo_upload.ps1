<#
.SYNOPSIS
Upload one ZIP into an existing private, never-published Zenodo draft and verify it.

.DESCRIPTION
Follows the owner's skill "zenodo-private-backup" (v2), upload procedure:
local size + MD5 -> exact draft checks (id, submitted false, state "unsubmitted",
bucket on https://zenodo.org) -> file list; refuse an existing name and the
100-file / 100 GB limits -> re-list just before the PUT (Zenodo's legacy bucket
PUT replaces a file of the same name) -> PUT the bytes with the Windows curl.exe,
header on stdin -> re-list and compare size and MD5.
Never creates a draft, never publishes, shares, deletes or retries. A journal
with non-secret facts only is written next to the ZIP.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File tools\zenodo_models\zenodo_upload.ps1 -ZipPath C:\path\zenodo_branch_models_20261029_abcd1234.zip -DraftId 23762033
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ZipPath,
    [Parameter(Mandatory = $true)][string]$DraftId,
    [string]$RemoteName,
    [string]$JournalDirectory
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ZenodoCommon.ps1')

$started = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$local = Get-ZenodoLocalDigest $ZipPath
if (-not $local.path.EndsWith('.zip', [StringComparison]::OrdinalIgnoreCase)) { throw "$($local.path) is not a .zip file" }
if ([string]::IsNullOrEmpty($RemoteName)) { $RemoteName = Split-Path -Leaf $local.path }
$segment = ConvertTo-ZenodoFileSegment $RemoteName
if ([string]::IsNullOrEmpty($JournalDirectory)) { $JournalDirectory = Split-Path -Parent $local.path }
$journalPath = Join-Path $JournalDirectory "$RemoteName.upload-$started.json"
$responsePath = Join-Path $JournalDirectory "$RemoteName.upload-$started.response.json"
if ((Test-Path -LiteralPath $journalPath) -or (Test-Path -LiteralPath $responsePath)) { throw 'Journal files already exist; not overwritten' }

$journal = [ordered]@{
    schema_version = 'branch.zenodo-transfer-journal/v1'
    operation      = 'upload'
    started_utc    = $started
    draft_id       = $DraftId
    remote_name    = $RemoteName
    local          = $local
    curl           = Get-ZenodoCurlVersion
    result         = 'failed'
}
try {
    $draft = Get-ZenodoDraft $DraftId
    $bucket = [string]$draft.links.bucket
    $journal.draft_title = [string]$draft.metadata.title
    $journal.bucket_path = ([Uri]$bucket).AbsolutePath

    $before = ConvertTo-ZenodoFileRows (Get-ZenodoFiles $DraftId)
    $journal.files_before = $before
    if (@($before | Where-Object { $_.filename -eq $RemoteName }).Count -gt 0) {
        throw "Draft $DraftId already holds '$RemoteName'; choose a new name. Nothing was replaced."
    }
    $usedBytes = [int64]0
    foreach ($row in $before) { $usedBytes += $row.filesize }
    if ($before.Count + 1 -gt $script:ZenodoMaxFiles -or $usedBytes + $local.bytes -gt $script:ZenodoMaxBytes) {
        throw "Upload would exceed the conservative limit of $($script:ZenodoMaxFiles) files / $($script:ZenodoMaxBytes) bytes"
    }

    # The legacy bucket PUT replaces an existing key, so check once more right before it.
    $again = ConvertTo-ZenodoFileRows (Get-ZenodoFiles $DraftId)
    if (@($again | Where-Object { $_.filename -eq $RemoteName }).Count -gt 0) {
        throw "'$RemoteName' appeared in draft $DraftId during the upload preparation; stopping."
    }
    [void](Get-ZenodoDraft $DraftId)

    $target = "$bucket/$segment"
    [void](Assert-ZenodoUrl $target '/api/files/')
    $journal.put_started_utc = (Get-Date).ToUniversalTime().ToString('o')
    $code = Invoke-ZenodoCurlTransfer @(
        '--header', 'Content-Type: application/octet-stream',
        '--upload-file', $local.path,
        '--connect-timeout', '30',
        '--speed-limit', '1', '--speed-time', '900',
        '--output', $responsePath,
        '--write-out', '%{http_code}',
        $target
    )
    $journal.put_finished_utc = (Get-Date).ToUniversalTime().ToString('o')
    $journal.put_http_code = $code
    if ($code -ne '200' -and $code -ne '201') {
        throw "PUT returned HTTP $code; stopping without retry. Re-list the draft before any further action."
    }

    $after = ConvertTo-ZenodoFileRows (Get-ZenodoFiles $DraftId)
    $journal.files_after = $after
    $match = @($after | Where-Object { $_.filename -eq $RemoteName })
    if ($match.Count -ne 1) { throw "'$RemoteName' is not listed exactly once after the upload" }
    $remote = $match[0]
    $journal.remote = $remote
    if ($remote.filesize -ne $local.bytes) { throw "Size mismatch: Zenodo $($remote.filesize), local $($local.bytes)" }
    if ($remote.md5 -ne $local.md5) { throw "MD5 mismatch: Zenodo '$($remote.md5)', local $($local.md5)" }
    $journal.result = 'verified'
} catch {
    $journal.error = $_.Exception.Message
    throw
} finally {
    $journal.finished_utc = (Get-Date).ToUniversalTime().ToString('o')
    Write-ZenodoJournal $journalPath $journal
}

[pscustomobject]@{
    result      = 'verified'
    draft_url   = "https://zenodo.org/uploads/$DraftId"
    draft_id    = $DraftId
    remote_name = $RemoteName
    bytes       = $local.bytes
    md5         = $local.md5
    sha256      = $local.sha256
    journal     = $journalPath
} | Format-List
