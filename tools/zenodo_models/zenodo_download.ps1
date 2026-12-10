<#
.SYNOPSIS
Download one file from a private, never-published Zenodo draft and verify it.

.DESCRIPTION
Follows the owner's skill "zenodo-private-backup" (v2), download procedure:
exact draft checks -> locate the exact remote name, record its size and MD5 ->
GET {bucket}/{name} with the Windows curl.exe into a new <OutputPath>.part ->
compare size and MD5 (and SHA-256 when -ExpectedSha256 is given) -> rename to
OutputPath without overwriting. Never extracts or executes the download.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$DraftId,
    [Parameter(Mandatory = $true)][string]$RemoteName,
    [Parameter(Mandatory = $true)][string]$OutputPath,
    [string]$ExpectedSha256
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ZenodoCommon.ps1')

$segment = ConvertTo-ZenodoFileSegment $RemoteName
if ($ExpectedSha256) {
    $ExpectedSha256 = $ExpectedSha256.ToLowerInvariant()
    if ($ExpectedSha256 -notmatch '^[0-9a-f]{64}$') { throw 'ExpectedSha256 must be 64 hexadecimal characters' }
}
$output = [System.IO.Path]::GetFullPath($OutputPath)
$part = "$output.part"
$journalPath = "$output.download.json"
foreach ($path in @($output, $part, $journalPath)) {
    if (Test-Path -LiteralPath $path) { throw "$path already exists; nothing is overwritten" }
}
$parent = Split-Path -Parent $output
if (-not (Test-Path -LiteralPath $parent -PathType Container)) { throw "Folder $parent does not exist" }

$journal = [ordered]@{
    schema_version = 'branch.zenodo-transfer-journal/v1'
    operation      = 'download'
    started_utc    = (Get-Date).ToUniversalTime().ToString('o')
    draft_id       = $DraftId
    remote_name    = $RemoteName
    output_path    = $output
    curl           = Get-ZenodoCurlVersion
    result         = 'failed'
}
try {
    $draft = Get-ZenodoDraft $DraftId
    $bucket = [string]$draft.links.bucket
    $rows = ConvertTo-ZenodoFileRows (Get-ZenodoFiles $DraftId)
    $match = @($rows | Where-Object { $_.filename -eq $RemoteName })
    if ($match.Count -ne 1) { throw "'$RemoteName' is not listed exactly once in draft $DraftId" }
    $remote = $match[0]
    if ($remote.md5 -eq '' -or $remote.filesize -le 0) { throw "'$RemoteName' has no valid size or checksum yet (pending?)" }
    $journal.remote = $remote

    $source = "$bucket/$segment"
    [void](Assert-ZenodoUrl $source '/api/files/')
    $code = Invoke-ZenodoCurlTransfer @(
        '--connect-timeout', '30',
        '--speed-limit', '1', '--speed-time', '900',
        '--output', $part,
        '--write-out', '%{http_code}',
        $source
    )
    $journal.get_http_code = $code
    if ($code -ne '200') { throw "GET returned HTTP $code; stopping without retry" }

    $local = Get-ZenodoLocalDigest $part
    $journal.local = $local
    if ($local.bytes -ne $remote.filesize) { throw "Size mismatch: Zenodo $($remote.filesize), downloaded $($local.bytes)" }
    if ($local.md5 -ne $remote.md5) { throw "MD5 mismatch: Zenodo $($remote.md5), downloaded $($local.md5)" }
    if ($ExpectedSha256 -and $local.sha256 -ne $ExpectedSha256) { throw "SHA-256 mismatch: expected $ExpectedSha256, downloaded $($local.sha256)" }
    if (Test-Path -LiteralPath $output) { throw "$output appeared during the download; not overwritten" }
    Move-Item -LiteralPath $part -Destination $output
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
    saved_path  = $output
    bytes       = $remote.filesize
    md5         = $remote.md5
    sha256      = $local.sha256
    journal     = $journalPath
} | Format-List
