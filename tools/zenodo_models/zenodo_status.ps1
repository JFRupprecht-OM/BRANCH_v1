<#
.SYNOPSIS
Read-only check of a private Zenodo draft: destination checks and file list.

.DESCRIPTION
Reads the draft and its file list with the legacy deposition API; changes
nothing. Fails unless the draft is the exact, never-published deposition with a
bucket on https://zenodo.org.
#>
[CmdletBinding()]
param([Parameter(Mandatory = $true)][string]$DraftId)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ZenodoCommon.ps1')

$draft = Get-ZenodoDraft $DraftId
$rows = ConvertTo-ZenodoFileRows (Get-ZenodoFiles $DraftId)
$used = [int64]0
foreach ($row in $rows) { $used += $row.filesize }
[pscustomobject]@{
    draft_id       = $DraftId
    draft_url      = "https://zenodo.org/uploads/$DraftId"
    state          = [string]$draft.state
    submitted      = $draft.submitted
    title          = [string]$draft.metadata.title
    bucket_path    = ([Uri][string]$draft.links.bucket).AbsolutePath
    file_count     = $rows.Count
    bytes_used     = $used
    curl           = Get-ZenodoCurlVersion
} | Format-List
if ($rows.Count -gt 0) { $rows | Format-Table -AutoSize }
