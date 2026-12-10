# Shared helpers for the private Zenodo draft transfer scripts.
# Owner skill "zenodo-private-backup" (v2): legacy deposition API, bucket PUT/GET,
# token only from $env:ZENODO_TOKEN, sent only to https://zenodo.org, no redirects,
# TLS verification on, never publish, share, delete or overwrite.
# Dot-source this file; it defines functions only and contacts nothing.

Set-StrictMode -Version 2.0

$script:ZenodoOrigin = 'https://zenodo.org'
$script:ZenodoHost = 'zenodo.org'
$script:ZenodoMaxFiles = 100
# Record quota raised by the owner from 50 GB to 100 GB on 2026-10-29; confirmed by the owner in the
# Zenodo web page (the deposition API does not report it).
$script:ZenodoMaxBytes = 100000000000

function Get-ZenodoCurl {
    $path = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "The Windows curl.exe was not found at $path"
    }
    return $path
}

function Get-ZenodoCurlVersion {
    $curl = Get-ZenodoCurl
    $line = & $curl -q --version | Select-Object -First 1
    return [string]$line
}

function Get-ZenodoToken {
    $token = $env:ZENODO_TOKEN
    if ([string]::IsNullOrEmpty($token)) {
        throw 'ZENODO_TOKEN is not set in this process. Set it with a hidden prompt in the PowerShell that runs these scripts (see README.md).'
    }
    if ($token -match '\s') {
        throw 'ZENODO_TOKEN contains whitespace; set it again.'
    }
    return $token
}

function Assert-ZenodoDraftId([string]$DraftId) {
    if ($DraftId -notmatch '^[0-9]{1,12}$') {
        throw "Draft ID must be digits only, got '$DraftId'"
    }
}

function Assert-ZenodoUrl([string]$Url, [string]$PathPrefix) {
    $uri = $null
    if (-not [Uri]::TryCreate($Url, [UriKind]::Absolute, [ref]$uri)) {
        throw "Not an absolute URL: $Url"
    }
    if ($uri.Scheme -ne 'https' -or $uri.Host -ne $script:ZenodoHost -or $uri.Port -ne 443) {
        throw "URL is not on $($script:ZenodoOrigin): $Url"
    }
    if ($uri.UserInfo -or $uri.Query -or $uri.Fragment) {
        throw "URL must not carry credentials, a query or a fragment: $Url"
    }
    if (-not $uri.AbsolutePath.StartsWith($PathPrefix, [StringComparison]::Ordinal)) {
        throw "URL path does not start with ${PathPrefix}: $Url"
    }
    return $uri
}

function ConvertTo-ZenodoFileSegment([string]$Name) {
    if ($Name -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$' -or $Name -match '\.\.') {
        throw "Remote file name must be one plain segment of letters, digits, '.', '_' or '-': '$Name'"
    }
    return [Uri]::EscapeDataString($Name)
}

function ConvertTo-ZenodoMd5([object]$Checksum) {
    $text = [string]$Checksum
    if ($text.StartsWith('md5:', [StringComparison]::OrdinalIgnoreCase)) {
        $text = $text.Substring(4)
    }
    $text = $text.ToLowerInvariant()
    if ($text -notmatch '^[0-9a-f]{32}$') {
        throw "Not an MD5 checksum: '$Checksum'"
    }
    return $text
}

function Test-ZenodoDraftState([object]$Draft, [string]$DraftId) {
    # Returns a list of failures; an empty list means the draft is the exact,
    # never-published deposition with a bucket on zenodo.org.
    $failures = New-Object System.Collections.Generic.List[string]
    if ($null -eq $Draft) { $failures.Add('no draft object'); return ,$failures }
    $names = @($Draft.PSObject.Properties | ForEach-Object { $_.Name })
    if ($names -notcontains 'id' -or [string]$Draft.id -ne $DraftId) {
        $failures.Add("returned id is not $DraftId")
    }
    if ($names -notcontains 'submitted' -or -not ($Draft.submitted -is [bool]) -or $Draft.submitted -ne $false) {
        $failures.Add('submitted is not the boolean false')
    }
    if ($names -notcontains 'state' -or -not ([string]$Draft.state -ceq 'unsubmitted')) {
        $failures.Add('state is not exactly "unsubmitted"')
    }
    $bucket = $null
    if ($names -contains 'links' -and $null -ne $Draft.links) {
        $linkNames = @($Draft.links.PSObject.Properties | ForEach-Object { $_.Name })
        if ($linkNames -contains 'bucket') { $bucket = [string]$Draft.links.bucket }
    }
    if ([string]::IsNullOrEmpty($bucket)) {
        $failures.Add('links.bucket is missing')
    } else {
        try { [void](Assert-ZenodoUrl $bucket '/api/files/') } catch { $failures.Add("links.bucket rejected: $($_.Exception.Message)") }
    }
    return ,$failures
}

function Invoke-ZenodoJson([string]$Url) {
    [void](Assert-ZenodoUrl $Url '/api/')
    $headers = @{ Authorization = "Bearer $(Get-ZenodoToken)"; Accept = 'application/json' }
    try {
        return Invoke-RestMethod -Uri $Url -Method Get -Headers $headers -UseBasicParsing -MaximumRedirection 0 -ErrorAction Stop
    } catch {
        $code = 'none'
        if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
        throw "GET $Url failed (HTTP $code, $($_.Exception.GetType().Name)); stopping."
    }
}

function Get-ZenodoDraft([string]$DraftId) {
    Assert-ZenodoDraftId $DraftId
    $draft = Invoke-ZenodoJson "$($script:ZenodoOrigin)/api/deposit/depositions/$DraftId"
    $failures = Test-ZenodoDraftState $draft $DraftId
    if ($failures.Count -gt 0) {
        throw "Draft $DraftId failed the destination checks: $($failures -join '; '). Nothing was transferred."
    }
    return $draft
}

function Get-ZenodoFiles([string]$DraftId) {
    Assert-ZenodoDraftId $DraftId
    $response = Invoke-ZenodoJson "$($script:ZenodoOrigin)/api/deposit/depositions/$DraftId/files"
    # Windows PowerShell returns a JSON array as one object; unwrap it.
    return ,@($response | ForEach-Object { $_ })
}

function ConvertTo-ZenodoFileRows([object[]]$Files) {
    $rows = @()
    foreach ($file in $Files) {
        $rows += [pscustomobject]@{
            filename = [string]$file.filename
            filesize = [int64][double]$file.filesize
            md5      = $(try { ConvertTo-ZenodoMd5 $file.checksum } catch { '' })
        }
    }
    return ,$rows
}

function Get-ZenodoLocalDigest([string]$Path) {
    $item = Get-Item -LiteralPath $Path -ErrorAction Stop
    if ($item.PSIsContainer) { throw "$Path is a folder, not a file" }
    return [pscustomobject]@{
        path   = $item.FullName
        bytes  = [int64]$item.Length
        md5    = (Get-FileHash -LiteralPath $item.FullName -Algorithm MD5).Hash.ToLowerInvariant()
        sha256 = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}

function Invoke-ZenodoCurlTransfer([string[]]$Arguments) {
    # Runs the pinned curl.exe with the Authorization header on stdin, so the token
    # never appears in a process argument, a URL or a file. Returns the HTTP code.
    # Windows PowerShell 5.1 writes a UTF-8 byte-order mark at the start of a native
    # command's standard input unless the console input encoding has none; curl then
    # sends the BOM inside the header line and Zenodo answers 400. Use BOM-free UTF-8.
    $curl = Get-ZenodoCurl
    $previous = $OutputEncoding
    $previousInput = [Console]::InputEncoding
    $noBom = New-Object System.Text.UTF8Encoding($false)
    try {
        [Console]::InputEncoding = $noBom
        $OutputEncoding = $noBom
        $header = "Authorization: Bearer $(Get-ZenodoToken)"
        $code = $header | & $curl -q --proto '=https' --tlsv1.2 -sS --header '@-' @Arguments
        $exit = $LASTEXITCODE
    } finally {
        [Console]::InputEncoding = $previousInput
        $OutputEncoding = $previous
        $header = $null
    }
    if ($exit -ne 0) {
        throw "curl.exe failed with exit code $exit; stopping."
    }
    return [string]$code
}

function Write-ZenodoJournal([string]$Path, [object]$Value) {
    if (Test-Path -LiteralPath $Path) { throw "Journal $Path already exists; not overwritten" }
    $json = $Value | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($Path, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
}
