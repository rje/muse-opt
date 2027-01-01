# Smiddy Windows x86_64 installer
# Downloads the requested (or latest) GitHub Release, verifies SHA-256 against
# SMIDDY_SHA256SUMS, and installs `smiddy.exe` + `smiddy_engine.dll`.

[CmdletBinding()]
param(
    [string]$Version = $(if ($env:SMIDDY_VERSION) { $env:SMIDDY_VERSION } else { "latest" }),
    [string]$InstallDir = $(if ($env:SMIDDY_INSTALL_DIR) { $env:SMIDDY_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "smiddy" }),
    [string]$Repo = $(if ($env:SMIDDY_REPO) { $env:SMIDDY_REPO } else { "rje/smiddy" })
)

$ErrorActionPreference = "Stop"

# Ensure TLS 1.2 is enabled on Windows PowerShell 5.1 hosts (GitHub rejects TLS 1.0/1.1).
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "smiddy Windows releases require 64-bit x86_64 Windows."
}

$AssetName = "smiddy-windows-x86_64.zip"
$SumsName = "SMIDDY_SHA256SUMS"

$Headers = @{
    "Accept" = "application/vnd.github+json"
    "User-Agent" = "smiddy-installer"
}
if ($env:GITHUB_TOKEN) {
    $Headers["Authorization"] = "Bearer $($env:GITHUB_TOKEN)"
} elseif ($env:GH_TOKEN) {
    $Headers["Authorization"] = "Bearer $($env:GH_TOKEN)"
}

if ($env:SMIDDY_API_URL) {
    $ApiUrl = $env:SMIDDY_API_URL
} elseif ([string]::IsNullOrWhiteSpace($Version) -or $Version -eq "latest") {
    $ApiUrl = "https://api.github.com/repos/$Repo/releases/latest"
} else {
    if (-not $Version.StartsWith("v") -and -not $Version.StartsWith("V")) {
        $Version = "v$Version"
    }
    $ApiUrl = "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

Write-Host "Fetching release metadata from $ApiUrl..."
$Release = Invoke-RestMethod -Uri $ApiUrl -Headers $Headers
$Tag = $Release.tag_name
if (-not $Tag) {
    throw "Failed to parse tag_name from GitHub release response."
}

$BaseUrl = if ($env:SMIDDY_RELEASE_BASE_URL) { $env:SMIDDY_RELEASE_BASE_URL } else { "https://github.com/$Repo/releases/download/$Tag" }
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("smiddy-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

try {
    $SumsPath = Join-Path $TempDir $SumsName
    $ZipPath = Join-Path $TempDir $AssetName

    Write-Host "Installing smiddy $Tag into $InstallDir..."
    Invoke-WebRequest -Uri "$BaseUrl/$SumsName" -Headers $Headers -OutFile $SumsPath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/$AssetName" -Headers $Headers -OutFile $ZipPath -UseBasicParsing

    $ExpectedSha = $null
    foreach ($Line in Get-Content -Path $SumsPath) {
        $Trimmed = $Line.Trim()
        if (-not $Trimmed -or $Trimmed.StartsWith("#")) { continue }
        $Parts = $Trimmed -split '\s+', 2
        if ($Parts.Length -eq 2) {
            $FileName = $Parts[1].TrimStart('*')
            if ($FileName -eq $AssetName) {
                $ExpectedSha = $Parts[0].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $ExpectedSha) {
        throw "Missing SHA-256 entry for '$AssetName' in $SumsName."
    }

    $ActualSha = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        throw "SHA-256 mismatch for $AssetName`: expected $ExpectedSha, got $ActualSha"
    }
    Write-Host "Verified SHA-256 for $AssetName ($($ActualSha.Substring(0, 12))...)"

    $ExtractDir = Join-Path $TempDir "extracted"
    Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force

    $BinSrc = Get-ChildItem -Path $ExtractDir -Recurse -File -Filter "smiddy.exe" | Select-Object -First 1
    $LibSrc = Get-ChildItem -Path $ExtractDir -Recurse -File -Filter "smiddy_engine.dll" | Select-Object -First 1
    if (-not $BinSrc -or -not $LibSrc) {
        throw "Archive did not contain expected smiddy.exe and smiddy_engine.dll."
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

    function Install-WithBackup {
        param([string]$Source, [string]$Dest)
        $Old = "$Dest.old"
        if (Test-Path $Old) {
            try { Remove-Item -Force $Old -ErrorAction Stop } catch {}
        }
        $Tmp = "$Dest.tmp.$PID"
        Copy-Item -Force -Path $Source -Destination $Tmp
        $BackedUp = $false
        try {
            if (Test-Path $Dest) {
                Move-Item -Force -Path $Dest -Destination $Old
                $BackedUp = $true
            }
            Move-Item -Force -Path $Tmp -Destination $Dest
        } catch {
            if ($BackedUp -and (Test-Path $Old) -and -not (Test-Path $Dest)) {
                Move-Item -Force -Path $Old -Destination $Dest
            }
            if (Test-Path $Tmp) { Remove-Item -Force $Tmp }
            throw
        }
        if (Test-Path $Old) {
            try { Remove-Item -Force $Old -ErrorAction Stop } catch {}
        }
    }

    $DestLib = Join-Path $InstallDir "smiddy_engine.dll"
    $DestBin = Join-Path $InstallDir "smiddy.exe"
    Install-WithBackup -Source $LibSrc.FullName -Dest $DestLib
    Install-WithBackup -Source $BinSrc.FullName -Dest $DestBin

    $InstalledVer = & $DestBin --version
    Write-Host "Installed: $InstalledVer"
    Write-Host "  binary: $DestBin"
    Write-Host "  engine: $DestLib"

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $PathEntries = if ($UserPath) { $UserPath.Split(';') | Where-Object { $_ -ne '' } } else { @() }
    if ($PathEntries -notcontains $InstallDir) {
        $NewPath = (@($PathEntries) + $InstallDir) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host ""
        Write-Host "Added $InstallDir to your User PATH. Restart your terminal to pick it up."
    }

    Write-Host ""
    Write-Host "Quickstart:"
    Write-Host "  smiddy serve glimmer15"
} finally {
    if (Test-Path $TempDir) {
        Remove-Item -Recurse -Force $TempDir
    }
}
