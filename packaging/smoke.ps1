# Smoke check of the built app; used by the release workflow and locally.
#   powershell -File packaging/smoke.ps1 dist/webcam-fx
# Needs internet: the frozen app downloads the models into a temporary LOCALAPPDATA.
param([string]$App = "dist\webcam-fx")
$ErrorActionPreference = "Stop"
$App = (Resolve-Path $App).Path

# pyvirtualcam is GPL-2.0; PortAudio's ASIO builds carry Steinberg's terms.
$banned = Get-ChildItem $App -Recurse -File |
    Where-Object { $_.Name -match "pyvirtualcam|_native_windows|portaudio.*\.dll" }
if ($banned) { throw "files that must not ship: $($banned.FullName)" }

$notices = "Tcl-license.terms.txt", "Tk-license.terms.txt", "OpenSSL-LICENSE.txt",
    "libffi-LICENSE.txt", "flatbuffers-LICENSE.txt", "Python-LICENSE.txt", "webcam-fx-LICENSE.txt",
    "softcam-LICENSE.txt", "Windows-classic-samples-LICENSE.txt"
foreach ($notice in $notices) {
    if (-not (Test-Path (Join-Path $App "licenses\$notice"))) { throw "licence notice missing: $notice" }
}
# The webcam-fx camera: both DLLs, with the machine type each is for.
foreach ($arch in @{ dir = "x64"; machine = 0x8664 }, @{ dir = "x86"; machine = 0x14C }) {
    $dll = Join-Path $App "_internal\softcam\$($arch.dir)\softcam.dll"
    if (-not (Test-Path $dll)) { throw "webcam-fx camera DLL missing: $dll" }
    $bytes = [IO.File]::ReadAllBytes($dll)
    $machine = [BitConverter]::ToUInt16($bytes, [BitConverter]::ToInt32($bytes, 0x3C) + 4)
    if ($machine -ne $arch.machine) { throw "$dll has machine type 0x$('{0:X}' -f $machine)" }
}

$tools = Get-ChildItem (Join-Path $App "licenses") -Directory |
    Where-Object { $_.Name -match "^(altgraph|pefile|pywin32-ctypes|macholib|setuptools|pyinstaller-hooks-contrib)$" }
if ($tools) { throw "build-only tools listed in licenses: $($tools.Name)" }

$temp = Join-Path ([IO.Path]::GetTempPath()) ("webcam-fx-smoke-" + [guid]::NewGuid())
New-Item -ItemType Directory $temp | Out-Null
$savedLocalAppData = $env:LOCALAPPDATA
$env:LOCALAPPDATA = $temp

function Invoke-App([string]$Exe, [string]$Arguments, [switch]$NoRedirect) {
    Write-Host "> $Exe $Arguments"
    $options = @{ FilePath = (Join-Path $App $Exe); ArgumentList = $Arguments; PassThru = $true }
    if (-not $NoRedirect) {
        $options.RedirectStandardOutput = Join-Path $temp "out.txt"
        $options.RedirectStandardError = Join-Path $temp "err.txt"
        $options.WindowStyle = "Hidden"
    }
    $process = Start-Process @options
    $null = $process.Handle  # without this, Windows PowerShell loses the exit code
    if (-not $process.WaitForExit(180000)) { $process.Kill(); throw "$Exe timed out" }
    $text = ""
    if (-not $NoRedirect) {
        $text = Get-Content (Join-Path $temp "out.txt"), (Join-Path $temp "err.txt") -Raw
        Write-Host $text
    }
    if ($process.ExitCode -ne 0) { throw "$Exe exited with $($process.ExitCode)" }
    return $text
}

try {
    Invoke-App "webcam-fx-cli.exe" "--fetch-models" | Out-Null
    $variants = "", " --vanish lightning-strike --effect lightning-strike --echo", " --output-window"
    foreach ($extra in $variants) {
        $text = Invoke-App "webcam-fx-cli.exe" "--source synthetic --bench 60$extra"
        # Without models, synthetic mode skips MediaPipe and would pass without testing it.
        if ("$text" -notmatch '"segment"') { throw "the real segmenter did not run" }
    }
    Invoke-App "webcam-fx.exe" "--check-gui" -NoRedirect | Out-Null
    # No redirect: covers the windowed exe's own log file.
    Invoke-App "webcam-fx.exe" "--source synthetic --bench 30" -NoRedirect | Out-Null
    $log = Get-Content (Join-Path $temp "webcam-fx\webcam-fx.log") -Raw
    if ($log -notmatch '"segment"') { throw "webcam-fx.exe log has no benchmark result: $log" }
    Write-Host "smoke check passed"
}
finally {
    $env:LOCALAPPDATA = $savedLocalAppData
    Remove-Item $temp -Recurse -Force -ErrorAction SilentlyContinue
}
