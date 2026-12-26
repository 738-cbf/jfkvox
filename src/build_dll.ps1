$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pDir = Split-Path -Parent $scriptDir
$outDll = Join-Path $pDir "vox.dll"
$buildDir = Join-Path $pDir "build\windows"

New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found at $vswhere"
}
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) {
    throw "Visual Studio with x86/x64 C++ tools not found"
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvarsall.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvarsall.bat not found at $vcvars"
}

$srcEngine = Join-Path $scriptDir "vox_engine.cpp"
$srcDll = Join-Path $scriptDir "vox_dll.cpp"
$objDir = $buildDir.TrimEnd('\').Replace('\', '/') + '/'
$outLib = Join-Path $buildDir "vox.lib"
$outExp = Join-Path $buildDir "vox.exp"

$cmd = @"
@echo off
call "$vcvars" amd64_x86 >nul
if errorlevel 1 exit /b 1
cl.exe /nologo /O2 /MT /EHsc /std:c++17 /W3 /LD /Fo"$objDir" /Fe"$outDll" "$srcEngine" "$srcDll" /link /IMPLIB:"$outLib" /OUT:"$outDll"
if errorlevel 1 exit /b 1
echo === EXPORTS ===
dumpbin.exe /exports "$outDll"
if errorlevel 1 exit /b 1
echo === DEPENDENTS ===
dumpbin.exe /dependents "$outDll"
if errorlevel 1 exit /b 1
"@

$batPath = Join-Path $buildDir "run_build.bat"
Set-Content -Path $batPath -Value $cmd -Encoding ASCII
& cmd.exe /c "`"$batPath`""
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$item = Get-Item $outDll
Write-Host ("Built {0} ({1} bytes)" -f $item.FullName, $item.Length)
