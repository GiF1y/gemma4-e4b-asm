param(
    [switch]$AutoFix = $true
)

$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Fixed = 0
$Issues = 0

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Gemma 4 Portable — Auto-Doctor & Self-Repair (Windows)" -ForegroundColor Cyan
Write-Host " Folder: $Root" -ForegroundColor DarkGray
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Kill stuck/orphaned processes
$procs = Get-Process -Name "gemma4-hub", "llama-server" -ErrorAction SilentlyContinue
if ($procs) {
    Write-Host "[WARN] Found running gemma4-hub/llama-server process(es): $($procs.Count)" -ForegroundColor Yellow
    if ($AutoFix) {
        $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 400
        Write-Host "[FIXED] Stopped stuck processes and freed RAM/ports." -ForegroundColor Green
        $Fixed++
    } else { $Issues++ }
} else {
    Write-Host "[OK] No orphaned gemma4-hub / llama-server processes." -ForegroundColor Green
}

# 2. Unblock downloaded/copied binaries (removes Zone.Identifier SmartScreen flags)
$blocked = Get-ChildItem -Path $Root -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -in @('.exe', '.dll', '.bat', '.ps1') }
$unblockCount = 0
foreach ($f in $blocked) {
    $zi = Get-Item -Path $f.FullName -Stream "Zone.Identifier" -ErrorAction SilentlyContinue
    if ($zi) {
        if ($AutoFix) {
            Unblock-File -Path $f.FullName -ErrorAction SilentlyContinue
            $unblockCount++
        } else { $Issues++ }
    }
}
if ($unblockCount -gt 0) {
    Write-Host "[FIXED] Unblocked $unblockCount file(s) (removed Zone.Identifier)." -ForegroundColor Green
    $Fixed++
} else {
    Write-Host "[OK] No blocked executables/scripts (Zone.Identifier clean)." -ForegroundColor Green
}

# 3. Check & auto-repair VC++ runtime DLLs
$dllNames = @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
foreach ($relDir in @("runtime\win", "runtime\win-vulkan")) {
    $dir = Join-Path $Root $relDir
    if (-not (Test-Path $dir)) { continue }
    foreach ($dll in $dllNames) {
        $target = Join-Path $dir $dll
        if (-not (Test-Path $target)) {
            $sysDll = Join-Path "$env:WINDIR\System32" $dll
            if ($AutoFix -and (Test-Path $sysDll)) {
                Copy-Item -Force $sysDll $target
                Write-Host "[FIXED] Restored missing $relDir\$dll from System32." -ForegroundColor Green
                $Fixed++
            } else {
                Write-Host "[FAIL] Missing $relDir\$dll" -ForegroundColor Red
                $Issues++
            }
        }
    }
    if (Test-Path (Join-Path $dir "llama-server.exe")) {
        Write-Host "[OK] Runtime ready: $relDir" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] Missing llama-server.exe in $relDir" -ForegroundColor Red
        $Issues++
    }
}

# 4. Verify GGUF model integrity (magic header + non-empty)
$models = @(
    @{ Name = "google_gemma-4-E4B-it-Q4_0.gguf"; MinMB = 4000; Required = $true },
    @{ Name = "google_gemma-4-E2B-it-Q4_0.gguf"; MinMB = 2500; Required = $false },
    @{ Name = "mmproj-google_gemma-4-E4B-it-f16.gguf"; MinMB = 800; Required = $false }
)
foreach ($m in $models) {
    $mp = Join-Path $Root "models\$($m.Name)"
    if (Test-Path $mp) {
        $fs = [System.IO.File]::OpenRead($mp)
        $hdr = New-Object byte[] 4
        [void]$fs.Read($hdr, 0, 4)
        $mb = $fs.Length / 1MB
        $fs.Close()
        $magic = [System.Text.Encoding]::ASCII.GetString($hdr)
        if ($magic -eq "GGUF" -and $mb -ge $m.MinMB) {
            Write-Host ("[OK] Model {0} ({1:N1} MB, GGUF)" -f $m.Name, $mb) -ForegroundColor Green
        } else {
            Write-Host ("[FAIL] Model {0} looks corrupted (magic={1}, size={2:N1} MB)" -f $m.Name, $magic, $mb) -ForegroundColor Red
            $Issues++
        }
    } elseif ($m.Required) {
        Write-Host "[FAIL] Missing required model: models\$($m.Name)" -ForegroundColor Red
        $Issues++
    } else {
        Write-Host "[WARN] Optional model missing: models\$($m.Name)" -ForegroundColor Yellow
    }
}

# 5. Check & auto-fix launcher line endings (CRLF for .bat, LF for .sh, no BOM)
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
foreach ($f in (Get-ChildItem -Path $Root -File | Where-Object { $_.Extension -in @('.bat', '.sh') })) {
    $bytes = [System.IO.File]::ReadAllBytes($f.FullName)
    $hasBom = ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)
    $txt = [System.Text.Encoding]::UTF8.GetString($(if ($hasBom) { $bytes[3..($bytes.Length-1)] } else { $bytes }))
    $norm = $txt.Replace("`r`n", "`n")
    $want = if ($f.Extension -eq '.bat') { $norm.Replace("`n", "`r`n") } else { $norm }
    if ($hasBom -or ($txt -cne $want)) {
        if ($AutoFix) {
            [System.IO.File]::WriteAllText($f.FullName, $want, $utf8NoBom)
            Write-Host "[FIXED] Normalized encoding/line endings for $($f.Name)" -ForegroundColor Green
            $Fixed++
        } else {
            Write-Host "[WARN] Encoding/line ending issue in $($f.Name)" -ForegroundColor Yellow
            $Issues++
        }
    }
}
Write-Host "[OK] Launcher scripts checked." -ForegroundColor Green

# 6. Check/rebuild build\gemma4-hub.exe if missing
$hubExe = Join-Path $Root "build\gemma4-hub.exe"
$hubSrc = Join-Path $Root "src\gemma4_hub.c"
if (-not (Test-Path $hubExe)) {
    $gcc = Get-Command gcc -ErrorAction SilentlyContinue
    if ($AutoFix -and $gcc -and (Test-Path $hubSrc)) {
        New-Item -ItemType Directory -Force -Path (Join-Path $Root "build") | Out-Null
        & gcc -O2 -Wall -Wextra -static -s $hubSrc -o $hubExe -lws2_32 -lpsapi
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[FIXED] Rebuilt missing build\gemma4-hub.exe" -ForegroundColor Green
            $Fixed++
        } else {
            Write-Host "[FAIL] Failed to rebuild build\gemma4-hub.exe" -ForegroundColor Red
            $Issues++
        }
    } else {
        Write-Host "[FAIL] Missing build\gemma4-hub.exe" -ForegroundColor Red
        $Issues++
    }
} else {
    Write-Host "[OK] Hub binary ready: build\gemma4-hub.exe" -ForegroundColor Green
}

# 7. Auto-rotate oversized log (> 5 MB)
$logPath = Join-Path $Root "build\llama-server.log"
if (Test-Path $logPath) {
    $logMb = (Get-Item $logPath).Length / 1MB
    if ($logMb -gt 5) {
        if ($AutoFix) {
            $tail = Get-Content $logPath -Tail 200
            [System.IO.File]::WriteAllLines($logPath, $tail, $utf8NoBom)
            Write-Host ("[FIXED] Trimmed build\llama-server.log (was {0:N1} MB)." -f $logMb) -ForegroundColor Green
            $Fixed++
        }
    } else {
        Write-Host ("[OK] Log size healthy ({0:N1} KB)." -f ($logMb * 1024)) -ForegroundColor Green
    }
}

# 8. Check web/index.html
if (Test-Path (Join-Path $Root "web\index.html")) {
    Write-Host "[OK] Web UI ready: web\index.html" -ForegroundColor Green
} else {
    Write-Host "[FAIL] Missing web\index.html" -ForegroundColor Red
    $Issues++
}

# 9. Recommend best launcher for THIS PC's RAM
$os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
if ($os) {
    $totalGb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
    $freeGb = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
    Write-Host ("`n[PC] RAM: {0} GB free / {1} GB total" -f $freeGb, $totalGb) -ForegroundColor Cyan
    if ($totalGb -lt 7) {
        Write-Host "[TIP] Low-RAM PC -> Use start_lite_e2b.bat (Gemma 4 E2B, ~2.5 GB RAM)." -ForegroundColor Yellow
    } elseif ($totalGb -lt 11) {
        Write-Host "[TIP] Mid-RAM PC -> Use start_lite_e2b.bat or start_cpu_safe.bat (ctx=2048)." -ForegroundColor Cyan
    } else {
        Write-Host "[TIP] Recommended launcher -> start_web.bat (E4B + Vulkan GPU auto + E2B fallback)." -ForegroundColor Green
    }
}

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host (" Summary: Fixed=$Fixed, Remaining Issues=$Issues") -ForegroundColor $(if ($Issues -eq 0) { "Green" } else { "Red" })
Write-Host "============================================================" -ForegroundColor Cyan
if ($Issues -gt 0) { exit 1 } else { exit 0 }
