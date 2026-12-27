# The route table's check (docs/routes.md; docs/design-shared-gemm.md 6.0a): every kernel the engine can launch has a
# row there, so none is left behind by the migration. Host only, no GPU:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_route_table.ps1 [-Routes docs\routes.md]
# The kernels: each `__kernel void NAME` in zero/kernels/*.cl (a row "FILE.cl | NAME") and in the engine's own headers,
# zero/**/*.h (a row "HEADER.h (inline) | NAME"). The tools' and probes' kernels (bench/, tests/, zero/*.cpp) are not
# the engine's and have no rows. A kernel defined twice in one file (under #if) needs one row.
# Fails (exit 1) when:
#   MISSING  a kernel with no row: add it (scripts\gen-routes.ps1 regenerates the table from its family rules)
#   NONE     a row whose destination no family rule gave (**none** in the table): add a rule
#   STALE    a row whose kernel is gone from the code, unless its status says the old kernel was deleted; for a row
#            "HEADER.h (CPU)" / "(NPU)" (a product computed off the GPU), a function no longer in that header
#   GONE     a kernel asked for by name in zero/**/*.h, kernel("FILE", ..., "NAME"), that no kernel file defines: the
#            call fails when it runs (gemm_check at its start, 2026-12-27, a kernel removed with Gemma 4's code)
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Routes = "")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not $Routes) { $Routes = Join-Path $root "docs\routes.md" }
if (-not (Test-Path $Routes)) { Write-Host "route_table: no $Routes"; exit 1 }

# the kernels in the code: "file|kernel" (attributes may stand between __kernel and void, and void on the next line)
$kdef = '__kernel\s+(?:__attribute__\(\(.*?\)\)\s+)*void\s+(\w+)'
$code = @{}
foreach ($f in Get-ChildItem (Join-Path $root "zero\kernels") -Filter *.cl) {
  foreach ($m in [regex]::Matches([IO.File]::ReadAllText($f.FullName), ('(?m)^[ \t]*' + $kdef))) {
    $code["$($f.Name)|$($m.Groups[1].Value)"] = $true
  }
}
foreach ($f in Get-ChildItem (Join-Path $root "zero") -Recurse -Filter *.h) {
  foreach ($m in [regex]::Matches([IO.File]::ReadAllText($f.FullName), $kdef)) {
    $code["$($f.Name) (inline)|$($m.Groups[1].Value)"] = $true
  }
}

# the table's rows: | `file` | `kernel` | turn | destination | checked by | status |
$rows = @{}
$bad = 0
foreach ($l in (Get-Content $Routes -Encoding UTF8)) {
  if ($l -notmatch '^\|\s*`([^`]+)`\s*\|\s*`(\w+)`\s*\|') { continue }
  $key = "$($Matches[1])|$($Matches[2])"
  $c = $l.Trim().Trim('|') -split '\|'
  $status = $c[$c.Count - 1].Trim()
  $rows[$key] = $status
  if ($l -match '\*\*none\*\*') { Write-Host "NONE     $($key -replace '\|', ' | '): no family rule gave its destination"; $bad++ }
}

# the products computed off the GPU: rows "HEADER.h (CPU)" / "(NPU)" name a function; it must still be in that header
# (zero/**/HEADER.h), else the row is STALE (unless its status says it was deleted)
$headers = @{}
foreach ($f in Get-ChildItem (Join-Path $root "zero") -Recurse -Filter *.h) { $headers[$f.Name] = $f.FullName }
foreach ($k in @($rows.Keys)) {
  if ($k -notmatch '^(.+\.h) \((CPU|NPU)\)\|(\w+)$') { continue }
  $hdr = $Matches[1]; $fn = $Matches[3]
  $found = $headers.ContainsKey($hdr) -and
           (Select-String -Path $headers[$hdr] -Pattern ('\b' + $fn + '\s*[\({]') -Quiet -Encoding UTF8)
  if ($found) { $code[$k] = $true }
}

foreach ($k in ($code.Keys | Sort-Object)) {
  if (-not $rows.ContainsKey($k)) { Write-Host "MISSING  $($k -replace '\|', ' | '): a kernel with no row in docs/routes.md"; $bad++ }
}
foreach ($k in ($rows.Keys | Sort-Object)) {
  if (-not $code.ContainsKey($k) -and $rows[$k] -notmatch 'deleted') {
    Write-Host "STALE    $($k -replace '\|', ' | '): a row whose kernel is not in the code (status: $($rows[$k]))"; $bad++
  }
}
# the kernels asked for by name: the last argument's string literals of each kernel("FILE", options, "NAME") call (both
# names of a "a ? x : y"); a name kept in a variable is not seen
$names = @{}
foreach ($k in $code.Keys) { $names[($k -split '\|')[1]] = $true }
$asked = 0
foreach ($f in Get-ChildItem (Join-Path $root "zero") -Recurse -Filter *.h) {
  $src = [IO.File]::ReadAllText($f.FullName)
  foreach ($m in [regex]::Matches($src, '\bkernel\(\s*"\w+"\s*,')) {
    $i = $m.Index + $m.Length; $depth = 1; $last = $i; $str = $false
    for (; $i -lt $src.Length -and $depth -gt 0; $i++) {
      $c = $src[$i]
      if ($str) { if ($c -eq '\') { $i++ } elseif ($c -eq '"') { $str = $false }; continue }
      if ($c -eq '"') { $str = $true }
      elseif ($c -eq '(' -or $c -eq '{') { $depth++ }
      elseif ($c -eq ')' -or $c -eq '}') { $depth-- }
      elseif ($c -eq ',' -and $depth -eq 1) { $last = $i + 1 }
    }
    $arg = $src.Substring($last, $i - 1 - $last)
    if ($arg -match '\+') { continue }  # (a name put together)
    foreach ($n in [regex]::Matches(($arg -replace '==\s*"\w*"', ''), '"(\w+)"')) {
      $asked++
      $name = $n.Groups[1].Value
      if (-not $names.ContainsKey($name)) {
        $line = $src.Substring(0, $m.Index).Split("`n").Count
        Write-Host "GONE     $($f.Name):${line}: kernel $name is in no kernel file"; $bad++
      }
    }
  }
}
Write-Host "route_table: $($code.Count) kernels, $($rows.Count) rows, $asked asked for by name, $bad problem(s)"
if ($bad) { exit 1 }
exit 0
