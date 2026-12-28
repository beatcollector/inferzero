# Get-KernelsSum FOLDER: the sum of a folder of kernel files, as src\kernels_sum.h takes it at the program's start
# (what it is made of is written there); empty where there is none. build.ps1 puts it into the programs,
# make-package.ps1 checks the package with it.
function Get-KernelsSum([string]$Dir) {
  if (-not (Test-Path -LiteralPath $Dir -PathType Container)) { return "" }
  $base = (Get-Item -LiteralPath $Dir).FullName.TrimEnd('\', '/')
  $names = [string[]]@(Get-ChildItem -LiteralPath $base -Recurse -File | Where-Object { $_.Extension -ceq ".cl" } |
    ForEach-Object { $_.FullName.Substring($base.Length + 1).Replace('\', '/') })
  if ($names.Count -eq 0) { return "" }
  [Array]::Sort($names, [StringComparer]::Ordinal)
  $bytes = [Text.Encoding]::GetEncoding(28591)  # (one byte a character, both ways)
  $sha = [Security.Cryptography.SHA256]::Create()
  $hex = { param([byte[]]$b) [BitConverter]::ToString($sha.ComputeHash($b)).Replace("-", "").ToLowerInvariant() }
  $lines = ""
  foreach ($n in $names) {
    $text = $bytes.GetString([IO.File]::ReadAllBytes("$base/$n")).Replace("`r", "")
    $lines += "$n $(& $hex $bytes.GetBytes($text))`n"
  }
  return (& $hex ([Text.Encoding]::UTF8.GetBytes($lines))).Substring(0, 16)
}
