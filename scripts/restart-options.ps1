# The options a plain `zero-server restart` takes over from the running server: which are remembered in server.json
# ("given"), which come back, and which do not beside what is given now. Dot-sourced by zero-server.ps1;
# tests\test_restart_options.ps1 checks it. Windows PowerShell 5.1 or 7.
# (-Slots, -Gpus' count, -Npu, -Mode, -Whisper and -Asr are not here: zero-server keeps them on a model switch too, by
#  the running server's own command line. -Port is not either: it says which server is meant)

# each option's value when it is not given
$RestartDefaults = [ordered]@{
  Ctx = ""; Chunk = 0; Vision = ""; NoMtp = $false; Drafter = ""; DFlash = ""; DSpark = ""; MtpDrafts = 0
  MtpModel = ""; Mmproj = ""; Alias = ""
  ListenHost = ""; SessionCacheGb = 8; SessionDir = ""; NoPrefixCache = $false; PrefixCacheGb = -1; NoSwap = $false
  ThinkBudget = 8192; PreserveThinking = $false; ImageMinTokens = 0; ImageMaxTokens = 0
  BudgetGb = -1; DriverReserveGb = -1; AttnF32 = $false; NoStream = $false
  ExpertRamGb = -1; ExpertCacheGb = 0; ExpertCachePct = 0
  SplitLayer = $false; TensorSplit = ""; GpuOrder = ""
  NoWebTools = $false; NoTerminal = $false; NoWebui = $false; LogFile = ""; LogVerbosity = ""
}
# the ones chosen for one model: a size that fits it, its files, its variant. Not taken over for another
$RestartModelOnly = @("Ctx", "Chunk", "Vision", "NoMtp", "Drafter", "DFlash", "DSpark", "MtpDrafts", "MtpModel",
  "Mmproj", "Alias")
# an option given now (left) puts these aside: they answer the same question
$RestartInstead = @{
  NoMtp = @("Drafter", "DFlash", "DSpark", "MtpModel"); Drafter = @("NoMtp", "DFlash", "DSpark", "MtpModel")
  DFlash = @("NoMtp", "Drafter", "DSpark"); DSpark = @("NoMtp", "Drafter", "DFlash"); MtpModel = @("NoMtp")
  Mmproj = @("Vision")
  Gpus = @("GpuOrder", "TensorSplit"); MainGpu = @("GpuOrder", "TensorSplit"); GpuOrder = @("TensorSplit")
  ExpertCacheGb = @("ExpertCachePct"); ExpertCachePct = @("ExpertCacheGb")
  PrefixCacheGb = @("NoPrefixCache"); NoPrefixCache = @("PrefixCacheGb")
}

# what server.json remembers: the options that differ from their defaults, of a table name -> value
function Get-GivenOptions($values) {
  $o = [ordered]@{}
  foreach ($k in $RestartDefaults.Keys) {
    $v = $values[$k]
    if ($v -is [switch]) { $v = [bool]$v }
    if ($null -eq $v -or $v -eq $RestartDefaults[$k] -or ($k -eq "Ctx" -and $v -eq "auto")) { continue }
    $o[$k] = $v
  }
  return $o
}
# the ones a restart takes over, name -> value: $was, server.json's "given" ($null: a server started before it was
# kept); $now, the names given now; $sameModel, whether the model is the one the server was started with
function Select-KeptOptions($was, [string[]]$now, [bool]$sameModel, [bool]$oneGpu = $false) {
  $o = [ordered]@{}
  if (-not $was) { return $o }
  $aside = @($now) + @($now | ForEach-Object { $RestartInstead[$_] }) + $(if ($oneGpu) { "SplitLayer" })
  foreach ($k in $RestartDefaults.Keys) {
    $p = $was.PSObject.Properties[$k]
    if (-not $p -or $k -in $aside -or (-not $sameModel -and $k -in $RestartModelOnly)) { continue }
    $o[$k] = $p.Value
  }
  return $o
}
# them as a user would write them, for the line a restart prints
function Get-OptionsText($kept) {
  $c = [Globalization.CultureInfo]::InvariantCulture
  return @(foreach ($k in $kept.Keys) {
    $v = $kept[$k]
    $n = $(if ($k -eq "ListenHost") { "Host" } else { $k })
    if ($v -is [bool]) { "-$n" } else {
      if ($v -is [decimal]) { $v = [double]$v }  # (5.1 reads PowerShell 7's 4.0 as a decimal and would write "4.0")
      $t = [Convert]::ToString($v, $c)
      if ($t -match '\s') { $t = '"' + $t + '"' }
      "-$n $t"
    }
  }) -join " "
}
