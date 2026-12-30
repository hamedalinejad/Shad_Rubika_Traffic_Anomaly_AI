# Read-only diagnostic for an unexpected system.exe process.
# Run from the project root in a normal PowerShell window:
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\diagnose_system_process.ps1
# This script does not stop, modify, quarantine, or execute the target process.

$ErrorActionPreference = "Continue"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$reportDir = Join-Path (Get-Location) "data\diagnostics"
New-Item -ItemType Directory -Force -Path $reportDir | Out-Null

$matches = @(Get-CimInstance Win32_Process -Filter "Name='system.exe'" -ErrorAction SilentlyContinue)
if ($matches.Count -eq 0) {
    $matches = @(Get-CimInstance Win32_Process -Filter "Name='system'" -ErrorAction SilentlyContinue)
}

$processRows = @()
foreach ($item in $matches) {
    $proc = Get-Process -Id $item.ProcessId -ErrorAction SilentlyContinue
    $cpuStart = if ($proc) { [double]$proc.CPU } else { $null }
    $startTime = if ($proc) { try { $proc.StartTime.ToUniversalTime().ToString("o") } catch { $null } } else { $null }

    $parent = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$item.ParentProcessId) -ErrorAction SilentlyContinue
    $path = [string]$item.ExecutablePath
    $signature = $null
    $hash = $null
    if ($path -and (Test-Path -LiteralPath $path -PathType Leaf)) {
        try {
            $signature = Get-AuthenticodeSignature -FilePath $path -ErrorAction Stop |
                Select-Object Status, StatusMessage, @{Name="Signer";Expression={$_.SignerCertificate.Subject}}
        } catch { $signature = @{ Error = $_.Exception.Message } }
        try { $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash }
        catch { $hash = "Unavailable: " + $_.Exception.Message }
    }

    $processRows += [ordered]@{
        Name = $item.Name
        ProcessId = [int]$item.ProcessId
        ParentProcessId = [int]$item.ParentProcessId
        ParentName = if ($parent) { $parent.Name } else { $null }
        ParentExecutablePath = if ($parent) { $parent.ExecutablePath } else { $null }
        ParentCommandLine = if ($parent) { $parent.CommandLine } else { $null }
        ExecutablePath = $path
        CommandLine = $item.CommandLine
        CreationDate = $item.CreationDate
        StartTimeUtc = $startTime
        InitialCpuSeconds = $cpuStart
        SHA256 = $hash
        Authenticode = $signature
    }
}

if ($matches.Count -gt 0) {
    Write-Host "Sampling CPU for 10 seconds; no process will be changed..." -ForegroundColor Cyan
    Start-Sleep -Seconds 10
    foreach ($row in $processRows) {
        $proc = Get-Process -Id $row.ProcessId -ErrorAction SilentlyContinue
        if ($proc -and $null -ne $row.InitialCpuSeconds) {
            $delta = [math]::Max(0, [double]$proc.CPU - [double]$row.InitialCpuSeconds)
            $row.CpuSecondsDuringSample = [math]::Round($delta, 3)
            $row.CpuPercentOfMachine = [math]::Round(100 * $delta / (10 * [Environment]::ProcessorCount), 2)
        } else {
            $row.CpuSecondsDuringSample = $null
            $row.CpuPercentOfMachine = $null
            $row.SampleNote = "Process exited or CPU time was unavailable during the sample."
        }
    }
}

$report = [ordered]@{
    CollectedAtLocal = (Get-Date).ToString("o")
    ComputerName = $env:COMPUTERNAME
    User = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    LogicalProcessors = [Environment]::ProcessorCount
    MatchCount = $processRows.Count
    Matches = $processRows
    Note = "Read-only snapshot. A missing executable path or signature result may reflect permissions; it is not proof of legitimacy or malware."
}
$json = $report | ConvertTo-Json -Depth 7
$outFile = Join-Path $reportDir ("system-process-" + $stamp + ".json")
$json | Set-Content -LiteralPath $outFile -Encoding UTF8
Write-Host ""
Write-Host ("Matches: " + $processRows.Count)
Write-Host ("Report:  " + $outFile)
if ($processRows.Count -eq 0) {
    Write-Host "No process named system.exe or system was found at the time of this check."
} else {
    $processRows | Select-Object Name, ProcessId, ParentProcessId, ParentName, ExecutablePath, CpuPercentOfMachine, SHA256 | Format-List
}
