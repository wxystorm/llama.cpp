# Run from the Jupiter worktree root. Single fresh prefill, not an offline DP benchmark.
param(
    [Parameter(Mandatory=$true)][string]$Rpc,
    [string]$Model = 'D:\models\Llama-3.3-70B-Instruct-Q4_K_M.gguf',
    [string]$Cli = '.\build-jupiter\bin\Release\llama-cli.exe',
    [ValidateRange(1,64)][int]$PhoneLayers = 8,
    [ValidateRange(1,79)][int]$GpuLayers = 8,
    [string]$PromptFile
)
$ErrorActionPreference = 'Stop'
$pc = 80 - $PhoneLayers
$cpu = $pc - $GpuLayers
if ($cpu -lt 0) { throw 'GPU + Phone exceeds 80 layers' }
foreach ($path in @($Cli, $Model)) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$opts = @('-m', $Model, '--rpc', $Rpc, '--split-mode', 'layer', '-ngl', 'all',
    '--fit', 'off', '--mmap', '-c', '2048', '-b', '2048', '-ub', '256',
    '-t', '8', '-n', '1', '--flash-attn', 'on', '-ctk', 'f16', '-ctv', 'f16',
    '--no-warmup', '--no-conversation', '--single-turn', '--simple-io', '--temp', '0')
if ($PromptFile) {
    $opts += @('-f', $PromptFile)
} else {
    $opts += @('-p', 'The capital city of France is')
}
$settings = @{
    LLAMA_JUPITER_PREFILL = '1'
    LLAMA_JUPITER_PC_LAYERS = "$pc"
    LLAMA_JUPITER_CPU_LAYERS = "$cpu"
    LLAMA_JUPITER_HTP_SESSIONS = '4'
    LLAMA_JUPITER_HTP_CONTEXT_TOKENS = '2048'
    LLAMA_JUPITER_PHONE_OWNED_NATIVE = '1'
    LLAMA_JUPITER_PHONE_OWNED_ENDPOINT = $Rpc
    LLAMA_JUPITER_PHONE_OWNED_AUTONOMOUS = '1'
    LLAMA_JUPITER_PHONE_OWNED_ASYNC = '0'
    LLAMA_JUPITER_PLAN_FILE = $null
    LLAMA_JUPITER_SEQUENCE_PLAN = $null
    LLAMA_JUPITER_RESIDENT_NATIVE_CALIBRATION = $null
}
$old = @{}
try {
    foreach ($key in $settings.Keys) {
        $old[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    Write-Host "Jupiter 70B CPU=$cpu CUDA=$GpuLayers HTP=$PhoneLayers mmap=on"
    & $Cli @opts
    if ($LASTEXITCODE -ne 0) { throw "llama-cli exited with $LASTEXITCODE" }
} finally {
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key, $old[$key]) }
}
