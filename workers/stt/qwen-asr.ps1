# Transcribe an audio file with qwen-asr-0.6b on Memorize (it stays loaded there, next to Moonshine).
# The key: an API key with STT access (web UI > API keys), in $env:MEMORIZE_KEY or -ApiKey.
# Usage: .\qwen-asr.ps1 path\to\audio.wav [-Prompt "names or terms that come up"]
param(
  [Parameter(Mandatory)][string]$Path,
  [string]$Prompt,
  [string]$Url = 'http://127.0.0.1:6366/stt/v1/audio/transcriptions',
  [string]$ApiKey = $env:MEMORIZE_KEY
)
$form = @{ file = Get-Item (Resolve-Path $Path); model = 'qwen-asr'; response_format = 'verbose_json' }
if ($Prompt) { $form.prompt = $Prompt }
$r = Invoke-RestMethod -Method Post -Uri $Url -Headers @{ Authorization = "Bearer $ApiKey" } -Form $form
$r.text
"($($r.processing_ms) ms, $($r.language))"
