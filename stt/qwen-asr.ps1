# Transcribe an audio file with qwen-asr-0.6b on the audio gateway (it stays loaded there, next to Moonshine).
# Usage: .\qwen-asr.ps1 path\to\audio.wav [-Prompt "names or terms that come up"]
param(
  [Parameter(Mandatory)][string]$Path,
  [string]$Prompt,
  [string]$Url = 'http://127.0.0.1:1236/stt/v1/audio/transcriptions'
)
$envFile = Join-Path $PSScriptRoot '..\audio\.env'
$ApiKey = ((Get-Content $envFile) -match '^AUDIO_API_KEY=')[0].Split('=', 2)[1].Trim()
$form = @{ file = Get-Item (Resolve-Path $Path); model = 'qwen-asr'; response_format = 'verbose_json' }
if ($Prompt) { $form.prompt = $Prompt }
$r = Invoke-RestMethod -Method Post -Uri $Url -Headers @{ Authorization = "Bearer $ApiKey" } -Form $form
$r.text
"($($r.processing_ms) ms, $($r.language))"
