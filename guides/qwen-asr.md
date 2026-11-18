# Qwen3-ASR 0.6B

Alibaba's speech recognition model, run on the GPU through llama.cpp (about 2.6 GB of VRAM). More accurate than
Moonshine, especially for names, numbers and less common words, and multilingual: it detects the language itself.
It has its own slot, so it stays loaded next to Moonshine and switching between the two never reloads either.

## Use
- `POST /stt/v1/audio/transcriptions` with `"model": "qwen-asr"`. Any common audio format works (wav, mp3, ogg,
  webm, m4a, flac).
- `response_format`: `json` (default, `{"text"}`), `text`, or `verbose_json` (adds the detected `language`,
  `duration`, and one segment per minute of audio).
- `prompt`: optional context such as names or terms that will come up; it can help with their spelling.
- No live streaming (`/stt/v1/stream`): send whole recordings. Use Moonshine for live captions.

## Speed
A short utterance takes well under a second. Long recordings are cut into one-minute pieces at quiet moments and
transcribed one after another.
