# Moonshine (speech-to-text)

English speech recognition on the CPU, built for live streaming.
- `moonshine-medium` (default): best accuracy.
- `moonshine-small`: lighter and faster to load, a little less accurate.

## Two ways to use it
- **File upload** (`POST /stt/v1/audio/transcriptions`): send a finished recording in any common format (wav, mp3, ogg, webm, ...). `response_format` can be `json`, `text` or `verbose_json` (with timed segments).
- **Live stream** (`WS /stt/v1/stream`): send 16-bit mono PCM while the user talks. Partial results arrive as they speak, and a final result arrives for each finished line. Send `stop` at the end of an utterance to get the last final. Use this for conversation: the text is ready almost as soon as the user stops talking.

## Audio tips
- 16 kHz mono is the native rate. Other rates work if you pass `?rate=`, and uploads are converted automatically.
- Send small frames (about 100 ms) for the smoothest partial results.
- Clear speech close to the mic works best; background music and crosstalk lower accuracy.

## Output
- English only. Text comes with punctuation and capitals.
- Numbers often come out as digits, for example "3 30" for "three thirty".
- No speaker labels and no translation.
