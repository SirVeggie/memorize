# VoxCPM 0.5B

The first, smaller VoxCPM (0.5B, English and Chinese), run by the same worker as VoxCPM2. It streams natively:
audio starts shortly after the request and keeps coming while the rest is generated. It makes 16 kHz audio, which
the server upsamples to 48 kHz with LavaSR (`post: none` turns that off).

## Voices
- **Clone a voice** from `tts/voxcpm/voices/<name>.wav` on the server (the same folder as VoxCPM2), used as
  `"voice": "<name>"`. Only clips with a `<name>.txt` holding their exact words work: this model clones by
  continuing the clip. The clip and transcript must end after a full sentence, otherwise the server uses the
  default voice. The model copies the clip's pacing, so keep pauses in the clip short.
- `default` (no clip) lets the model choose a voice, which can differ between requests.
- No voice design: `instructions` is ignored.

## Writing text for it
- Write normal sentences; punctuation and wording shape the delivery.
- Send the whole reply in one request; the model streams it and keeps the tone consistent.
- No style tags: `[tags]` are removed from the text.
- Leave out markdown, emoji, code and URLs.
- Digits are read as-is; set `"normalize": true` to have numbers, dates and units expanded first.

## Settings
Extra JSON fields on the speech request:
- `cfg_value` (default 2.0, useful 1.0–3.0): higher follows the text and clip more closely.
- `inference_timesteps` (default 10, 4–30): more is slightly cleaner and slower.
- `normalize` (default false): expand numbers and abbreviations before speaking.
- `chain` (default true): each sentence continues from the previous one's audio.
- `speed` is not supported.
