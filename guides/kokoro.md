# Kokoro-82M

Fast, clean English TTS with fixed voices. Plain text in; no emotion or sound tags.
First audio in about 0.1 s on the GPU (`kokoro`) or 0.5 s on the CPU (`kokoro-cpu`) when streaming.

## Voices
28 English voices. First letter `a` = US, `b` = UK; second letter `f` = female, `m` = male.
Quality varies a lot. The model authors' grades:
- **Best:** `af_heart` (A, default), `af_bella` (A-)
- **Good:** `af_nicole` (B-, soft), `bf_emma` (B-, UK)
- **OK:** `af_aoede`, `af_kore`, `af_sarah`, `am_fenrir`, `am_michael`, `am_puck` (C+); `af_alloy`, `af_nova`, `bf_isabella`, `bm_fable`, `bm_george` (C)
- **Weak:** the rest (D or lower). `am_adam` is F+.

The best male voices are `am_michael`, `am_fenrir` and `am_puck`.
Blend two voices with a comma: `"voice": "af_heart,af_bella"`.
An unknown voice name falls back to `af_heart`.

## Writing text for it
- Write normal sentences. Punctuation drives the pauses and intonation: commas give short pauses, a `?` makes a question rise.
- Numbers, dates and common abbreviations are read out. For anything unusual, spell it the way it should sound.
- Leave out markdown, emoji, code and URLs; they are read literally or garbled.
- Bracket tags like `[laugh]` are **not** supported and would be read out as words.
- Fix a mispronounced word with a phoneme link: `[Kokoro](/kˈOkəɹO/)`. This uses Kokoro's own phoneme symbols (misaki), which are close to IPA.

## Settings
- `speed`: 0.5 to 2.0 (default 1.0).
- Extra options are ignored.

## Limits
- English only.
- No voice cloning and no emotion control. The delivery is calm and even. For expressive speech, use `zonos3-mini` or `voxcpm2`.

## Clean variant (`kokoro-clean`)
The same model with its output upsampled from 24 to 48 kHz by LavaSR, which adds the high frequencies the
model leaves out (crisper "s" and "t" sounds, more air). The model's own sound is kept up to about 11.5 kHz.
It adds about 50 ms to the first audio, uses the same voices, tags and settings, and switching between
`kokoro` and `kokoro-clean` is instant (same loaded model). Output is 48 kHz.
