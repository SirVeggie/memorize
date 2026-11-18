# Chatterbox Turbo

Expressive English TTS (350M, the larger sibling of `chatterbox-nano`) with voice cloning and bracket tags for sounds and styles.
Clearer and more natural than Nano, at a cost in speed: first audio in about 1 s on the GPU when streaming,
about 2× faster than real time overall (Nano: ~0.65 s, ~3×). Uses about 3.3 GB of VRAM.
Same voices folder and tags as `chatterbox-nano`, so you can switch between them without changing the text.

## Voices
- `default`: the model's built-in voice.
- Any clip in `tts/chatterbox/voices/<name>.wav` on the server becomes a voice called `<name>`. Use 5 to 10 s of one person speaking clearly, with no music or background noise. The clone copies the clip's tone and recording quality, so a clean clip matters more than a long one.
- An unknown voice name falls back to `default`.

## Tags
Write tags in square brackets inside the text.

**Sounds** happen once, where you put them:
`[laugh]` `[chuckle]` `[sigh]` `[gasp]` `[cough]` `[clear throat]` `[sniff]` `[groan]` `[shush]`

**Styles** change the delivery and **stay on for the rest of the text**:
`[happy]` `[angry]` `[sarcastic]` `[surprised]` `[fear]` `[whispering]` `[dramatic]` `[narration]` `[advertisement]` `[crying]`
Another style tag replaces the current one. `[normal]` turns the style off; it is removed before speaking.

Example: `Oh, you made it [laugh]. [whispering] Come here, I'll tell you a secret. [normal] Anyway, how was the trip?`

Laugh, chuckle, sigh, cough and gasp are the officially documented tags and the most reliable. The other tags come from the model's vocabulary and are less tested, so try them before relying on them.
Use tags sparingly; one or two per reply sounds natural.

## Writing text for it
- Write normal conversational sentences; punctuation shapes the delivery.
- Spell out unusual numbers, symbols and abbreviations.
- Leave out markdown, emoji, code and URLs.

## Settings
Extra JSON fields on the speech request:
- `temperature` (default 0.8): lower (0.5–0.6) gives steadier, more consistent delivery; higher is livelier but less predictable.
- `top_p` (default 0.95), `top_k` (default 1000), `repetition_penalty` (default 1.2).
- `speed` is not supported and is ignored.

## Limits
- English only.
- Every clip carries Resemble's inaudible PerTh watermark.
- Very long single sentences can get cut short; the server splits text into sentences, so normal replies are fine.

## Clean variant (`chatterbox-turbo-clean`)
The same model with its output upsampled from 24 to 48 kHz by LavaSR, which adds the high frequencies the
model leaves out (crisper "s" and "t" sounds, more air). The model's own sound is kept up to about 11.5 kHz.
It adds about 50 ms to the first audio, uses the same voices, tags and settings, and switching between
`chatterbox-turbo` and `chatterbox-turbo-clean` is instant (same loaded model). Output is 48 kHz.
