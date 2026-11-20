# VoxCPM2

Large (2B) multilingual TTS with the most natural delivery of the models here, voice design from a text
description, and voice cloning. It streams natively: audio starts about 0.15 s after the request and keeps
coming while the rest is generated (about 1.5× faster than real time on this server). Output is 48 kHz.
Switching to it from another TTS model takes about 75 s, so pick it for a whole session rather than per reply.

## Voices
- **Describe a voice** with the request's `instructions` field, in plain words: gender, age, tone, emotion, pace.
  Examples: `"warm, calm female voice"`, `"cheerful young man, slightly fast"`, `"old storyteller, slow and gravelly"`.
  The description can also set the mood for a cloned voice.
- **Clone a voice** from `tts/voxcpm/voices/<name>.wav` on the server, used as `"voice": "<name>"`.
  Use 5–20 s of one person speaking clearly with no music or noise. If a `<name>.txt` with the exact words of
  the clip sits next to it, the clone is closer. The clip must end after a full sentence, with the transcript
  ending the same way: otherwise every take starts by finishing the clip's last sentence (stray words at the
  start), so the server then ignores the transcript. The model copies the clip's pacing: long pauses in the clip
  (e.g. a compilation of separate lines) become long pauses and silence in every take, so shorten them to about
  0.3 s. Leading silence in each take is trimmed by the server. `"transcript": false` uses the clip as a
  reference only, even when it has a `.txt`: a looser clone that follows styles and LoRAs more freely.
- **Voice LoRA**: `"lora": "<name>"` picks a `<name>.lora` on the server, trained on one speaker's lines, so it
  carries their own laughs, anger and whispers. It works with any voice: with `default` it is the LoRA alone, with
  a cloned voice the clip guides it too. `lora_scale` (default 1.0, 0–1.5) sets how strongly it applies.
  Clients that can only pick a model can add settings to its name: `voxcpm2+lora=<name>+transcript=off`.
- **Clone plus description**: `instructions` also works with a cloned voice, e.g. `"tired and a bit sad"`.
- `default` (no description, no clip) lets the model choose a voice, which can differ between requests.
  For a consistent voice, always send the same `instructions` or use a cloned voice.

## Writing text for it
- Write normal sentences; punctuation and wording shape the delivery. It reads with natural emotion from the text itself.
- Send the whole reply in one request; the model streams it and keeps the tone consistent across sentences.
- Style tags change the delivery mid-text: `[happy] We won! [sad] But she's gone. [normal] Let's go.`
  Any words work as a tag, up to 300 characters (`[warm, teasing, a little smug]`); the server turns each into a
  style description for the text after it, until the next tag or `[normal]`, also across chunks when streaming
  text in. A single tag at the start styles the whole text, like `instructions`. Describe the delivery (emotion,
  pace, energy), not the speaker: words like "a woman" or an age compete with the cloned voice.
- Sound tags make a sound where they are written and aren't styles: `[laughing]`, `[sigh]`, `[Uhm]`, `[Shh]` (the
  model's own non-verbal tags). They pass through as the model spells them, in any case (`[uhm]` becomes `[Uhm]`,
  `[laugh]` becomes `[laughing]`), with the Style tags setting on or off. Other sounds, like `[cough]`, aren't
  known to the model: they become a style.
- Each tag change starts a new generation, which uses the previous piece's audio so the voice carries on
  (`chain`, default on). A style holds for its whole stretch, across sentences. How strongly it shows is a
  trade-off with how much the voice shifts at the tag (`styled_prompt`):
  - `context` (default): the clip and the previous piece together as "the voice". The style mostly comes
    through; the voice shifts about half as much as with `clip`.
  - `clip`: the clip alone. The strongest style, but the voice shifts noticeably at each tag.
  - `previous`: continues from the previous piece. The smoothest, but the style hardly shows: a continuation
    sets the delivery. Only the first piece of a request (nothing to continue from) gets the full style.
  - `full`: also the clip's transcript. The style is mostly ignored.
- Untagged text uses the clip with its transcript, the closest clone (unless `transcript` is off).
- Leave out markdown, emoji, code and URLs.
- Digits are read as-is; set `"normalize": true` to have numbers, dates and units expanded first.
- Multilingual: it speaks the language of the text (30 languages).

## Settings
Extra JSON fields on the speech request:
- `cfg_value` (default 2.0, useful 1.0–3.0): higher follows the description and clip more closely; lower is looser and more varied.
- `inference_timesteps` (default 10, 4–30): more is slightly cleaner and slower. Little speed gain below 10 here.
- `normalize` (default false): expand numbers and abbreviations before speaking.
- `styled_prompt` (`previous`, `clip` or `full`) and `chain` (true/false): how tagged text is generated, see above.
- `speed` is not supported; describe the pace in `instructions` ("speaking slowly").

## Limits
- Uses about 7.4 GB of VRAM.
- Results vary between runs, especially designed voices; if one comes out wrong, generating again usually fixes it.
- Now and then a generation turns into silence partway (a little more often with tags) and doesn't recover. The
  server cuts a piece after 3 s of silence and goes on with the next one, so the rest of that piece is missing
  rather than the reply hanging in silence. Shorter pauses are kept as normal pauses.
