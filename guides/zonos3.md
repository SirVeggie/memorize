# ZONOS3-Mini

Zyphra's open TTS model (November 2026): a mixture-of-experts model with 800M parameters, of which about 100M are
active per step. It clones voices well and lets you steer emotion and delivery without changing the voice.
Output is 44.1 kHz. It speaks 43 languages; the shipped voices here are English.
On this server it runs on the GPU (Zyphra's C++ engine): audio starts about 60 ms after a request and is generated
about 11× faster than real time, using about 2.5 GB of VRAM. Switching to it takes about 4 s.
`zonos3-mini-cpu` is the same model on the CPU (no VRAM, first audio about 0.7 s, about 1.6× real time,
12 s to switch to).

## Voices
- Shipped voices: `savannah` (American, female, default), `wyatt` (American, male), `imogen` (British, female),
  `rupert` (British, male), `cillian` (Irish, male), `jett` (energetic, male), `morgana` (witch, female),
  `sakura` (anime, female), `thaddeus` (announcer, male), `willow` (ASMR, female).
- Clone a voice from `tts/zonos3/voices/<name>.wav` on the server, used as `"voice": "<name>"`.
  Use 10–30 s of one person speaking clearly with no music or noise, in a calm, typical delivery.
  A transcript doesn't help (the model clones from the sound only). The first request with a new clip takes
  about a second longer while it is analysed.

## Style tags
Put a tag in the text to steer the delivery: `[whispering]`, `[loud]`, `[fast]`, `[slow]`, `[conversational]`,
`[expressive]`, `[happy]`, `[excited]`, `[angry]`, `[sad]`, `[calm]`, `[scared]`, `[confused]`, `[surprised]`,
`[hesitant]`. A tag stays on for the following sentences until another style tag or `[normal]`.
Tags are not spoken: the server turns them into steering controls, which change the delivery but keep the voice.
A tag affects its whole sentence (the chunk it is in), so put it at the start of a sentence.
Strongest: `[happy]`, `[angry]`, `[excited]`, `[loud]`, `[fast]`/`[slow]`. The effect is a nudge, not an
acted performance, and varies between sentences. Tune it per request:
- `tag_strength` (default 1.0) scales every tag; try 1.5. Much more distorts the voice.
- `speaker_mode: "embedding"` makes the shipped voices react more strongly to tags (cloned voices always do), at
  some cost to how close the voice is. In that mode `controls_cfg_scale: 2` amplifies tags further (slower).
There are no sound tags: `[laugh]`, `<laugh/>` and similar are read out or dropped, so leave them out.

## Writing text for it
- Write normal sentences; punctuation shapes the pauses and intonation.
- Numbers, dates and abbreviations are expanded automatically.
- Leave out markdown, emoji, code and URLs.
- `speed` works (0.5–2.0): it sets the model's speaking-rate target, so the voice stays natural rather than being
  sped up. `[fast]` / `[slow]` change the pace for a stretch of text instead.

## Settings
Extra JSON fields on the speech request:
- `language` (default `en_us`): e.g. `en_gb`, `fr_fr`, `de`, `es`, `it`, `pt_br`, `ja`, `cmn`, `ko`, `fi`, `sv`. Set it when the text
  isn't English; the shipped voices then speak it with their own accent.
- `seed`: a fixed number gives the same take every time for the same text.
- `controls`: direct steering doses, `{"<set>.<direction>": dose}`, applied on top of a tag. Useful ones:
  `delivery.tempo` (−2 … +2), `delivery.whisper` (up to 2), `delivery.loud`, `delivery.conversational` (±4),
  `emotions.<happy|angry|sad|serene|scared|confused|surprised|...>` (2–6; too much distorts the voice),
  `mood.valence` / `mood.arousal` (about ±3), `expressive.expressive` (up to 16), `disfluency.disfluent` (up to 8).
  Long emotional passages are automatically eased after 4 s so the voice doesn't climb towards shouting.
- `temperature` and other sampling fields of the Zyphra API.

## Limits
- The CPU variant shares the CPU with the speech-to-text model, so both get slower if the user talks while it speaks.
- Results vary between runs (length and delivery differ per take); a fixed `seed` makes them repeatable.
