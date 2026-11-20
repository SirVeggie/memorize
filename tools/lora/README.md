# Voice LoRAs for VoxCPM2

A LoRA trained on one character's lines carries their own laughs, sighs, anger and whispering, which a 10 s clone
plus style tags can't. The workflow: download → split and transcribe → pick clips → train → listen → use it in
Memorize. Everything runs with the VoxCPM worker's venv, with two extra packages:

```powershell
$py = "workers\tts\voxcpm\.venv\Scripts\python.exe"
& $py -m pip install -r tools\lora\requirements.txt      # yt-dlp and a bundled ffmpeg
```

Data stays out of git, in one folder per voice (here `D:\tts-lora\narrator`).

## 1. Clips

```powershell
& $py tools\lora\prepare.py D:\tts-lora\narrator --url "<video or playlist URL>"
```

It downloads the audio to `source\`, splits it into voice lines at silences (compilations leave a gap after each
line; `--gap 0.45` s), cuts lines over 30 s at their longest pause, and transcribes each with Whisper large-v3 turbo
(~10 min for 2 h on the 3090, ~3 GB of VRAM). Each clip gets quality hints: SNR (speech against the quiet between
words), bandwidth (low = muffled or low bitrate) and Whisper's confidence. Run it again with another `--url` to add
a source.

## 2. Pick

```powershell
& $py tools\lora\picker.py D:\tts-lora\narrator        # http://127.0.0.1:6381
```

Each clip plays when selected. **K** keeps it, **X** rejects it (both move on), **U** undoes, **↑/↓** move,
**Space** plays or pauses, **R** replays, **E** or **Enter** edits the transcript (**Esc** leaves the box,
**Ctrl+Enter** keeps), and **Alt+L** / **Alt+S** insert `[laughing]` / `[sigh]` where the sound is. The sorts bring
the likely bad ones to the top (noisiest, most muffled, Whisper unsure). Decisions save as you go (`review.json`).

What to keep: clean lines of her alone that are transcribed exactly. Reject music, effects, other voices, reverb
and lines where the words don't match. Keep the emotional ones (laughs, shouts, whispers, sighs) if they're clean:
that range is the point. A few hundred good lines (20–40 min) is plenty; more isn't better if it's worse.

**Export train.jsonl** writes the manifest. Short kept lines that follow each other in the source are joined into
4–12 s rows, and 40% of the rows get another clip as `ref_audio`, so the LoRA also works with a reference clip.

## 3. Train

Unload VoxCPM2 and the other GPU models in Memorize first (it needs ~20 GB).

```powershell
& $py tools\lora\train.py D:\tts-lora\narrator --name run1
```

Defaults: r 32, α 32, LoRA on the LM and the DiT, lr 1e-4, batch 16, 600 steps with a checkpoint every 100 (it
prints how many epochs that is). It uses VoxCPM's own trainer (`vendor\`, from VoxCPM 2.0.3, Apache-2.0).
Out of memory: `--batch 8 --grad-accum 2`, or `--tokens 4096`. Ctrl+C saves a checkpoint, and the same `--name`
resumes. Loss curves: `tensorboard --logdir D:\tts-lora\narrator\runs`.

## 4. Listen

```powershell
& $py tools\lora\sample.py D:\tts-lora\narrator --name run1 --ref workers\tts\voxcpm\voices\narrator.wav
```

It renders six test lines (plain, `[laughing]`, `[sigh]`, angry, whispered, an everyday sentence) with every
checkpoint: LoRA alone (`lora`), LoRA plus the clip (`ref`), and the clip without a LoRA (`base`). The picker's
**Samples** page plays them side by side. Too many steps shows as ignoring the text, slurring, or noise from the
training clips coming back louder: take the last checkpoint before that.

## 5. Use it

Copy the chosen checkpoint folder to `workers\tts\voxcpm\voices\<name>.lora` (for example
`runs\run1\step_0000400` → `voices\narrator-lora.lora`) and restart VoxCPM2 in Memorize. The voice
`narrator-lora` then uses the LoRA alone; a `narrator-lora.wav` (+ `.txt`) beside it adds that clip as well.
The **LoRA strength** setting (`lora_scale`, 0–1.5) scales it per request. All LoRAs in the folder must share one
rank and layer set (the first one sets it). The LoRA layers are built in at load, so the first `.lora` needs a
restart; after that, new or replaced ones swap in on the next request.
