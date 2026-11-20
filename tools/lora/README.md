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

Each clip plays when selected. Score it with **1** bad, **2** decent, **3** good, **4** great (it moves on).
**Space** edits the transcript and **Enter** finishes (and moves on if the clip has a score); the number keys score
while editing too, without moving. **Space Space** skips the clip, putting back any edit; **Enter Enter** puts it
on the special list (heavy breathing and other sounds to try later), keeping its score. **Ctrl+Space** or
**Shift+Space** replays it, **↑/↓** move, and **Alt+L** / **Alt+S** insert `[laughing]` / `[sigh]`. The sorts bring
the likely bad ones to the top (noisiest, most muffled, Whisper unsure). Every change is saved to `review.json` as
you go; if the server is down, the page keeps the changes and sends them when it's back.

What to keep: clean lines of her alone that are transcribed exactly. Reject music, effects, other voices, reverb
and lines where the words don't match. Keep the emotional ones (laughs, shouts, whispers, sighs) if they're clean:
that range is the point. A few hundred good lines (20–40 min) is plenty; more isn't better if it's worse.

**Export train.jsonl** writes the manifest from the clips scored 2+ (or 3+, or 4 only), leaving out special ones, which go to `special.jsonl`. Short kept lines that follow each other in the source are joined into
4–12 s rows, and 40% of the rows get another clip as `ref_audio`, so the LoRA also works with a reference clip.

## 3. Train

Unload VoxCPM2 and the other GPU models in Memorize first (it needs ~21 GB).

```powershell
& $py tools\lora\train.py D:\tts-lora\narrator --name run1
```

Defaults: r 32, α 32, LoRA on the LM and the DiT, lr 1e-4, batch 4 × 2 accumulation, 600 steps with a checkpoint
every 100 (it prints how many epochs that is). Batch 8 spills past 24 GB into system RAM, which is slow and can stall
the PC. With ~4 min of clips, 600 steps (~70 epochs) still improved on 240. It uses VoxCPM's own trainer (`vendor\`,
from VoxCPM 2.0.3, Apache-2.0). Out of memory: `--batch 2 --grad-accum 4`, or `--tokens 4096`.

Each run trains on its own copy of `train.jsonl` (in `runs\<name>\data\`), so exporting again while it trains is
safe. Ctrl+C saves a checkpoint, and the same `--name` resumes on the data it started with; a higher `--steps`
carries a finished run on (`--steps 900` after 600). Loss curves: `tensorboard --logdir D:\tts-lora\narrator\runs`.

## 4. Listen

```powershell
& $py tools\lora\sample.py D:\tts-lora\narrator --name run1 --ref workers\tts\voxcpm\voices\narrator.wav
```

It renders six test lines (plain, `[laughing]`, `[sigh]`, angry, whispered, an everyday sentence) with every
checkpoint: LoRA alone (`lora`), LoRA plus the clip (`ref`), and the clip without a LoRA (`base`). The picker's
**Samples** page plays them side by side. Too many steps shows as ignoring the text, slurring, or noise from the
training clips coming back louder: take the last checkpoint before that.

## 5. Use it

Copy the chosen checkpoint's `lora_weights.safetensors` and `lora_config.json` to
`workers\tts\voxcpm\voices\<name>.lora` (for example `runs\run1\step_0000400` → `voices\narrator-400.lora`) and
restart VoxCPM2 in Memorize. It then shows in VoxCPM2's **LoRA** setting (`lora`), which works with any voice: with
`default` it is the LoRA alone, with a cloned voice the clip guides it as well (**Use the clip's transcript** off
makes that a reference-only clone). The **LoRA strength** setting (`lora_scale`, 0–1.5) scales it per request. All LoRAs in the folder must share one
rank and layer set (the first one sets it). The LoRA layers are built in at load, so the first `.lora` needs a
restart; after that, new or replaced ones swap in on the next request.
