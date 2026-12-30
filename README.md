# MAGI-2 for Forge Neo

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**, based on Sand AI's [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), which makes video and stereo sound together.

> [!Important]
> **Work in progress.** Tested with the real model inside Forge Neo on one 48 GB NVIDIA card with 188 GB of RAM, on Linux. There, 5 seconds take about 3 minutes, 15 seconds about 7 and 30 seconds about 15, with the DMD2 LoRA and 6 steps. With the memory limited to that of a PC with a 12 GB card and 32 GB of RAM, a 5-second video used 8 GB of VRAM. The SSD of that machine was very fast (10 GB/s): a slower one takes longer.

> [!Warning]
> **Non-commercial use only.** MAGI-2 and the code here that comes from it are under the [MAGI Model Community License](LICENSE), which also covers the videos you make and forbids training other models with them. Commercial use needs a written license from Sand AI. See also the [NOTICE](NOTICE).

## Features

- **txt2img and img2img** - Forge's own Generate button makes an MP4 with picture and stereo sound, shown in the result area and saved in Forge's folder for videos. In img2img, the input image is the first frame
- **MAGI-2 preset** - Euler, 16 steps, 640x352
- **Frames** - takes the place of Batch Size when a MAGI-2 checkpoint is selected: 125 frames are 10 seconds at 12.5 FPS, and the longest video has 30 seconds
- **FPS** 12.5 or 25, and **Include sound** for a silent video
- **Smooth to 25 FPS** - at 12.5 FPS, [RIFE](https://github.com/hzwer/Practical-RIFE) draws a frame between every two, much faster than making them with MAGI-2. Cuts between scenes are found and kept clean, and the few mixed frames that MAGI-2 sometimes leaves between two scenes become a clean cut. Its file (23 MB) is downloaded the first time. Very fast gestures can show a smear for one frame
- **Samplers** - Euler, Heun, DPM++ 2M and LCM, all tested with the real model. MAGI-2 brings its own schedule and does not use CFG or the negative prompt
- **LoRAs** with the usual `<lora:name:1>`. With the DMD2 LoRA, 6 steps are enough
- **Any memory size** - the model stays on the disk and is read while the video is made, with as much of it in VRAM and RAM as fits

## Installation

1. In Forge Neo, open **Extensions > Install from URL**, paste the address of this repository, install and restart. At startup the extension installs FFmpeg (`imageio-ffmpeg`) when there is none and, on Windows with an NVIDIA card, Triton, which makes every step faster.
2. Put the checkpoint in `models/Stable-diffusion`, on an SSD: it is read again and again.
3. Put the other files in `models/magi2`.

| File | Where it goes | From |
| --- | --- | --- |
| `magi2_qtip_2bit.safetensors` (137 GB), `magi2_qtip_15_mix.safetensors` (113 GB) or `magi2_w4a8_int.safetensors` (275 GB) | `models/Stable-diffusion` | [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) |
| `qwen3.5_27b_w4a8_int.safetensors` (18 GB) | `models/magi2` | the same |
| `audio_latent_stats.safetensors` | `models/magi2` | the same |
| `config.json` and `model.safetensors` | `models/magi2/turbo_vae` | [sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) |
| `ear_vae_44k.pyt` | `models/magi2/ear_vae/pretrained_weight` | [earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE) |
| `Wan2.2_VAE.pth`, for img2img | `models/magi2` | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| LoRAs | `models/Lora` | the first repository |

The files are found by name: nothing has to be selected in **VAE / Text Encoder**. The **MAGI-2 Video** panel says what is missing.

## Not supported

- Reference images, videos and sounds
- Hires. fix, inpainting, Batch Count above 1 and the scripts of the Script menu
- The checkpoints without experts (`non_moe`), whose experts come in separate files, and the EntroPack ones

## What is here

| Folder | Contents |
| --- | --- |
| `forge_magi2/engine` | The MAGI-2 engine of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI), which reads the 482B model from the SSD piece by piece. Copied and adapted by `tools/sync_engine.py` |
| `forge_magi2/host.py` | What the engine needs from Forge Neo: memory, folders, FFmpeg and Interrupt |
| `forge_magi2/text_encoder.py` | The Qwen3.5-27B prompt encoder on Forge Neo's own Qwen3.5 code |
| `forge_magi2/model.py`, `integration.py`, `ui.py` | MAGI-2 as Forge's loaded model, behind its Generate button, and the panel |
| `forge_magi2/rife` | Smooth to 25 FPS: the RIFE 4.25 network and the search for cuts |
| `tests` | CPU tests against the original nodes, with tiny random models |

## Tests

Run them with the Python of a Forge Neo installation. `MAGI2_FORGE_DIR` points at it.

```bash
python -m unittest discover -s tests
```

## Credits

- **[Sand AI](https://github.com/SandAI-org/MAGI-2)** - MAGI-2 and its inference code. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
- **[alisson-anjos](https://github.com/alisson-anjos/MAGI-2-ComfyUI)** - the ComfyUI nodes this engine comes from, and the smaller [model files](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)
- **[Qwen](https://huggingface.co/Qwen/Qwen3.5-27B)** - the Qwen3.5-27B text encoder and its tokenizer (Apache 2.0)
- **[hzwer](https://github.com/hzwer/Practical-RIFE)** - RIFE 4.25 ([MIT](forge_magi2/rife/LICENSE)), in the [safetensors file](https://huggingface.co/Comfy-Org/Frame-Interpolation) of Comfy-Org
- Turbo-VAED, Wan2.2 VAE and εar-VAE: see the [third-party licenses](forge_magi2/engine/native/licenses/THIRD_PARTY_LICENSES.md)
