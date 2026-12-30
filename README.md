# MAGI-2 for Forge Neo

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**, based on Sand AI's [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), which makes video and stereo sound together.

> [!Important]
> **Work in progress.** Tested with the real model inside Forge Neo on one 48 GB NVIDIA card with 188 GB of RAM, on Linux. There, with the DMD2 LoRA and 6 steps, 5 seconds in 640x352 take about 1 minute and 40 seconds, and 5 seconds in 1920x1088 with the refiner about 5 and a half minutes. With the memory limited to that of a PC with a 12 GB card and 32 GB of RAM, a 5-second video used 8 GB of VRAM, and with an EntroPack file and the refiner 11.6 GB of VRAM and 24 GB of RAM. The SSD of that machine was very fast (10 GB/s): a slower one takes longer.

> [!Warning]
> **Non-commercial use only.** MAGI-2 and the code here that comes from it are under the [MAGI Model Community License](LICENSE), which also covers the videos you make and forbids training other models with them. Commercial use needs a written license from Sand AI. See also the [NOTICE](NOTICE).

## Features

- **txt2img and img2img** - Forge's own Generate button makes an MP4 with picture and stereo sound, shown in the result area and saved in Forge's folder for videos. In img2img, the input image is the first frame
- **MAGI-2 preset** - Euler, 16 steps, 640x352
- **Frames** - takes the place of Batch Size when a MAGI-2 checkpoint is selected: 125 frames are 10 seconds at 12.5 FPS, and the longest video has 30 seconds
- **FPS** 12.5 or 25, and **Include sound** for a silent video
- **Smooth to 25 FPS** - at 12.5 FPS, [RIFE](https://github.com/hzwer/Practical-RIFE) draws a frame between every two, much faster than making them with MAGI-2. Cuts between scenes are found and kept clean, and the few mixed frames that MAGI-2 sometimes leaves between two scenes become a clean cut. Its file (23 MB) is downloaded the first time. Very fast gestures can show a smear for one frame
- **Refine to 2x size and 25 FPS** - the refiner of MAGI-2 Preview redraws the finished video in one step, about twice as large and with twice the frames: 640x352 becomes 1360x752, and 896x512, the size it was made for, becomes 1920x1088
- **EntroPack checkpoints** (NVIDIA cards) - files that the card unpacks by itself. The 2-bit one (131 GB) is a little smaller than the QTIP 2-bit and took twice as long per step on the card I tested
- **Keep the model in RAM between videos**, in **Settings > MAGI-2** - the next video starts sooner (76 seconds instead of 101 for 5 seconds of video). The RAM stays in use until you generate with another model
- **References** - images, videos and sounds in the panel, for a person, a place, a motion or a voice. Each file gets a name to write in the prompt: *@Image1 dances as in @Video1 and speaks with the voice of @Audio1*. A video lends its picture and motion; tick **Use the sound of the videos too** for its sound. With a reference sound, use 16 steps without a fast LoRA: with 6 steps the voice came out metallic. Up to 50 images, 10 videos and 10 sounds, videos and sounds of 2 to 30 seconds each; more of them take more memory and time
- **Captions as JSON** - Sand AI's own caption format (`global_layer` and `dynamic_layer`) at the start of the prompt becomes the text MAGI-2 was trained with. [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) writes it from a timeline of shots
- **Settings of each video** - a `.json` file next to the MP4 has its prompt, seed and settings, which are inside the video too. It can be turned off in **Settings > MAGI-2**
- **Samplers** - Euler, Heun, DPM++ 2M and LCM, all tested with the real model. MAGI-2 brings its own schedule and does not use CFG or the negative prompt
- **LoRAs** with the usual `<lora:name:1>`. With the DMD2 LoRA, 6 steps are enough
- **Any memory size** - the model stays on the disk and is read while the video is made, with as much of it in VRAM and RAM as fits

## Installation

1. In Forge Neo, open **Extensions > Install from URL**, paste the address of this repository, install and restart. At startup the extension installs FFmpeg (`imageio-ffmpeg`) when there is none and, on Windows with an NVIDIA card, Triton, which makes every step faster. When a file with `entropack` in its name is in the checkpoint folder, it also installs what unpacks it (`entropack`, `dahuffman` and `cupy`): restart Forge Neo after adding the first one.
2. Put the checkpoint in `models/Stable-diffusion`, on an SSD: it is read again and again.
3. Put the other files in `models/magi2`.

| File | Where it goes | From |
| --- | --- | --- |
| `magi2_qtip_2bit.safetensors` (137 GB), `magi2_qtip_15_mix.safetensors` (113 GB) or `magi2_w4a8_int.safetensors` (275 GB), or an EntroPack one such as `entropack_2b_unified.safetensors` (131 GB) | `models/Stable-diffusion` | [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) |
| `qwen3.5_27b_w4a8_int.safetensors` (18 GB) | `models/magi2` | the same |
| `audio_latent_stats.safetensors` | `models/magi2` | the same |
| `config.json` and `model.safetensors` | `models/magi2/turbo_vae` | [sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) |
| `ear_vae_44k.pyt` | `models/magi2/ear_vae/pretrained_weight` | [earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE) |
| `Wan2.2_VAE.pth`, for img2img and references | `models/magi2` | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| LoRAs | `models/Lora` | the first repository |
| The three `model-0000N-of-00003.safetensors` of the folder `refiner` (13.5 GB), for the refiner | `models/magi2/magi2_refiner` | [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview) |
| `adapters.pt` of the folder `refiner_w1t7_1step_r128` (1.2 GB), for the refiner | `models/magi2/refiner_w1t7_1step_r128` | [gc558/MAGI-2-preview-F1-Distill-RL-LoRAs](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs) |

The files are found by name: nothing has to be selected in **VAE / Text Encoder**. The **MAGI-2 Video** panel says what is missing.

## Not supported

- Hires. fix, inpainting, Batch Count above 1 and the scripts of the Script menu
- The checkpoints without experts (`non_moe`), whose experts come in separate files, and the EntroPack ones in several parts (`_sharded`)

## What is here

| Folder | Contents |
| --- | --- |
| `forge_magi2/engine` | The MAGI-2 engine of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI), which reads the 482B model from the SSD piece by piece. Copied and adapted by `tools/sync_engine.py` |
| `forge_magi2/host.py` | What the engine needs from Forge Neo: memory, folders, FFmpeg and Interrupt |
| `forge_magi2/text_encoder.py` | The Qwen3.5-27B prompt encoder on Forge Neo's own Qwen3.5 code; `vision.py` is how it sees the references |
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
- **[gc558](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs)** - the LoRA that lets the refiner work in one step
- **[ModelScope](https://github.com/modelscope/entropack)** - EntroPack (Apache 2.0)
- Turbo-VAED, Wan2.2 VAE and εar-VAE: see the [third-party licenses](forge_magi2/engine/native/licenses/THIRD_PARTY_LICENSES.md)
