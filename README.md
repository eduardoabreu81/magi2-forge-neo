# 🎬 MAGI-2 for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Gradio](https://img.shields.io/badge/Gradio-4.40-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen)](https://github.com/eduardoabreu81/magi2-forge-neo/releases)
![Status](https://img.shields.io/badge/Status-Work_in_progress-orange)
[![License](https://img.shields.io/badge/License-MAGI_(non--commercial)-red)](LICENSE)
[![Wiki](https://img.shields.io/badge/📖-Wiki-blueviolet)](https://github.com/eduardoabreu81/magi2-forge-neo/wiki)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Generate **videos with stereo sound, up to 30 seconds long**, with Sand AI's **[MAGI-2](https://huggingface.co/sand-ai/MAGI-2)** inside Forge Neo - describe the scene, what everyone does and says, or start from a picture, and get an MP4 made with the checkpoint, preset and Generate button you already know.

<p align="center"><img src=".github/images/arm-wrestling.jpg" alt="Three frames of a video: a huge bald sailor arm wrestles a tiny granny in a pirate ship; he turns red while she calmly fixes her glasses; his arm is down on the barrel, she smiles and the pirates cheer" width="900"></p>
<p align="center"><sub>One 5-second video made with this extension: 896x512, refined to 1920x1088. The prompt is <a href="#-tips">below</a>, and the video with sound is in the <a href="https://github.com/eduardoabreu81/magi2-forge-neo/wiki/Examples">Examples</a></sub></p>

> [!Important]
> **Work in progress.** MAGI-2 is a **482-billion-parameter** model: its files take **more than 100 GB** on the disk, and they are read from it again and again, so an SSD is a must. The extension reads the model piece by piece, and with the memory limited to 12 GB of VRAM and 32 GB of RAM it still made 5-second videos.
>
> I tested it with the real model on Linux with an NVIDIA card. On Windows I tested the interface, but not yet the real model.

> [!Warning]
> **Non-commercial use only.** MAGI-2 and the code here that comes from it are under the [MAGI Model Community License](LICENSE), which also covers the videos you make and forbids training other models with them. Commercial use needs a written license from Sand AI. See also the [NOTICE](NOTICE). This extension is not made or endorsed by Sand AI.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [Not supported](#-not-supported)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.1.0 - Videos With Sound In Forge Neo

- **Video and stereo sound together** - up to 30 seconds from a prompt or from a picture, with Forge's own Generate button
- **References** - images, videos and sounds for a person, a place, a motion or a voice
- **Refine to 2x size and 25 FPS** - 896x512 becomes 1920x1088, with new detail
- **Smooth to 25 FPS** - twice the frames in little time, with clean cuts between scenes
- **LoRAs** - with the DMD2 LoRA, 6 steps are enough
- **Runs from the SSD** - the 482B model is read piece by piece, with as much in VRAM and RAM as fits
- **Timelines with Regional Boxes** - write the shots and what each character does

Non-commercial use only: see the [MAGI Model Community License](https://github.com/eduardoabreu81/magi2-forge-neo/blob/main/LICENSE).

Full version history: [Changelog](https://github.com/eduardoabreu81/magi2-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🎬 Video and Sound Together

- **txt2img** - describe the scene, the voices and the sounds, and MAGI-2 makes them together
- **img2img** - your input image becomes the first frame
- Up to **30 seconds**, saved as an MP4 in Forge's folder for videos and shown in the usual result area
- **Frames** takes the place of Batch Size when a MAGI-2 checkpoint is selected
- **Include sound** can be turned off for a silent video

### 🧑‍🤝‍🧑 References

- Add **images, videos and sounds** to the panel, for a person, a place, a motion or a voice
- Each file gets a name to write in the prompt: *@Image1 dances as in @Video1 and speaks with the voice of @Audio1*
- A video lends its picture and motion. Tick **Use the sound of the videos too** for its sound
- Up to 50 images, 10 videos and 10 sounds, with videos and sounds of 2 to 30 seconds each

### ✨ Larger and Smoother

- **Refine to 2x size and 25 FPS** - the refiner of MAGI-2 Preview redraws the finished video with new detail, about twice as large and with twice the frames. It was made for 896x512, which becomes 1920x1088
- **Smooth to 25 FPS** - [RIFE](https://github.com/hzwer/Practical-RIFE) draws a frame between every two, much faster than making them with MAGI-2. Its file (23 MB) is downloaded the first time
- Both keep the cuts between scenes clean

### 🎛️ Familiar Forge Controls

- The **MAGI-2** UI preset sets the size, the sampler and the steps
- **Euler, Heun, DPM++ 2M and LCM**
- **LoRAs** with the usual `<lora:name:1>`
- The prompt, seed and settings are inside each video and in a `.json` file next to it, which can be turned off in **Settings > MAGI-2**
- **Keep the model in RAM between videos**, also in **Settings > MAGI-2**, makes the next video start sooner. The RAM stays in use until you generate with another model
- Changes no Forge Neo file, and other models are not affected

### 🧭 Timelines with Regional Boxes

- **[Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo)** turns its panel into a timeline of shots for MAGI-2, with an action for each character, and writes the caption for you
- Sand AI's own caption format in JSON (`global_layer` and `dynamic_layer`) also works when pasted at the start of the prompt

---

## 🚧 Not supported

- **Hires. fix, inpainting, Batch Count above 1** and the scripts of the Script menu
- **CFG, the negative prompt and Schedule type** - MAGI-2 does not use them
- **Checkpoints without experts** (`non_moe`) and **EntroPack checkpoints in several parts** (`_sharded`)

---

## 📦 Installation

1. In Forge Neo, open **Extensions** → **Install from URL**
2. Paste `https://github.com/eduardoabreu81/magi2-forge-neo`, click **Install** and restart Forge Neo
3. Put one checkpoint in `models/Stable-diffusion`, on an SSD, and the other files in `models/magi2`:

| File | Where it goes | From |
| --- | --- | --- |
| `magi2_qtip_2bit.safetensors` (137 GB), `magi2_qtip_15_mix.safetensors` (113 GB) or `magi2_w4a8_int.safetensors` (275 GB), or an EntroPack one such as `entropack_2b_unified.safetensors` (131 GB) | `models/Stable-diffusion` | [Alissonerdx/MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) |
| Or, to save disk space, the whole folder `magi2_lite25` (87 GB in 41 parts) | `models/Stable-diffusion/magi2_lite25` | [JonathanColetti/MAGI-2-ComfyUI-Turbo](https://huggingface.co/JonathanColetti/MAGI-2-ComfyUI-Turbo/tree/main/diffusion_models/magi2_lite25) |
| `qwen3.5_27b_w4a8_int.safetensors` (18 GB) | `models/magi2` | the same |
| `audio_latent_stats.safetensors` | `models/magi2` | the same |
| `config.json` and `model.safetensors` | `models/magi2/turbo_vae` | [sand-ai/MAGI-2-TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) |
| `ear_vae_44k.pyt` | `models/magi2/ear_vae/pretrained_weight` | [earlab/EAR_VAE](https://huggingface.co/earlab/EAR_VAE) |
| `Wan2.2_VAE.pth`, for img2img and references | `models/magi2` | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| LoRAs | `models/Lora` | the first repository |
| The three `model-0000N-of-00003.safetensors` of the folder `refiner` (13.5 GB), for the refiner | `models/magi2/magi2_refiner` | [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview) |
| `adapters.pt` of the folder `refiner_w1t7_1step_r128` (1.2 GB), for the refiner | `models/magi2/refiner_w1t7_1step_r128` | [gc558/MAGI-2-preview-F1-Distill-RL-LoRAs](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs) |

4. Pick the **MAGI-2** UI preset and the checkpoint. The other files are found by name: nothing has to be selected in **VAE / Text Encoder**. **Files**, in the **MAGI-2 Video** panel, says what is missing

A checkpoint in several parts, like `magi2_lite25`, shows up once in the list, as its first part. Keep `model.safetensors.index.json` in the same folder. `magi2_lite25` is new here: I tested how it opens, but have not made a video with it yet.

At startup the extension installs what it needs and does not find: FFmpeg, and Triton on Windows with an NVIDIA card. **EntroPack** checkpoints need an NVIDIA card and a few more packages: restart Forge Neo after adding the first one.

---

## ⚙️ Recommended Settings

| | Sampler | Steps | LoRA |
| :--- | :--- | :--- | :--- |
| **Best quality** | Euler | 16 | none |
| **Fast** | Euler | 6 | the DMD2 LoRA |

| Frames | Length at 12.5 FPS |
| :--- | :--- |
| 65 | 5 seconds |
| 125 | 10 seconds (the default) |
| 189 | 15 seconds |
| 377 | 30 seconds |

**Size** - 640x352 is the default. Use **896x512** with **Refine**, or when the faces are small.

---

## 💡 Tips

- **Give every visible character something to do.** MAGI-2 moves what the prompt describes, and the others stand still
- **Describe the result, not only the verb** - "his hand ends up underneath, palm up" works better than "she wins"
- **Say where everyone is** and which way they face, and put the times of each shot in the prompt
- **With a reference sound, use 16 steps without the DMD2 LoRA** - with 6 steps the voice came out metallic
- **Start the refiner from 896x512** - from 640x352, one of my videos came out with double outlines
- Make a small version first to check the scene, then the large one with the same seed. The size changes the picture too
- More on the wiki: [Writing Prompts](https://github.com/eduardoabreu81/magi2-forge-neo/wiki/Writing-Prompts), [References](https://github.com/eduardoabreu81/magi2-forge-neo/wiki/References), [Performance and Memory](https://github.com/eduardoabreu81/magi2-forge-neo/wiki/Performance-and-Memory) and [Troubleshooting](https://github.com/eduardoabreu81/magi2-forge-neo/wiki/Troubleshooting)

<details>
<summary><b>✍️ The prompt of the video above</b></summary>

```text
Polished 3D animated comedy film, expressive cartoon faces, soft cinematic light, rich textures. The crowded wooden cabin of a pirate ship, swinging oil lamps, rain on the round windows.

Characters. Granny Pearl: a tiny woman of eighty, silver hair in a bun, round glasses, a knitted lilac shawl over a red pirate coat. Brutus: an enormous sailor of thirty, bald, ginger beard, striped vest, arms as thick as barrels.

Staging: seen from the side. Brutus is on the left of the frame and faces right. Granny Pearl is on the right of the frame and faces left. They sit half a meter apart with a wooden barrel between them. Both wrestle with their right arm: right elbows on the barrel, right hands locked together above its center. Behind the barrel, three pirates lean in, clapping and shouting all the time.

One shot, 0 to 5 seconds, slow push in. Brutus trembles, his face turns red, his cheeks puff and sweat runs down his forehead while he pushes with his whole body. Granny Pearl does not move her right arm at all; with her free left hand she calmly lifts her glasses, blinks at him and says in a sweet old voice: "Have we started, dear?" Then Granny Pearl wins: in one quick move both locked hands swing down sideways toward the camera, like a falling lever, and slam onto the front edge of the barrel, the edge nearest to the viewer. The back of Brutus's big hand hits the wood and stays trapped underneath, palm up; Granny Pearl's small hand, still locked in his, is on top and holds it down. Only his arm goes down: Brutus stays seated on the left with his chest and head upright, leaning a little toward his beaten arm, and he stares down at his trapped hand with his mouth open. The barrel shakes, Brutus's eyes pop wide open, Granny Pearl sits perfectly upright and smiles, and the pirates throw their hats in the air.

Audio: rain, creaking wood, clapping and cheering pirates, Brutus groaning, Granny Pearl's sweet voice, one loud wooden slam, a roar of laughter.
```

</details>

---

## 📄 Credits

- **[Sand AI](https://github.com/SandAI-org/MAGI-2)** - MAGI-2 and its inference code. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
- **[alisson-anjos](https://github.com/alisson-anjos/MAGI-2-ComfyUI)** - the ComfyUI nodes this engine comes from, adapted to Forge Neo in `forge_magi2/engine`, and the smaller [model files](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)
- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[Qwen](https://huggingface.co/Qwen/Qwen3.5-27B)** - the Qwen3.5-27B text encoder and its tokenizer (Apache 2.0)
- **[hzwer](https://github.com/hzwer/Practical-RIFE)** - RIFE 4.25 ([MIT](forge_magi2/rife/LICENSE)), in the [safetensors file](https://huggingface.co/Comfy-Org/Frame-Interpolation) of Comfy-Org
- **[Jonathan Coletti](https://github.com/JonathanColetti/Video-Model-Compressor)** - Video Model Compressor and the 87 GB `magi2_lite25`
- **[gc558](https://huggingface.co/gc558/MAGI-2-preview-F1-Distill-RL-LoRAs)** - the LoRA that lets the refiner work in one step
- **[ModelScope](https://github.com/modelscope/entropack)** - EntroPack (Apache 2.0)
- Turbo-VAED, Wan2.2 VAE and εar-VAE: see the [third-party licenses](forge_magi2/engine/native/licenses/THIRD_PARTY_LICENSES.md)

---

## 📜 License

[MAGI Model Community License](LICENSE), non-commercial. The parts from other projects keep their own licenses.

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[📖 Wiki](https://github.com/eduardoabreu81/magi2-forge-neo/wiki)** • **[Report Bug](https://github.com/eduardoabreu81/magi2-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/magi2-forge-neo/issues)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
