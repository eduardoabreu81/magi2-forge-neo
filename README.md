# MAGI-2 for Forge Neo

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**, based on Sand AI's [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), which makes video and stereo sound together.

> [!Important]
> **Work in progress.** This repository holds the engine and its CPU tests. It has no interface yet, so installing it adds nothing to Forge Neo.

> [!Warning]
> **Non-commercial use only.** MAGI-2 and the code here that comes from it are under the [MAGI Model Community License](LICENSE), which also covers the videos you make and forbids training other models with them. Commercial use needs a written license from Sand AI. See also the [NOTICE](NOTICE).

## What is here

| Folder | Contents |
| --- | --- |
| `forge_magi2/engine` | The MAGI-2 engine of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI), which reads the 482B model from the SSD piece by piece. Copied and adapted by `tools/sync_engine.py` |
| `forge_magi2/host.py` | What the engine needs from Forge Neo: memory, folders, FFmpeg and Interrupt |
| `forge_magi2/text_encoder.py` | The Qwen3.5-27B prompt encoder on Forge Neo's own Qwen3.5 code |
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
- Turbo-VAED, Wan2.2 VAE and εar-VAE: see the [third-party licenses](forge_magi2/engine/native/licenses/THIRD_PARTY_LICENSES.md)
