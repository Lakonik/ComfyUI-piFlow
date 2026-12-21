# ComfyUI Nodes for pi-H3, AsymFlow, and pi-Flow

**ComfyUI-piFlow** is a collection of custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) that implement the following model families:
- **pi-H3**
  <br>
  The fastest MiniMax H3. 2–4 steps, no VAE decoder.
  <br>
  **[[Workflows](docs/piH3.md)]**
  <br>
  **The workflows are updated for pi-H3 1.5. Please use the latest version.**

  <img src="https://hanshengchen.com/blog/pi-h3/teaser.jpg" width=250 alt=""/>

- **AsymFlow**
  <br>
  Generates realistic images in pixel space. 
  <br>
  **[[Workflows](docs/AsymFlow.md)]**

  <img src="https://raw.githubusercontent.com/Lakonik/LakonLab/refs/heads/main/docs/assets/asymflow/asymflow_teaser.jpg" width=250 alt=""/>

- **pi-Flow**
  <br>
  Fast few-step generation.
  <br>
  **[[Workflows](docs/piFlow.md)]**

  <img src="https://raw.githubusercontent.com/Lakonik/LakonLab/refs/heads/main/docs/assets/piflow/piflow_teaser.jpg" width=250 alt=""/>

## Installation

**This extension requires ComfyUI version 0.45.0 or higher**. Older ComfyUI releases are no longer supported.

**Please uninstall any non-official pi-H3, AsymFlow, or pi-Flow extensions before installing this extension**, as they may cause compatibility issues.

Clone this repo into your ComfyUI `custom_nodes` directory.
```bash
# run the following command in your ComfyUI `custom_nodes` directory
git clone https://github.com/Lakonik/ComfyUI-piFlow
```

## License

This code repository is licensed under the Apache-2.0 License. Models used in the workflows are subject to their own respective licenses.

## Changelog

- **v1.4.4** (2026-12-21)
  - Use built-in Spark-Attn in the standard pi-H3 workflows on ComfyUI 0.48.0 or newer ([#56](https://github.com/Lakonik/ComfyUI-piFlow/issues/56)).
  - Fix GMFlow on PyTorch builds without `torch.jit.script` ([#59](https://github.com/Lakonik/ComfyUI-piFlow/issues/59)).
  - Fix Diffusers LoRA loading for non-Flux.2 models ([#60](https://github.com/Lakonik/ComfyUI-piFlow/issues/60)).
  - Fix a pi-Flow sampler crash on ComfyUI 0.49.0 ([#62](https://github.com/Lakonik/ComfyUI-piFlow/issues/62)).

- **v1.4.3** (2026-12-02)
  - Add pi-H3 1.5 workflows, now the recommended pi-H3 workflows. The pi-H3 1.0 workflows move to `workflows/legacy/pi-H3-1.0`.
  - Fix the `expected scalar type BFloat16 but found Half` error of the pi-H3 DWD head without dynamic VRAM ([#44](https://github.com/Lakonik/ComfyUI-piFlow/issues/44)).
  - Remove the Spark-H3 workaround from the pi-H3 docs, as the Spark-H3 Linux archives for RTX 30 and 40 series GPUs are fixed ([#47](https://github.com/Lakonik/ComfyUI-piFlow/issues/47)).

- **v1.4.2** (2026-11-21)
  - Add pi-H3 workflows with Spark-Attn ([Spark-H3](https://github.com/zechengtang/Spark-H3)), now the recommended pi-H3 workflows.
  - Add the speed benchmark of the pi-H3 Spark-Attn workflow.

- **v1.4.1** (2026-11-21)
  - Add pi-H3 workflows with Kijai's BF16 Sol-Attn ([ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton)), now the recommended pi-H3 workflows.
  - Turn off `extra_tokens` of ComfyUI's built-in Sol-Attn in the pi-H3 workflows, which left block seams in the videos.
  - Update the pi-H3 speed benchmarks.
  - Fix the memory leak warning of `MiniMaxH3DWD` when the pi-H3 DWD adapter is reloaded ([#40](https://github.com/Lakonik/ComfyUI-piFlow/issues/40)).
  - Fix adapter loading on packed W4A8/W6A8 base models ([#41](https://github.com/Lakonik/ComfyUI-piFlow/pull/41)).

- **v1.4.0** (2026-11-21)
  - Add pi-H3 nodes and workflows for MiniMax H3 (2-step and 4-step, with and without DWD).
  - Require ComfyUI v0.45.0 or newer.

- **v1.3.6** (2026-09-03)
  - Improve model loading and reuse for pi-Flow and AsymFlow workflows ([#35](https://github.com/Lakonik/ComfyUI-piFlow/issues/35)).
  - Refactor pi-Flow policy rollout to match latest LakonLab implementation.  

- **v1.3.5** (2026-09-01)
  - Support loading ComfyUI-native INT8 ConvRot models ([#39](https://github.com/Lakonik/ComfyUI-piFlow/issues/39)).

- **v1.3.4** (2026-08-08)
  - Fix an incompatibility that caused MiniMax H3 workflows to fail during live preview ([#38](https://github.com/Lakonik/ComfyUI-piFlow/issues/38)).

- **v1.3.3** (2026-07-25)
  - Require ComfyUI v0.23.0 or newer and fix pi-Flow sampling with the current `ModelPatcher.prepare_state` API ([#36](https://github.com/Lakonik/ComfyUI-piFlow/issues/36), [#37](https://github.com/Lakonik/ComfyUI-piFlow/issues/37)).

- **v1.3.2** (2026-05-23)
  - Fix AsymFLUX.2 patchification rounding.

- **v1.3.1** (2026-05-20)
  - Fix AsymFLUX.2 VRAM predictor ([#32](https://github.com/Lakonik/ComfyUI-piFlow/pull/32)).

- **v1.3.0** (2026-05-20)
  - Add AsymFlow nodes and workflows for AsymFLUX.2 klein 9B.

- **v1.2.0** (2026-05-17)
  - Target latest ComfyUI only (`requires-comfyui >= 0.17.0`); older releases are no longer supported.
  - Update Qwen, Flux, and Flux.2 model shims for current ComfyUI reference/edit conditioning APIs.
  - Fix Flux/Flux.2 loader compatibility with current normalization key names and latest model loading behavior.
  - Add sampler support for multiple active/regional pi-Flow conditionings through composite policy blending.

- **v1.1.5** (2026-01-18)
  - Fix a compatibility issue with ComfyUI-GGUF commit `58625e1`.
  - Add support for loading metadata from GGUF pi-Flow models.

- **v1.1.4** (2025-12-18)
  - Fix a bug in the example pi-Flux.2 editing workflow where a load image node is disconnected from the main graph. 

- **v1.1.3** (2025-12-18)
  - Add pi-Flux.2 models and workflow for text-to-image generation and multi-image editing.
  - Add GGUF support for pi-Flow models.
  - Fix compatibility for ComfyUI v0.4.0 (new quantization)
  - Fix dtype mismatch issues in GMFlow output layers
  - Improve GMFlow numerical stability

- **v1.0.5** (2025-11-11)
  - Add experimental support for polynomial-based DX policy.
  - Update README.md and pi-Flux workflow (highlighting the FluxGuidance setting).

- **v1.0.4** (2025-11-09)
  - Fix a bug in GM-Qwen when running in BF16 precision.

- **v1.0.3** (2025-11-09)
  - Add support for scaled FP8 base models.
