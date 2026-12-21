# pi-H3: Video Generation in 2–4 Steps Without a VAE Decoder

<a href="https://hanshengchen.com/blog/pi-h3/"><img src="https://hanshengchen.com/blog/pi-h3/teaser.jpg" width="500" alt=""/></a>

pi-H3 distills [MiniMax H3](https://www.minimax.io/blog/minimax-h3) into a 2- or 4-step generator of video with synchronized audio, and can predict the video frames directly without a VAE decoder. Read more in our [blog post](https://hanshengchen.com/blog/pi-h3/).

**pi-H3 1.5 update:** pi-H3 1.5 improves image-to-video consistency and slightly reduces flickering over pi-H3 1.0, thanks to updated pi-Flow v2 and DWD training. With the retuned pi-Flow v2, image-to-video results drift much less from the input image over the course of the video. For DWD, pi-H3 1.0 learned only from the native VAE decoder, which carried over its flicker; pi-H3 1.5 mitigates this by adding the experimental self-distillation from the [DWD paper](https://arxiv.org/abs/2611.22287). Overall quality is higher, but pi-H3 1.5 is more sensitive to the prompt. Detailed prompts in the [official MiniMax H3 format](https://huggingface.co/MiniMaxAI/MiniMax-H3#prompting-guidance) give the best results, while short or loosely formatted prompts can turn out worse than with pi-H3 1.0. pi-H3 1.5 also uses a simplified sampling schedule, `max_raw_t=1.0` and `final_step_size_scale=0.5` for both 2 and 4 steps.

**The workflows are updated for pi-H3 1.5. Please use the latest version.** The [pi-H3 1.0 workflows](#pi-h3-10-workflows) are kept in [workflows/legacy/pi-H3-1.0](../workflows/legacy/pi-H3-1.0) for the pi-H3 1.0 adapters only.

## Speed

The pi-H3 DWD workflows are the fastest way to generate MiniMax H3 videos. The tables show end-to-end times for warm runs with the prompt already encoded. We used two sampling steps, INT8 ConvRot weights, and CUDA 13 on an RTX 3090 with [gpu-unlock](https://github.com/zagitta/gpu-unlock).

pi-H3-DWD-Spark workflow ([Spark-Attn](https://github.com/zechengtang/Spark-H3), recommended):

| Resolution | 5 s | 10 s | 15 s |
|---|---|---|---|
| 864x480 | 14.6 s | 36.4 s | 73.2 s |
| 1344x768 | 34.6 s | 80.6 s | 147.7 s |

pi-H3-DWD-KJ-Sol workflow (Kijai's [Sol-Attn](https://github.com/kijai/ComfyUI-SolAttn_triton)):

| Resolution | 5 s | 10 s | 15 s |
|---|---|---|---|
| 864x480 | 14.6 s | 40.2 s | 81.7 s |
| 1344x768 | 41.0 s | 114.2 s | 234.1 s |

pi-H3-DWD workflow (ComfyUI's built-in Sol-Attn):

| Resolution | 5 s | 10 s | 15 s |
|---|---|---|---|
| 864x480 | 14.3 s | 36.7 s | 74.0 s |
| 1344x768 | 35.9 s | 87.2 s | 164.6 s |

Two caveats that move these numbers more than swapping the workflow does, both measured on a
**locked** (stock clock) RTX 3090:

- **The first run after a boot is about 2× slower** — the identical job takes 36.0 s cold and
  18.0 s warm at 544x960 / 124 frames. The gap is the OS page cache, not scheduling: restarting
  ComfyUI does not reset it, only dropping the cache or running something else does. The tables
  above assume a warm card, so a first-run measurement will look like a regression when it isn't.
- **Peak VRAM does not grow with duration.** 5 s peaked at 23.33 GB and 15 s at 22.17 GB on the
  same stack, so a card that fits a 15 s clip also fits a 5 s one at the same high-water mark —
  duration buys time, not memory.

For predicting a case that isn't in the tables, four warm runs fit
`render ≈ 1.07e-11 × (pixels × frames)^1.57` within ±7% over a 3× range: doubling duration costs
about 3.05×, doubling pixel count about 3.22×. It is a shape, not an absolute — it predicts 13.0 s
for 864x480 / 5 s against the 14.6 s in the table above, so an unlocked card sits roughly 10% under
the curve.

Measured rows with raw logs: [h3-3090-bench](https://github.com/yanbangqing-beep/h3-3090-bench) (MIT).

## Workflows

This repo provides video generation [workflows](../workflows) based on MiniMax H3.

Supports the MiniMax H3 FL2VA model (first-last-frame to video and audio), which generates video with synchronized audio from a text prompt, optionally conditioned on a first frame, a last frame, or both.

pi-H3 1.5 provides 2-step and 4-step adapters. We recommend the DWD workflow, whose adapters predict the video frames directly at the last step, so the video skips the VAE decoder.

Please download the workflow below and drag it into ComfyUI to load it. Set `steps` on the `pi-H3 Adapter (2 or 4 steps)` node to switch between the 2-step and 4-step adapters.

- **pi-H3-1_5-DWD-Spark workflow**: video predicted by DWD, with [Spark-Attn](#spark-attn) (**strongly recommended**, needs [Spark-H3](#spark-attn)). Download the version for your GPU: [RTX 30 series (SM86)](../workflows/pi-H3-1_5-DWD-Spark-SM86.json), [RTX 40 series (SM89)](../workflows/pi-H3-1_5-DWD-Spark-SM89.json), or [RTX 50 series and RTX PRO Blackwell (SM120)](../workflows/pi-H3-1_5-DWD-Spark-SM120.json).

All workflows are listed below. Pick a row (with or without DWD) and a sparse attention, and for Spark-Attn the version for your GPU. The workflows without DWD decode the video with the VAE.

| | Spark-Attn (recommended) | Kijai's Sol-Attn | ComfyUI's built-in Sol-Attn |
|---|---|---|---|
| DWD | [SM86](../workflows/pi-H3-1_5-DWD-Spark-SM86.json), [SM89](../workflows/pi-H3-1_5-DWD-Spark-SM89.json), [SM120](../workflows/pi-H3-1_5-DWD-Spark-SM120.json) | [pi-H3-1_5-DWD-KJ-Sol.json](../workflows/pi-H3-1_5-DWD-KJ-Sol.json) | [pi-H3-1_5-DWD.json](../workflows/pi-H3-1_5-DWD.json) |
| Without DWD | [SM86](../workflows/pi-H3-1_5-Spark-SM86.json), [SM89](../workflows/pi-H3-1_5-Spark-SM89.json), [SM120](../workflows/pi-H3-1_5-Spark-SM120.json) | [pi-H3-1_5-KJ-Sol.json](../workflows/pi-H3-1_5-KJ-Sol.json) | [pi-H3-1_5.json](../workflows/pi-H3-1_5.json) |

### Sparse attention

All pi-H3 workflows use sparse attention to speed up sampling. Bypass the sparse attention node in any workflow to use dense attention.

#### Spark-Attn

[Spark-Attn](https://github.com/zechengtang/Spark-H3) is a block sparse attention method for MiniMax H3 that groups similar tokens into blocks and reweights the tokens it approximates. Of the three options, it keeps pi-H3 videos the closest to dense attention. The Spark-Attn workflows run its `MiniMax H3 Spark Attention` node in `speed` mode, so every step is sparse. The node is built for one GPU architecture, so use the workflow for your GPU.

To install it, download the [Spark-H3 release](https://github.com/zechengtang/Spark-H3/releases) archive for your operating system and GPU (e.g. `ComfyUI-Spark-H3-0.2.1-linux-x86_64-sm86-cu130.zip` for an RTX 30 series GPU on Linux), extract it into your ComfyUI `custom_nodes` directory, and run its installer with the Python that runs ComfyUI:
```bash
# run the following commands in your ComfyUI `custom_nodes` directory
unzip ComfyUI-Spark-H3-0.2.1-linux-x86_64-sm86-cu130.zip
python ComfyUI-Spark-H3/install.py
```

Restart ComfyUI after installing or updating Spark-H3. For ComfyUI 0.48.x, use Spark-H3 0.2.1 or newer to avoid the missing `spark_attn` argument error. [Issue #56](https://github.com/Lakonik/ComfyUI-piFlow/issues/56)

On ComfyUI 0.48.0 or newer, you can also replace the Spark-H3 node with the built-in **Model Sparse Attention** node and set `method` to `spark-attn`.

#### Kijai's Sol-Attn

The KJ-Sol workflows use the BF16 Sol-Attn of Kijai's [ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton) (the `Patch Sol-Attn` node), which works on any GPU that Triton supports. To install it, clone it into your ComfyUI `custom_nodes` directory. It needs [Triton](https://github.com/triton-lang/triton) (on Windows, [triton-windows](https://github.com/woct0rdho/triton-windows)).
```bash
# run the following command in your ComfyUI `custom_nodes` directory
git clone https://github.com/kijai/ComfyUI-SolAttn_triton
```

Its Triton kernels are compiled and tuned on the first run, so the first video takes longer.

#### ComfyUI's built-in Sol-Attn

ComfyUI's built-in Sol-Attn (the `Model Sparse Attention` node) needs no extra installation, but it runs in INT8 and visibly degrades pi-H3 videos.

### Model links

Base model

- Download [minimax_h3_fl2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) and save it to
<br>`models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors`

pi-H3 DWD adapters

- Download [pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors) and save it to 
<br>`models/loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors`

  Alternative fp16 version: [pi_h3_1_5_2step_dwd_adapter/diffusion_pytorch_model.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_2step_dwd_adapter/diffusion_pytorch_model.safetensors)

- Download [pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors) and save it to 
<br>`models/loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors`

  Alternative fp16 version: [pi_h3_1_5_4step_dwd_adapter/diffusion_pytorch_model.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_4step_dwd_adapter/diffusion_pytorch_model.safetensors)

pi-H3 adapters for the workflow without DWD

- Download [pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors) and save it to 
<br>`models/loras/pi_h3_1_5_2step_adapter.safetensors`

- Download [pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors](https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors) and save it to 
<br>`models/loras/pi_h3_1_5_4step_adapter.safetensors`

Text encoder

- Download [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) and save it to
<br>`models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`

VAE

- Download [minimax_h3_video_vae_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) and save it to
<br>`models/vae/minimax_h3_video_vae_int8_convrot.safetensors`

  The video VAE only encodes the first and last frames, and decodes the video in the workflow without DWD.

- Download [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) and save it to
<br>`models/vae/minimax_h3_audio_vae_fp32.safetensors`

### Sampler steps

`steps` on `pi-H3 Adapter (2 or 4 steps)` selects the 2-step or 4-step adapter. `pi-Flow Scheduler` uses `max_raw_t` 1.0 and `final_step_size_scale` 0.5 for both.

### pi-H3 1.0 workflows

The pi-H3 1.0 workflows are in [workflows/legacy/pi-H3-1.0](../workflows/legacy/pi-H3-1.0). They use the pi-H3 1.0 adapters, linked in each workflow's note.

## Troubleshooting

- **`No DWD pixels for this latent` on ROCm.** Try adding `--disable-dynamic-vram` to your ComfyUI launch options, replacing `--enable-dynamic-vram` if present. Restart ComfyUI and rerun the workflow. [Issue #55](https://github.com/Lakonik/ComfyUI-piFlow/issues/55)
