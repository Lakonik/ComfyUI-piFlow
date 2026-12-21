# pi-H3: Video Generation in 2–4 Steps Without a VAE Decoder

<a href="https://hanshengchen.com/blog/pi-h3/"><img src="https://hanshengchen.com/blog/pi-h3/teaser.jpg" width="500" alt=""/></a>

pi-H3 distills [MiniMax H3](https://www.minimax.io/blog/minimax-h3) into a 2- or 4-step generator of video with synchronized audio, and can predict the video frames directly without a VAE decoder. Read more in our [blog post](https://hanshengchen.com/blog/pi-h3/).

**pi-H3 1.5 update:** pi-H3 1.5 improves image-to-video consistency and slightly reduces flickering over pi-H3 1.0, thanks to updated pi-Flow v2 and DWD training. With the retuned pi-Flow v2, image-to-video results drift much less from the input image over the course of the video. For DWD, pi-H3 1.0 learned only from the native VAE decoder, which carried over its flicker; pi-H3 1.5 mitigates this by adding the experimental self-distillation from the [DWD paper](https://arxiv.org/abs/2611.22287). Overall quality is higher, but pi-H3 1.5 is more sensitive to the prompt. Detailed prompts in the [official MiniMax H3 format](https://huggingface.co/MiniMaxAI/MiniMax-H3#prompting-guidance) give the best results, while short or loosely formatted prompts can turn out worse than with pi-H3 1.0. pi-H3 1.5 also uses a simplified sampling schedule, `max_raw_t=1.0` and `final_step_size_scale=0.5` for both 2 and 4 steps.

**The workflows are updated for pi-H3 1.5. Please use the latest version.** The [pi-H3 1.0 workflows](#pi-h3-10-workflows) are kept in [workflows/legacy/pi-H3-1.0](../workflows/legacy/pi-H3-1.0) for the pi-H3 1.0 adapters only.

## Speed

The pi-H3 DWD workflows are the fastest way to generate MiniMax H3 videos. The tables show end-to-end times for warm runs with the prompt already encoded. We used two sampling steps, INT8 ConvRot weights, and CUDA 13 on an RTX 3090 with [gpu-unlock](https://github.com/zagitta/gpu-unlock).

### Built-in Spark-Attn

| Resolution | 5 s | 10 s | 15 s |
|---|---|---|---|
| 864x480 | 14.5 s | 35.5 s | 59.1 s |
| 1344x768 | 33.7 s | 76.6 s | 135.2 s |

### Spark-Attn extension

| Resolution | 5 s | 10 s | 15 s |
|---|---|---|---|
| 864x480 | 14.6 s | 36.4 s | 73.2 s |
| 1344x768 | 34.6 s | 80.6 s | 147.7 s |

### Sol-Attn extension

| Resolution | 5 s | 10 s | 15 s |
|---|---|---|---|
| 864x480 | 14.6 s | 40.2 s | 81.7 s |
| 1344x768 | 41.0 s | 114.2 s | 234.1 s |

For more RTX 3090 timings and VRAM measurements, see the [community benchmarks in issue #57](https://github.com/Lakonik/ComfyUI-piFlow/issues/57).

## Workflows

This repo provides video generation [workflows](../workflows) based on MiniMax H3.

Supports the MiniMax H3 FL2VA model (first-last-frame to video and audio), which generates video with synchronized audio from a text prompt, optionally conditioned on a first frame, a last frame, or both.

pi-H3 1.5 provides 2-step and 4-step adapters. We recommend the DWD workflow, whose adapters predict the video frames directly at the last step, so the video skips the VAE decoder.

Please download the workflow below and drag it into ComfyUI to load it. Set `steps` on the `pi-H3 Adapter (2 or 4 steps)` node to switch between the 2-step and 4-step adapters.

| | Built-in Spark-Attn (recommended) | Spark-Attn extension | Sol-Attn extension |
|--|---|---|---|
| DWD | [pi-H3-1_5-DWD.json](../workflows/pi-H3-1_5-DWD.json) | [SM86](../workflows/pi-H3-1_5-DWD-Spark-SM86.json), [SM89](../workflows/pi-H3-1_5-DWD-Spark-SM89.json), [SM120](../workflows/pi-H3-1_5-DWD-Spark-SM120.json) | [pi-H3-1_5-DWD-KJ-Sol.json](../workflows/pi-H3-1_5-DWD-KJ-Sol.json) |
| Without DWD | [pi-H3-1_5.json](../workflows/pi-H3-1_5.json) | [SM86](../workflows/pi-H3-1_5-Spark-SM86.json), [SM89](../workflows/pi-H3-1_5-Spark-SM89.json), [SM120](../workflows/pi-H3-1_5-Spark-SM120.json) | [pi-H3-1_5-KJ-Sol.json](../workflows/pi-H3-1_5-KJ-Sol.json) |

### Sparse attention

Every pi-H3 workflow uses sparse attention to speed up sampling. The three columns of the table above differ only in which one they use. To turn it off, bypass the sparse attention node. The workflow still works, just slower.

#### Built-in Spark-Attn (recommended)

Built-in Spark-Attn requires ComfyUI 0.48.0 or newer and a supported GPU. ComfyUI falls back to dense attention when the Spark kernel is unavailable.

#### Spark-Attn extension

Choose the workflow for your GPU. Use SM86 for RTX 30 series, SM89 for RTX 40 series, or SM120 for RTX 50 series and RTX PRO Blackwell. With ComfyUI 0.48.x, use Spark-H3 0.2.1 or newer. [Issue #56](https://github.com/Lakonik/ComfyUI-piFlow/issues/56)

To install the extension:

1. Download the latest archive for your OS and GPU from the [Spark-H3 releases](https://github.com/zechengtang/Spark-H3/releases), e.g. `ComfyUI-Spark-H3-0.2.1-linux-x86_64-sm86-cu130.zip` for an RTX 30 series GPU on Linux.
2. Extract it into your ComfyUI `custom_nodes` directory and run its installer with the Python that runs ComfyUI:
   ```bash
   # in your ComfyUI `custom_nodes` directory
   unzip ComfyUI-Spark-H3-0.2.1-linux-x86_64-sm86-cu130.zip
   python ComfyUI-Spark-H3/install.py
   ```
3. Restart ComfyUI.

#### Sol-Attn extension

The Sol-Attn extension requires a GPU supported by Triton. It was slower than built-in Spark-Attn on the RTX 3090 for the longer clips in the [speed tables](#speed).

To install the extension:

1. Install [Triton](https://github.com/triton-lang/triton) in the Python that runs ComfyUI (on Windows, use [triton-windows](https://github.com/woct0rdho/triton-windows)).
2. Clone the extension into your ComfyUI `custom_nodes` directory:
   ```bash
   # in your ComfyUI `custom_nodes` directory
   git clone https://github.com/kijai/ComfyUI-SolAttn_triton
   ```
3. Restart ComfyUI.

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
