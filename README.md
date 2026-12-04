<p align="center"><img src="assets/noiradevilnodes-wordmark.png" alt="NoiraDEVILNodes — MiniMax H3 acceleration for ComfyUI" width="100%"></p>

<p align="center">
  <a href="#demonstrations">Watch demos</a> ·
  <a href="INSTALL.md">Install</a> ·
  <a href="#workflows">Workflows</a> ·
  <a href="VALIDATION.md">Benchmarks</a> ·
  <a href="CREDITS.md">Credits</a> ·
  <a href="LICENSE">GPL-3.0</a>
</p>

**NoiraDEVILNodes** is a set of ComfyUI custom nodes for generating MiniMax H3 video with audio on a local Windows workstation. HyperDrive V105 runs the original 66.28 GB FL2VA BF16 diffusion checkpoint. It stages weights in host memory and reuses intermediate results on selected steps of the 50-interval Euler schedule.

The native 32B workflow has completed text-to-video and reference-to-video runs on an RTX 4070 Ti SUPER with 16 GB VRAM and 32 GB system RAM. The package is a release candidate for a pinned ComfyUI stack. The optional Plato’s Key 9B workflow is experimental.

## Demonstrations

### Demon Titan

Red lightning fills the hall as Noira transforms into an armored, horned titan.

https://github.com/user-attachments/assets/4ecacb84-7c83-43fb-a509-970ff577bc3d

### Sword Dash

Noira races through a neon-lit city as sparks fly from the drones around her.

https://github.com/user-attachments/assets/0a67dba6-ccb8-4e54-b53a-218658f1f851

### Rooftop Sprint

Noira sprints across a rain-slick rooftop above the neon skyline.

https://github.com/user-attachments/assets/b52da136-322c-416e-b04b-4802301e0a26

### The Wayward Shadow

Noira’s shadow has its own ideas on a moonlit street. A character reference guides this black-and-white rubber hose animation.

https://github.com/user-attachments/assets/3dad3da9-e654-42d2-b6b1-6f6da1808911

### Neon Coffee Robot

A small robot offers Noira a coffee beneath the lights of an arcade.

https://github.com/user-attachments/assets/9b27cf03-00be-4b38-b3fe-fd9c82c7b3de

### Clockwork Fox

A brass fox and a loose gear share a watchmaker’s bench.

https://github.com/user-attachments/assets/d790d096-e3b6-45f4-ac32-993bb8243517

### Rain-soaked City

A cyclist crosses a rain-slick street at blue hour.

https://github.com/user-attachments/assets/49e2b954-82fb-48d6-bd4d-9976361eca2f

[Demo gallery with MP4 files and run details](examples/README.md)

## Workflows

Start with the [installation guide](INSTALL.md) to set up a separate ComfyUI environment, install the pinned node packs and place the model files. Import one of the following JSON files into ComfyUI.

| Workflow | Encoder | When to use it |
| --- | --- | --- |
| [Native 32B](workflows/NoiraDEVILNodes_V105_098_native.json) | Qwen3VL 32B INT8 ConvRot | Default for text prompts and character references. Used for the public V105 integration tests. |
| [Plato’s Key 9B](workflows/NoiraDEVILNodes_V105_098_pk9b.json) | Qwen3.5 9B INT8 ConvRot with a vision adapter | Alternative conditioning experiment. Requires the optional encoder pack and its own conditioning bank. |

Set your prompt in the graph and add a reference image for character-guided video. Refresh the conditioning bank after changing the prompt, reference, resolution or clip length. Both graphs keep the timeline and the nested model-loading and generation controls.

## Measured performance

These runs produced 124 frames at 1344 × 768 and 24 FPS with stereo audio. Times cover the full render through export on the test workstation.

| Public V105 native workflow | Input | End-to-end time |
| --- | --- | ---: |
| Rain-soaked City | Text | 8 min 54.782 s |
| Clockwork Fox | Text | 9 min 02.203 s |
| The Wayward Shadow | Text and character reference | 9 min 22.090 s |
| Rooftop Sprint | Text and character reference | 9 min 50.824 s |
| Sword Dash | Text and character reference | 10 min 03.830 s |
| Demon Titan | Text and character reference | 9 min 22.440 s |

Each run executed 18 full diffusion forwards and 32 guarded cache hits. GPU load, available memory and conditioning affect timing. The five-minute target remains open. See [validation and historical comparisons](VALIDATION.md) for the controlled baseline, optional encoder timing and scope of the tests.

## How it works

- **Weight staging.** The loader validates the BF16 checkpoint layout. When native pinning declines an eligible group, V105 stages its original bytes in a pinned host buffer for transfer to the GPU.
- **Sampling.** The V4 boundary cache reuses residuals on eligible intervals. Euler advances on all 50 intervals. The graph precomputes schedule-dependent AdaLN values and uses sparse attention with a 15% video budget and denser early and late steps.
- **Output.** The graph uses a tiled FP16 video VAE, an FP32 audio VAE and RAFT deflicker before export. The diffusion weights stay in BF16 throughout the tested workflows.

[Runtime versions and source fingerprints](compatibility.json) · [Hardware and test conditions](VALIDATION.md)

## Credits and support

Built by **NoiraDEVIL** on the work of MiniMaxAI, ComfyUI / Comfy-Org, Zironic, Adudeguyman, ethanfel, obvpm, chanon, MatlowAI and the upstream contributors. The optional workflow uses Plato’s Key by alisson-anjos and contributors. See the [full credits and upstream projects](CREDITS.md).

To support development and follow new demos, [subscribe to NoiraDEVIL on YouTube](https://www.youtube.com/@NoiraDEVIL) or star this repository.
