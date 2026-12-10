<p align="center"><img src="assets/noiradevilnodes-wordmark.png" alt="NoiraDEVILNodes — MiniMax H3 acceleration for ComfyUI" width="100%"></p>

<p align="center">
  <a href="#demonstrations">Watch demos</a> ·
  <a href="INSTALL.md">Install</a> ·
  <a href="#workflows">Workflows</a> ·
  <a href="https://huggingface.co/NoiraDEVIL/NoiraDEVIL-H3-Mixed">Our model on Hugging Face</a> ·
  <a href="VALIDATION.md">Benchmarks</a> ·
  <a href="CREDITS.md">Credits</a> ·
  <a href="LICENSE">GPL-3.0</a>
</p>

**NoiraDEVILNodes** is a set of ComfyUI custom nodes for generating MiniMax H3 video with audio on a local Windows workstation. HyperDrive V105 runs the original 66.28 GB FL2VA BF16 diffusion checkpoint. It stages weights in host memory and reuses intermediate results on selected steps of the 50-interval Euler schedule.

The native 32B workflow has completed text-to-video and reference-to-video runs on an RTX 4070 Ti SUPER with 16 GB VRAM and 32 GB system RAM. The package is a release candidate for a pinned ComfyUI stack. The optional Plato’s Key 9B workflow is experimental.

## Quick install

On ComfyUI portable, put [NoiraDEVIL_INSTALL.cmd](NoiraDEVIL_INSTALL.cmd) in your `ComfyUI_windows_portable` folder and double-click it: it installs the nodes, every node pack the workflows need, Triton and (if you want) the models, then tests that ComfyUI loads them. [NoiraDEVIL_CHECK.cmd](NoiraDEVIL_CHECK.cmd) only checks, [NoiraDEVIL_START.cmd](NoiraDEVIL_START.cmd) starts ComfyUI with the tested flags. Details in [INSTALL](INSTALL.md#quick-install-comfyui-portable).

## What's new: ComfyUI v0.48 support and faster reference clips

**ComfyUI v0.48.0 is supported.** v0.48 changed three ComfyUI functions that the accelerated paths hook (the H3 block forward, which now splits the MLP to lower peak VRAM, and two memory-management functions). We reviewed the changes and accepted them. A BF16 + V105 render on v0.48 produced the same video, bit for bit, as on the previous version (PSNR ∞ on every frame), with V4, V75 and V105 active. The older ComfyUI 237920dcc keeps working too.

**Clips with reference latents are now accelerated.** When the video VAE is connected to the H3 reference node, reference pictures and videos enter the diffusion model itself. The V4 cache used to switch itself off for that layout, so every one of the 50 steps ran in full. V4 and its exact AdaLN precompute now handle the reference rows:

| 5 s clip, 50 steps, RTX 4070 Ti SUPER 16 GB | References | Before | Now |
| --- | --- | ---: | ---: |
| BF16 + V105 | 2 pictures (character, necklace) | about 27 min (estimated) | **11 min 17 s** |
| NoiraDEVIL Mixed | 1 picture + 2 s reference video | about 33 min (estimated) | **13 min 25 s** |

That is about **2.4 to 2.7 times faster**: 18 full steps and 32 cache hits, as in clips without references. The "before" times are calculated from the measured time of a full step in the same run (50 full steps), not rendered separately. The precomputed AdaLN rows match the native projection bit for bit on all 50 blocks; the character and the reference object stay recognisable. Reference tables larger than 1.2 GB are kept in a file instead of RAM.

Also fixed:

- V105 no longer raises an error at the end of a render in which its staging was not used: the clip is kept, at stock speed.
- The source check finds the right ComfyUI when `custom_nodes` is a link shared by two ComfyUI installs.

Clips without references are unchanged: a NoiraDEVIL Mixed render with the same prompt and seed gave the same video, pixel for pixel, as before these changes.

## Update to the latest version

You do not need an older ComfyUI. Update NoiraDEVILNodes, then ComfyUI as usual:

1. **Installed with git (or with NoiraDEVIL_INSTALL.cmd while git was available):** open a terminal in `ComfyUI\custom_nodes\NoiraDEVILNodes` and run `git pull`. Running [NoiraDEVIL_INSTALL.cmd](NoiraDEVIL_INSTALL.cmd) again does the same.
2. **Installed from the ZIP:** delete the `ComfyUI\custom_nodes\NoiraDEVILNodes` folder and run [NoiraDEVIL_INSTALL.cmd](NoiraDEVIL_INSTALL.cmd) again, or download the ZIP again. Your models are not in that folder and stay where they are.
3. Restart ComfyUI and run [NoiraDEVIL_CHECK.cmd](NoiraDEVIL_CHECK.cmd). It should report `V4 cache` and `V105 BF16 path` as available, not `stock mode`.

If you had switched ComfyUI back to 237920dcc to keep the acceleration, you can update ComfyUI again (for example `git checkout master` and `git pull` in the `ComfyUI` folder).

## ComfyUI updates no longer switch the acceleration off

The accelerated paths check only the ComfyUI functions they actually hook, not whole files, so the acceleration keeps working after updates that change other code. If an update ever changes one of those functions, the workflow still renders correctly at stock speed and [NoiraDEVIL_CHECK.cmd](NoiraDEVIL_CHECK.cmd) names the function until a NoiraDEVILNodes update reviews it. See [How it works](#how-it-works).

## What's new: the NoiraDEVIL Mixed model

NoiraDEVILNodes now ships with its own checkpoint: **NoiraDEVIL Mixed**, a MiniMax H3 FL2VA model that keeps the most sensitive layers in BF16 and the rest in INT8. It is available on [Hugging Face: NoiraDEVIL/NoiraDEVIL-H3-Mixed](https://huggingface.co/NoiraDEVIL/NoiraDEVIL-H3-Mixed).

- **NoiraDEVIL Mixed (50.3 GB).** Close to the original BF16 model and about 1.5 times faster on a 16 GB GPU: 6 to 7 minutes instead of about 9 minutes 15 seconds for a 5-second clip with audio.
- **One file for both workflows.** The same NoiraDEVIL Mixed file also runs the **pi-H3 turbo** workflow: 2 steps, no video VAE decode, about 2 minutes per clip. No second, pruned file is needed.
- **New node: NoiraDEVILNodes | Curve Loader.** Loads the full mixed file in the curve AdaLN form that the pi-H3 adapters need. The first load converts the 51 AdaLN projections in about 30 seconds and stores them (about 85 MB) in `NoiraDEVIL_H3_CurveLoader/curve_store/`; later loads reuse them.
- **New node: NoiraDEVILNodes | Cache V4 Curve.** The V4 residual cache now works with mixed BF16/INT8 and pruned checkpoints. It saves its AdaLN schedule table to disk, so later runs start faster.
- **Any LoRA.** Both new workflows include the H3 Power LoRA Stack.
- **Every model version is accelerated.** Each workflow pairs a model with its own speed-up:

  | Model | Workflow | Speed-up |
  | --- | --- | --- |
  | Original BF16 | V105 | weight staging plus V4 cache |
  | Official full INT8 ConvRot | V4 INT8 | V4 cache |
  | NoiraDEVIL Mixed BF16 + INT8 | Mixed 50-step | Cache V4 Curve |
  | NoiraDEVIL Mixed (Curve Loader) | pi-H3 turbo | 2 steps |

- **Build it yourself.** [tools/make_mixed_fl2va.py](tools/make_mixed_fl2va.py) builds the mixed file from the official Comfy-Org weights in about two minutes.

Details, measurements and limits are in [NoiraDEVIL Mixed BF16 + INT8 model](#noiradevil-mixed-bf16--int8-model). Setup steps are in [INSTALL.md](INSTALL.md#noiradevil-mixed-and-pi-h3-turbo-workflows).

## Demonstrations

### Skyfall Dragon

Noira leaps from a collapsing skybridge and intercepts a mechanical dragon in a single reference-to-video shot.

https://github.com/user-attachments/assets/258459f5-8152-4cf1-873e-b73f7e9a2929

[Watch MP4](examples/skyfall-dragon/demo.mp4) · [Run record](examples/skyfall-dragon/benchmark.json) · [Prompt](examples/skyfall-dragon/prompt.txt)

**538.21 s end to end (8 min 58.21 s)** · MiniMax H3 FL2VA BF16 + HyperDrive V105 · RTX 4070 Ti SUPER (16 GB) · 1344 × 768 · 124 frames at 24 FPS · AAC stereo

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

### Zero Gravity

Noira moves through a zero-gravity spacecraft with floating water droplets and Earth visible through the window.

https://github.com/user-attachments/assets/3bdeaefc-7b2e-452b-8558-ca971b1037f0

[Demo gallery with MP4 files and run details](examples/README.md)

## BF16 and INT8 video comparisons

The original exported clips are available separately, with their original audio tracks. Listen to each independently rather than mixing the two tracks.

| Scene | BF16 + V105 | INT8 configuration | Run record |
| --- | --- | --- | --- |
| Cybernetic Showdown (robot duel) | [BF16 MP4](examples/cybernetic-showdown/bf16-v105.mp4) ? 9:49.109 | [Full INT8 + V4 MP4](examples/cybernetic-showdown/full-int8-v4.mp4) ? 5:44.065 | [Benchmark](examples/cybernetic-showdown/benchmark.json) |
| Neon Rampage (dynamic action) | [BF16 MP4](examples/neon-rampage/bf16-v105.mp4) ? 9:24.467 | [Pruned INT8 MP4](examples/neon-rampage/pruned-int8.mp4) ? 11:11.775 | [Benchmark](examples/neon-rampage/benchmark.json) |

Each pair shares the prompt, reference, seed, conditioning tensor hashes and render geometry. The creator subjectively prefers BF16 for fine detail and audio naturalness in the robot duel. These are not blinded quality scores; compare the clips yourself. The Pruned INT8 run used H3 memory/sparse optimization but no V4 residual caching because of the pruned AdaLN safety bypass. These are comparisons of configurations, not isolated weight-precision ablations. The original character reference remains private.

### Cybernetic Showdown — robot duel

**BF16 + V105 — 9:49.109**

https://github.com/user-attachments/assets/833eed58-350e-410f-9214-c09d8fab01ee

**Full INT8 ConvRot + V4 — 5:44.065**

https://github.com/user-attachments/assets/44fbf5ce-e8eb-4520-baa7-6e763f5dc0bb

### Neon Rampage — dynamic action

**BF16 + V105 — 9:24.467**

https://github.com/user-attachments/assets/3cb33287-1146-4cc0-b8c1-699e0e3eda4e

**Pruned INT8 (V4 bypass) — 11:11.775**

https://github.com/user-attachments/assets/a1904c59-3190-4e27-be9a-87064c607596


## NoiraDEVIL Mixed BF16 + INT8 model

**NoiraDEVIL Mixed** is a single checkpoint that keeps the layers most sensitive to quantization in BF16 and the rest in INT8 ConvRot. It loads with the stock ComfyUI `UNETLoader` and the new **NoiraDEVILNodes | Cache V4 Curve** node. Download it from [Hugging Face: NoiraDEVIL/NoiraDEVIL-H3-Mixed](https://huggingface.co/NoiraDEVIL/NoiraDEVIL-H3-Mixed) or build it yourself from the official Comfy-Org files with [tools/make_mixed_fl2va.py](tools/make_mixed_fl2va.py).

| File | Size | Base | BF16 layers | Use |
| --- | ---: | --- | --- | --- |
| NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors | 50.3 GB | full INT8 ConvRot | every `attn.out_proj`, every `adaln_proj`, all linears of blocks 0, 1, 48, 49 | 50-step and pi-H3 turbo workflows |

The pi-H3 adapters need the curve AdaLN form that pruned checkpoints use. The **NoiraDEVILNodes | Curve Loader** node builds that form from the full file: over the time grid, silu(time_embedder(t)) is an affine function of the 8 curve coordinates (fit residual 1.5e-5), so each dense AdaLN projection maps exactly onto a curve projection. The converted projections match those of a pruned file within 4e-5 relative error. The adapters then replace the AdaLN weights and the last four blocks and add LoRA deltas to blocks 0 to 45, so the BF16 layers of the mixed file stay in use.

**Measured on the test workstation** (RTX 4070 Ti SUPER 16 GB, 32 GB RAM, 1376 × 768, 124 frames, 24 FPS, audio and RAFT deflicker, end-to-end time):

| Configuration | Steps | Time | Notes |
| --- | ---: | ---: | --- |
| Original BF16, same graph and cache | 50 | about 9 min 15 s | reference |
| NoiraDEVIL Mixed + Cache V4 Curve | 50 | 6 min 04 s to 7 min 16 s | 18 full and 32 cached steps |
| NoiraDEVIL Mixed (Curve Loader) + pi-H3 1.5 DWD | 2 | 1 min 44 s to 1 min 58 s | 1 min 58 s is a first run, including prompt encoding and Triton warm-up |

The mixed model is not bit-identical to BF16. The same seed and prompt give a closely related take of the same scene, not the same pixels. Against the BF16 render of the rooftop scene it reached SSIM 0.78, compared with 0.75 for the full INT8 file and 0.73 for the pruned INT8 file. On a fast action scene its per-frame sharpness matched BF16 within 1 %. The 2-step pi-H3 version is the fastest option and works well for calm shots; with very fast motion, such as jumps, it shows motion smear, and the 50-step workflow stays clearly cleaner. The mixed checkpoint is deterministic: two runs with the same inputs produced identical video and audio latents.

### RTX 30 series and smaller GPUs

The mixed and turbo workflows do not depend on RTX 40 features. They use no FP8. The INT8 ConvRot and BF16 kernels need compute capability 8.0 (Ampere), and the Sol-Attn kernels use the same Triton pointer path on RTX 30 and RTX 40 cards. An RTX 3060 (sm_86) is therefore supported.

ComfyUI streams the model weights from system RAM, so the GPU does not need to hold the 50 GB file. To check the VRAM needs, the pi-H3 turbo workflow ran on the test workstation while a second process held part of the GPU memory:

| Free VRAM when the run started | Similar to | Resolution | Result |
| --- | --- | --- | --- |
| 10.5 GB | RTX 3060 12 GB | 1376 × 768, 124 frames | completed, normal output |
| 6.4 GB | RTX 3060 8 GB | 1376 × 768, 124 frames | completed, normal output |

These runs used the RTX 4070 Ti SUPER, so they show that the workflow fits in that memory, not how fast an RTX 3060 is. An RTX 3060 has roughly a third of the compute, so expect several minutes per turbo clip rather than about 1.5 minutes; this was not measured on a real RTX 3060. System RAM matters more than VRAM: use at least 32 GB of RAM and a large page file on an SSD.

The turbo workflow needs **Triton** (`triton-windows`). On ComfyUI portable, Triton also needs `Python.h` and `python3XX.lib`, which the embedded Python does not include; if the console shows `include file 'Python.h' not found`, run [tools/fix_triton_python.bat](tools/fix_triton_python.bat). See [INSTALL](INSTALL.md#triton-needed-by-the-turbo-workflow) for everything the workflows need.

Both new workflows include an **H3 Power LoRA Stack** node for any H3 LoRA. Active LoRAs with the V4 cache were not benchmarked. The BF16 + V105 workflow has one too; keep `quantized_layers` = `auto` (see [INSTALL](INSTALL.md)).

## Workflows

Start with the [installation guide](INSTALL.md) to set up a separate ComfyUI environment, install the pinned node packs and place the model files. Import one of the following JSON files into ComfyUI.

| Workflow | Encoder | When to use it |
| --- | --- | --- |
| [NoiraDEVIL Mixed, 50 steps](workflows/NoiraDEVILNodes_Mixed_50step.json) ([API JSON](workflows/NoiraDEVILNodes_Mixed_50step_api.json)) | Qwen3VL 32B INT8 ConvRot | NoiraDEVIL Mixed BF16 + INT8 checkpoint, Cache V4 Curve and Power LoRA Stack. Close to BF16, about 1.5 times faster on the test machine. |
| [NoiraDEVIL Mixed + pi-H3 turbo, 2 steps](workflows/NoiraDEVILNodes_Mixed_piH3_Turbo_2step.json) ([API JSON](workflows/NoiraDEVILNodes_Mixed_piH3_Turbo_2step_api.json)) | Qwen3VL 32B INT8 ConvRot | NoiraDEVIL Mixed through the Curve Loader, with the pi-H3 1.5 2-step DWD adapter, no video VAE decode, Kijai Sol-Attn and Power LoRA Stack. About 2 minutes. |
| [Original BF16 + V105](workflows/NoiraDEVILNodes_V105_098_bf16.json) ([API JSON](workflows/NoiraDEVILNodes_V105_098_bf16_api.json)) | Qwen3VL 32B INT8 ConvRot | Full BF16 diffusion weights, V4 cache, integrated AdaLN, V75 retirement and V105 staging. Power LoRA Stack for any H3 LoRAs, merged at runtime (`quantized_layers` = `auto`). |
| [Full INT8 ConvRot + V4](workflows/NoiraDEVILNodes_V4_098_int8.json) ([API JSON](workflows/NoiraDEVILNodes_V4_098_int8_api.json)) | Qwen3VL 32B INT8 ConvRot | Stock diffusion loader, V4 residual cache with native AdaLN fallback, no BF16-only staging or retirement. Tested execution path; experimental public template. |
| [Native 32B (original layout)](workflows/NoiraDEVILNodes_V105_098_native.json) | Qwen3VL 32B INT8 ConvRot | Existing V105 workflow retained. |
| [Plato’s Key 9B](workflows/NoiraDEVILNodes_V105_098_pk9b.json) | Qwen3.5 9B INT8 ConvRot with a vision adapter | Alternative conditioning experiment. Requires the optional encoder pack and its own conditioning bank. |

Set your prompt in the graph and add a reference image for character-guided video. Refresh the conditioning bank after changing the prompt, reference, resolution or clip length. The UI graphs retain the timeline and nested controls; the API JSON files are for programmatic submission. The new templates use a generic T2V prompt and empty reference list. Their execution paths have been tested, but the sanitized UI files have not been independently GPU-rendered. Keyframe/mask continuation is not qualified.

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
- **ComfyUI updates.** The accelerated paths check only the ComfyUI functions they hook and call (556 functions, classes and module settings in 13 files, listed in [reviewed_functions.json](reviewed_functions.json)), not whole files. An update that changes other parts of ComfyUI keeps the acceleration; the reviewed versions run from the tested ComfyUI to v0.48.0 (fdeffc249). If an update changes a reviewed function, the nodes switch to stock ComfyUI speed with the same result until that function is reviewed; [NoiraDEVIL_CHECK.cmd](NoiraDEVIL_CHECK.cmd) names the changed functions.
- **AdaLN table on disk.** The exact AdaLN rows of a schedule are saved after the first render and loaded on later ones (1.9 s instead of 12–15 s, and ~11 GB less pinned RAM). A saved table is used only if it matches the live projection bit for bit; otherwise it is rebuilt. In a test, renders with the built and the loaded table produced identical video and audio frames.
- **Output.** The graph decodes with the FP16 video VAE in one pass (ComfyUI falls back to tiles by itself if VRAM runs out; on a 16 GB card the frames were identical to the tiled decode and 1.5 s faster), an FP32 audio VAE and RAFT deflicker before export. The BF16 workflow retains BF16 diffusion weights; the separate INT8 workflow uses quantized weights and native AdaLN.

[Runtime versions and source fingerprints](compatibility.json) · [Hardware and test conditions](VALIDATION.md)

## Credits and support

Built by **NoiraDEVIL** on the work of MiniMaxAI, ComfyUI / Comfy-Org, Zironic, Adudeguyman, ethanfel, obvpm, chanon, MatlowAI and the upstream contributors. The optional workflow uses Plato’s Key by alisson-anjos and contributors. See the [full credits and upstream projects](CREDITS.md).

To support development and follow new demos, [subscribe to NoiraDEVIL on YouTube](https://www.youtube.com/@NoiraDEVIL) or star this repository.


