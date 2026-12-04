<p align="center"><img src="assets/NoiraDEVILNodes_banner.png" alt="NoiraDEVILNodes - MiniMax H3 HyperDrive V105 for ComfyUI" width="100%"></p>

<p align="center">
  <a href="https://www.youtube.com/@NoiraDEVIL"><img src="https://img.shields.io/badge/YouTube-Subscribe%20to%20NoiraDEVIL-FF0000?style=flat-square&logo=youtube&logoColor=white" alt="Subscribe on YouTube"></a>
  <a href="LICENSE">GPL-3.0</a> &nbsp;·&nbsp;
  <a href="INSTALL.md">Installation</a> &nbsp;·&nbsp;
  <a href="examples/README.md">Demos</a> &nbsp;·&nbsp;
  <a href="CREDITS.md">Credits</a>
</p>
<p align="center">Support this project for free by <a href="https://www.youtube.com/@NoiraDEVIL">subscribing to my YouTube channel</a>.</p>


**Release candidate — not yet GPU-qualified.** Entirely local Windows/NVIDIA research acceleration. Original 66.28 GB FL2VA BF16 diffusion checkpoint; 50 actual Euler intervals, audio retained, no diffusion LoRA, pruning or cloud rendering.

## What has been measured

| Original local implementation | E2E | Configuration |
|---|---:|---|
| V18 controlled baseline | 830.328 s | 1376 × 768 |
| V91 controlled repeat | 558.278 s | Same input; 1.487×, 32.76% less time |
| V105 neon bridge | 570.485 s | 1344 × 768, fresh prompt; uneven motion cadence |
| V105 coffee robot | 557.329 s (9:17.329) | 1344 × 768, fresh conditioning; raw_full staging |
| V105 + Plato Key 9B coffee robot | 643.712 s (10:43.712) | Same workload, alternate encoder; raw_full staging |

The V105 coffee render used 18 FULL diffusion forwards (448.71 s), 32 guarded HIT intervals (17.83 s), and 90.789 s for other work. All 50 Euler intervals executed; a HIT is not another full transformer forward. 2,992 accelerated direct staging transfers were observed. Motion cadence measurement: odd/even adjacent-frame difference ratio 1.021, no exact adjacent duplicates. This does not certify every visual feature or spoken dialogue. Different prompts and resolutions are not controlled speed comparisons. The earlier V18/V91 pair established bitwise RGB/PCM/latent/conditioning parity for that workload, not universal equivalence to dense uncached sampling. These shared-GPU measurements are from the original local implementation, not this renamed package. Five-minute end-to-end target remains unmet.

The 9B variant completed all 50 intervals and exported video/audio. It was 86.383 s (15.5%) slower in this shared-GPU test. FULL time increased from 448.71 to 542.14 s; staged transfers fell from 2,992 to 1,136. The motion alternation ratio was 1.004 with no exact adjacent duplicates. Different memory conditions and conditioning prevent isolating the cause. See [9B benchmark](benchmarks/v105_local_pk9b_coffee_098.json). Native 32B is the faster measured default. Neither clip has complete listening/visual certification.

## How it works

1. Stock BF16 loader validates checkpoint header/layout, native tensor file slices and their ownership. Original BF16 projections and native kernels remain unchanged.
2. Guarded boundary cache V4 reuses residuals on admitted HIT intervals, with threshold 0.15, start 0.08, end 0.92, maximum four consecutive hits and temporal guard. Euler advances on every interval.
3. Integrated exact AdaLN precomputes schedule-keyed values. Standalone AdaLN is disabled in the supplied workflow. V75 retires only verified completed native pin suffixes.
4. V105 learns groups whose native immutable pin admission was denied, stages their original bytes into an owned pinned host ring, and uses the existing transfer stream and waits. It checks memory, ownership, file identity, capacity and source fingerprints; allocation is deferred until the original raw_full budget (4 GiB soft floor + 768 MiB ring limit + 768 MiB admission margin) is available. The 1.5 GiB hard reserve and native retirement safeguards are retained. The private, machine-bound compressed cache modes are deliberately not distributed. This is a raw-only V105 candidate requiring fresh integration validation, not a byte-identical copy of all internal modes.
5. H3 sparse attention uses the existing 15% video budget with denser early/late steps; this is not a completely BF16 pipeline. Video VAE FP16 tiled decode, audio VAE FP32, RAFT deflicker and export complete the render.

## Test computer and workload

Windows 11; Intel Core i7-14700K; RTX 4070 Ti SUPER 16 GB (Ada SM89); 32 GB RAM; Kingston KC3000 2 TB NVMe; NVIDIA driver 621.47. Python 3.12.10, Torch 2.14.0+cu130, CUDA 13.0; exact dependency versions and upstream hashes in compatibility.json. Observed peak V105 VRAM in an earlier run: 15,545 MiB.

Original minimax_h3_fl2va_bf16.safetensors (66,280,487,368 bytes, 50 blocks), native Qwen3VL 32B INT8 ConvRot encoder, Euler/simple, 50 intervals, denoise 1.0, seed 314162, 124 frames at 24 FPS (5.167 s), AAC LC stereo 32 kHz. Resolution selector 0.98 corresponds to 1344 × 768, not literal decimal megapixels. The coffee measurement includes a conditioning miss, sampling, decode, deflicker and export. Bank reuse is only appropriate for unchanged conditioning.

## Workflows

- [Native 32B original layout](workflows/NoiraDEVILNodes_V105_098_native.json)
- [Optional Plato’s Key 9B original layout](workflows/NoiraDEVILNodes_V105_098_pk9b.json) — experimental; locally rendered, branded candidate not yet GPU-qualified; separate conditioning bank. Uses a vision-enabled text-encoder adapter and token-0 sink restoration, not a diffusion LoRA. It changes conditioning, so final video parity is not expected. A smaller encoder may reduce loading, encoding and memory pressure; it does not automatically accelerate BF16 transformer GEMMs.

Timeline, references, prompt, control panel and nested MODEL LOADERS/GENERATE are retained. Add your own media and prompt; no private reference, cached conditioning or model weights are distributed. See INSTALL.md, VALIDATION.md, CREDITS.md and compatibility.json. The first branded native T2V demo completed successfully. Additional styles and the branded optional encoder path remain pending.

## Demonstrations

[![Rain-soaked City ? real local V105 render](examples/rain-soaked-city/preview.jpg)](examples/rain-soaked-city/demo.mp4)

**Rain-soaked City ? Cinematic realism** ? Native 32B ? 534.782 s (8:54.782) ? 1344 ? 768 ? 50 Euler intervals ? 24 FPS ? audio.

[Watch / download MP4](examples/rain-soaked-city/demo.mp4) ? [Benchmark](examples/rain-soaked-city/benchmark.json) ? [Full demonstration gallery](examples/README.md). Additional styles are pending.

Two additional demos are available as MP4s in the [demonstration gallery](examples/README.md#additional-demos).

## Limitations

Exact reviewed ComfyUI stack only. Do not remove guards, add active diffusion LoRAs or combine with unrelated cache wrappers. If staging is never admitted, the run may be rejected. Shared GPU and RAM contention affect timing. No general quality, speech, performance or hardware compatibility guarantee. The optional encoder completed a local render with the original implementation; the public branded optional encoder remains unqualified. The native candidate passed one T2V GPU integration run. GPL-3.0; upstream components retain their own licenses.

## Credits and acknowledgments

NoiraDEVILNodes builds on the work of [MiniMaxAI](https://huggingface.co/MiniMaxAI/MiniMax-H3), [ComfyUI / Comfy-Org](https://github.com/Comfy-Org/ComfyUI), [Zironic](https://github.com/Zironic/H3-Optimizations), [Adudeguyman](https://github.com/Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder), [ethanfel](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE), [obvpm](https://github.com/obvpm/comfyui-obvpm), [chanon](https://github.com/chanon/comfyui-obvpm-timeline), and [MatlowAI](https://github.com/matlowai/ComfyUI-MAINodes). The optional encoder workflow uses [Plato's Key by alisson-anjos and contributors](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders).

Thank you to all upstream developers and contributors. See [CREDITS.md](CREDITS.md) for individual contributions, upstream links, and additional acknowledgments. Third-party nodes and model weights are not ours and are not bundled.

## Support the project

If NoiraDEVILNodes helps you create something amazing, consider supporting my work by subscribing to my YouTube channel. It is free, and every subscription helps me continue developing open-source tools and creating original music and cinematic videos.

**[Subscribe to NoiraDEVIL on YouTube](https://www.youtube.com/@NoiraDEVIL)**

If you find this project useful, a GitHub star is also greatly appreciated. Thank you for supporting independent creators and open-source AI!
