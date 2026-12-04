# Validation and benchmarks

## Public V105 package

The native 32B workflow completed text-to-video and reference-to-video runs on the workstation below. The package also passed the recorded source migration, syntax, installation and 13 CPU checks. GPU validation of the packaged Plato’s Key 9B workflow is pending.

| Demo | Conditioning | End to end | Full forwards / cache hits | Staged transfers | Exact adjacent duplicate frames |
| --- | --- | ---: | ---: | ---: | ---: |
| [Rain-soaked City](examples/rain-soaked-city/benchmark.json) | Text | 534.782 s | 18 / 32 | 2,992 | 0 |
| [Clockwork Fox](examples/README.md#clockwork-fox) | Text | 542.203 s | 18 / 32 | 2,992 | 0 |
| [The Wayward Shadow](examples/wayward-shadow/benchmark.json) | Text and image | 562.090 s | 18 / 32 | 2,992 | 0 |
| [Rooftop Sprint](examples/rooftop-sprint/benchmark.json) | Text and image | 590.824 s | 18 / 32 | 2,992 | 0 |
| [Sword Dash](examples/sword-dash/benchmark.json) | Text and image | 603.830 s | 18 / 32 | 2,992 | 0 |
| [Demon Titan](examples/demon-titan/benchmark.json) | Text and image | 562.440 s | 18 / 32 | 2,992 | 0 |

All six runs used native raw staging and produced 124 frames at 24 FPS with audio. The Rain-soaked City and Wayward Shadow records include measured audio levels and frame cadence. Sampled frames and audio signal checks establish that media was generated. Speech accuracy, perceived audio quality and motion across the full range of prompts still require review.

## Matched BF16 and INT8 configuration comparisons

| Scene | Configuration | End to end | FULL / HIT |
| --- | --- | ---: | ---: |
| Demon Titan | Stock BF16, dense PyTorch attention, no cache | 3067.511 s | 50 / 0 |
| Demon Titan | Stock full INT8 ConvRot, dense PyTorch attention, no cache | 2007.180 s | 50 / 0 |
| Demon Titan | BF16 + V105 | 562.440 s | 18 / 32 |
| Demon Titan | Full INT8 + V4, native AdaLN | 370.782 s | 18 / 32 |
| [Cybernetic Showdown](examples/cybernetic-showdown/benchmark.json) | Full INT8 + V4 | 344.065 s | 18 / 32 |
| Cybernetic Showdown | BF16 + V105 | 589.109 s | 18 / 32 |
| [Neon Rampage](examples/neon-rampage/benchmark.json) | Official Pruned INT8, V4 bypass | 671.775 s | 50 / 0 |
| Neon Rampage | BF16 + V105 | 564.467 s | 18 / 32 |

The dense Titan baselines use stock UNET loading, native offloading and dense PyTorch attention without H3 memory/sparse nodes, custom residual cache or Turbo. They are baselines on the pinned runtime, not a comparison against every stock ComfyUI compiler setting. All matched pairs have identical conditioning tensor hashes. Full INT8 uses the stock UNET loader and V4, without BF16-only V75/V105 or exact AdaLN cache. Pruned INT8 uses different curve-based AdaLN, so V4 deliberately bypasses it. These are shared-GPU single-run results, not isolated estimates of the contribution of sparse attention, read-ahead or weight precision. See original MP4s for the two new comparisons; the creator reports a subjective preference for BF16 detail and audio in the robot duel. No independent auditory or blinded evaluation is claimed. All 50 Euler intervals run in every configuration; cached intervals skip the remaining transformer blocks after the boundary check. The new sanitized UI/API templates have structural checks, not separate GPU qualification.

## Earlier local implementation

These measurements predate the public package. Only the V18 and V91 rows below use the same controlled input and settings for a speed comparison.

| Run | Resolution | End to end | Observation |
| --- | --- | ---: | --- |
| V18 baseline | 1376 × 768 | 830.328 s | Guarded V4 cache enabled |
| [V91 controlled repeat](benchmarks/v91_original_1mp.json) | 1376 × 768 | 558.278 s | 32.76% less elapsed time with matching RGB, PCM and latents on this input |
| V105 neon bridge | 1344 × 768 | 570.485 s | Fresh prompt, uneven motion cadence |
| [V105 coffee, native 32B](benchmarks/v105_local_coffee_098.json) | 1344 × 768 | 557.329 s | Fresh conditioning, 2,992 staged transfers |
| [V105 coffee, Plato’s Key 9B](benchmarks/v105_local_pk9b_coffee_098.json) | 1344 × 768 | 643.712 s | Same prompt, reference and seed, 1,136 staged transfers |

The coffee runs each took 18 full forwards and 32 cache hits. With native 32B, full forwards took 448.71 s and cache hits took 17.83 s. With the optional 9B encoder, full forwards took 542.14 s and the render took 86.383 s longer overall. Conditioning and shared-memory conditions differed, so the timings cannot isolate the encoder’s effect. The measured odd/even adjacent-frame difference ratios were 1.021 and 1.004 respectively, with zero exact adjacent duplicates in either clip.

## Workstation and render settings

| Component | Tested configuration |
| --- | --- |
| Host | Windows 11, Intel Core i7-14700K, 32 GB RAM, Kingston KC3000 2 TB NVMe |
| GPU | NVIDIA RTX 4070 Ti SUPER, 16 GB VRAM, driver 621.47 |
| Runtime | Python 3.12.10, Torch 2.14.0+cu130, CUDA 13.0 |
| Diffusion checkpoint | Original MiniMax H3 FL2VA BF16, 50 blocks, 66,280,487,368 bytes |
| Native conditioning | Qwen3VL 32B INT8 ConvRot |
| Sampling | Euler, simple schedule, 50 intervals, denoise 1.0, seed 314162 for the documented coffee benchmark |
| Output | AAC LC stereo at 32 kHz, tiled video decode and deflicker |

The V4 cache uses a 0.15 threshold, a 0.08–0.92 window, a temporal guard and at most four consecutive hits. On a hit, Euler advances using cached residuals. The V105 raw staging budget uses a 4 GiB soft floor, a 768 MiB ring limit and a 768 MiB admission margin, with a 1.5 GiB hard reserve. Earlier V105 telemetry recorded a 15,545 MiB peak in VRAM use.

These are shared-GPU measurements. The five-minute end-to-end target remains open. See the [installation guide](INSTALL.md) for admission conditions and the [compatibility file](compatibility.json) for exact dependency revisions.
