# Demonstration gallery

Actual local renders from the branded V105 native 32B workflow, with multiple visual styles. Remaining samples are planned.

| Demonstration | Visual style | Intended showcase |
|---|---|---|
| [Rain-soaked city](rain-soaked-city/demo.mp4) | Cinematic live-action realism | 534.782 s, 124 frames, audio present |
| Clockwork fox | Stylized 3D stop-motion-inspired animation | Material details, character animation, sound |
| Mountain observatory | Painterly fantasy | Atmospheric perspective, smooth camera movement |
| Neon coffee robot | Cinematic 2D animation | Character reference, dialogue, object continuity |

Every planned test retains the full original BF16 diffusion checkpoint, 50 Euler intervals, audio and 124 frames at 24 FPS. Style is not restricted to anime.

## Rain-soaked City ? Native 32B

[![Rain-soaked City preview](rain-soaked-city/preview.jpg)](rain-soaked-city/demo.mp4)

[Watch / download MP4](rain-soaked-city/demo.mp4) ? [Benchmark](rain-soaked-city/benchmark.json) ? [Prompt](rain-soaked-city/prompt.txt)

534.782 seconds end-to-end (8:54.782), 50 Euler intervals (18 FULL, 32 HIT), 2,992 staged transfers, 1344 ? 768, 124 frames at 24 fps. Sampled visual review and audio stream/signal checks passed; audio has not been perceptually auditioned. Shared-GPU diagnostic, not a controlled comparison with the coffee robot workload.

## Additional demos

Both clips are 1344 × 768 at 24 FPS and run for 5.167 seconds with AAC audio.

- [Demo 2 (MP4)](demo-02.mp4)
- [Demo 3 (MP4)](demo-03.mp4)
