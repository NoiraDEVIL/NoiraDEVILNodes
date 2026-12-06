# Credits and acknowledgments

NoiraDEVILNodes is the local acceleration project and packaging by **NoiraDEVIL**. This work builds on the developers below. Their code, model weights, names and trademarks remain theirs. Third-party packs are installed separately, not renamed or vendored.

| Author / project | Contribution |
|---|---|
| [MiniMaxAI](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3 architecture and original weights |
| [ComfyUI / Comfy-Org contributors](https://github.com/Comfy-Org/ComfyUI) | Runtime, native H3 nodes, samplers, VAE, model prefetch, optical flow and export |
| [Comfy-Org model distribution](https://huggingface.co/Comfy-Org/MiniMax-H3) | ComfyUI model files and conversion |
| [Zironic — H3-Optimizations](https://github.com/Zironic/H3-Optimizations) | Native memory optimization, chunked MLP and sparse attention |
| ComfyUI AIMDO and Comfy Kitchen contributors | Native memory/offload and attention infrastructure |
| [Adudeguyman — Fantastic MiniMaxH3 PromptBuilder](https://github.com/Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder) | Reference-media loader and splitter |
| [ethanfel — H3 Prompt IDE](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE) | Prompt editor and reference palette |
| [obvpm / chanon — comfyui-obvpm](https://github.com/obvpm/comfyui-obvpm) | Group control and workflow tooling |
| [chanon — comfyui-obvpm-timeline](https://github.com/chanon/comfyui-obvpm-timeline) | H3 timeline, latent pins, continuation and trim/save |
| [NikoDemon80 — H3 Motion Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) | Upstream motion-context and tail-anchoring work acknowledged by the timeline project's notices |
| [MatlowAI — ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) | Conditioning Bank |
| [Lakonik — ComfyUI-piFlow / pi-H3](https://github.com/Lakonik/ComfyUI-piFlow) | pi-H3 2-step DWD adapters, pi-Flow scheduler and DWD decode used by the turbo workflow |
| [kijai — ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton) | BF16 Sol-Attn sparse attention for the turbo workflow |
| [cicalooo — ComfyUI-H3-PowerLoraStack](https://github.com/cicalooo/ComfyUI-H3-PowerLoraStack) | H3 Power LoRA Stack in the mixed workflows |
| [Qwen team](https://github.com/QwenLM/Qwen3-VL) | Qwen3-VL foundation |
| [PyTorch](https://github.com/pytorch/pytorch), [TorchVision](https://github.com/pytorch/vision) and [RAFT authors Zachary Teed and Jia Deng](https://github.com/princeton-vl/RAFT) | Tensor operations, CUDA integration and optical flow |
| [NVIDIA](https://developer.nvidia.com/cuda-zone) | CUDA, Tensor Cores and GPU libraries |

See upstream repositories for their licenses and further notices. The pinned revisions appear in [compatibility.json](compatibility.json). The benchmark compares two revisions of this local project, not the credited authors' implementations.

Optional text-encoder adapter: [ComfyUI-H3-Text-Encoders / Plato’s Key](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders), by alisson-anjos and contributors. Not bundled.
