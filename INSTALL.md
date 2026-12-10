# Installation on Windows

Use a **separate ComfyUI installation** for the pinned V105 stack. The dependency helper checks source revisions, runtime versions and model files against [the tested configuration](compatibility.json).

## Quick install (ComfyUI portable)

1. Download [NoiraDEVIL_INSTALL.cmd](NoiraDEVIL_INSTALL.cmd), [NoiraDEVIL_CHECK.cmd](NoiraDEVIL_CHECK.cmd) and [NoiraDEVIL_START.cmd](NoiraDEVIL_START.cmd) into your `ComfyUI_windows_portable` folder (the one with `python_embeded` and `ComfyUI`).
2. Close ComfyUI and double-click **NoiraDEVIL_INSTALL.cmd**. It installs NoiraDEVILNodes and the node packs at their tested commits, `psutil`, `av`, Triton and `Python.h` if they are missing, offers to download the models for the workflow you choose (with resume), and then loads ComfyUI once to test every node pack. Git is used when installed; without it the packs are downloaded as zip files. Existing node folders, Torch, CUDA and ComfyUI itself are never changed.
3. Start ComfyUI with **NoiraDEVIL_START.cmd** (the tested launch flags) and drag a workflow from `custom_nodes/NoiraDEVILNodes/workflows` onto the canvas.

**NoiraDEVIL_CHECK.cmd** changes nothing: it lists what is missing or broken, including GPU, RAM, page file and whether your ComfyUI version is one the accelerated paths accept. The same files also work when started from `custom_nodes\NoiraDEVILNodes`.

For a manual or non-portable install, follow the steps below.

## Prerequisites

- Windows 11 x64, NVIDIA CUDA. Only the RTX 4070 Ti SUPER 16 GB / 32 GB system RAM configuration was benchmarked.
- Fast NVMe SSD and enough space for the 66.28 GB diffusion checkpoint, encoder, VAEs, optical-flow weights and outputs.
- Git for Windows and a working ComfyUI Python environment.
- Observed stack: Python 3.12.10, Torch 2.14.0+cu130, comfy-aimdo 0.6.0, comfy-kitchen 0.2.42, safetensors 0.8.0, frontend 1.60.3, psutil 7.2.2. These are measured versions, not a guarantee of matching wheel availability on every package index. Obtain a matching supported runtime from upstream. The helper does not replace Torch or CUDA.

## Core and node packs

Tested ComfyUI commit: 84cae57637451eb1f5001605fb502ea823167b80. Later ComfyUI versions keep the acceleration as long as the functions the accelerated paths hook and call are unchanged: they are compared one by one with the reviewed sources ([reviewed_functions.json](reviewed_functions.json), line endings ignored), so changes elsewhere in the same files do not matter. When a reviewed function changes, the nodes run at stock ComfyUI speed with the same result. The package preserves its own Python file bytes using .gitattributes.

Example for a new checkout in PowerShell, from a parent directory:

```powershell
git -c core.autocrlf=true clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
git -c core.autocrlf=true -c core.eol=crlf checkout --detach 84cae57637451eb1f5001605fb502ea823167b80
git clone https://github.com/NoiraDEVIL/NoiraDEVILNodes.git custom_nodes/NoiraDEVILNodes
```

Run the dependency commands from the inner `ComfyUI` directory. First install the matching upstream runtime. For Windows portable, use its bundled interpreter as shown below. For a virtual environment, set `$comfyPython` to that environment’s Python executable.

```powershell
$comfyPython = "..\python_embeded\python.exe"
& $comfyPython custom_nodes/NoiraDEVILNodes/setup_dependencies.py --check
& $comfyPython custom_nodes/NoiraDEVILNodes/setup_dependencies.py --install-missing
& $comfyPython -m pip install -r custom_nodes/NoiraDEVILNodes/requirements.txt
& $comfyPython custom_nodes/NoiraDEVILNodes/setup_dependencies.py --check
```

The helper lists missing packages and clones **only missing directories** at pinned commits. It never resets an existing checkout or automatically installs third-party Python requirements. Review upstream requirements printed by the helper. Fantastic Prompt Builder uses PyAV (av), normally present in ComfyUI. Restart ComfyUI after installing nodes.

| Pack | Upstream |
|---|---|
| H3-Optimizations | [Zironic](https://github.com/Zironic/H3-Optimizations) |
| Fantastic MiniMaxH3 PromptBuilder | [Adudeguyman](https://github.com/Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder) |
| H3 Prompt IDE | [ethanfel](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE) |
| obvpm | [obvpm / chanon](https://github.com/obvpm/comfyui-obvpm) |
| obvpm timeline | [chanon](https://github.com/chanon/comfyui-obvpm-timeline) |
| MAINodes | [MatlowAI](https://github.com/matlowai/ComfyUI-MAINodes) |

## Model files

Obtain model files separately from [Comfy-Org's MiniMax H3 distribution](https://huggingface.co/Comfy-Org/MiniMax-H3) and observe the [original model license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). For V105 use only the exact original BF16 file. The separate full INT8 + V4 workflow uses the official unpruned INT8 ConvRot file via the stock loader. Pruned and Turbo models are not supported by the accelerated V4/V105 paths. Never rename alternate weights to bypass checks.

| File | Location relative to ComfyUI |
|---|---|
| minimax_h3_fl2va_bf16.safetensors | models/diffusion_models/ (BF16 V105) |
| minimax_h3_fl2va_int8_convrot.safetensors | models/diffusion_models/ (full INT8 V4 alternative) |
| qwen3vl_32b_minimax_h3_int8_convrot.safetensors | models/text_encoders/ |
| minimax_h3_video_vae_fp16.safetensors | models/vae/ |
| minimax_h3_audio_vae_fp32.safetensors | models/vae/ |
| raft_large_C_T_SKHT_V2-ff5fadd5.pth | models/optical_flow/ |

The exact BF16 checkpoint layout is checked by file size and canonical safetensors header hash. RAFT-large C_T_SKHT_V2 weights are available from [PyTorch](https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth). If the built-in loader provides them, use that upstream mechanism. No weights are included.

## Launch and load

Measured Windows portable launch flags, from the inner ComfyUI directory:

```powershell
..\python_embeded\python.exe -s main.py --windows-standalone-build --enable-manager --reserve-vram 0 --fast-disk --async-offload 2 --disable-comfy-compiler --disable-cuda-graphs
```

One ComfyUI GPU job at a time. Do not combine with other cache wrappers, compiler or CUDA graphs. Any H3 LoRA works with V105 when it is merged the normal way: add them in the workflow's **Power LoRA Stack** node (empty = no LoRA) and keep `quantized_layers` = `auto`. The core `LoraLoaderModelOnly` node also works. V105 still reads the raw BF16 bytes from the original file, and ComfyUI applies the LoRA on the GPU after each transfer. Do not use PowerLoraStack `branch` mode: the H3 Memory Optimization node bypasses the LoRA branch on its fused layers, so most of the LoRA is lost. LoRAs that patch `adaln_proj` are refused by V105. On the test machine (RTX 4070 Ti SUPER, 32 GB RAM) one 50-step clip with a rank-16 style LoRA took 10:34 end to end, against 13:46 with the stock loader, and matched the stock-loader frames. The measured cold-start admission used at least 16,799,821,824 bytes available RAM, 12,288 MiB free VRAM and sampled GPU utilization at most 45%. Those are tested starting conditions, not claims that lower resources are safe. Free resources manually; no forced paging, process termination or power changes are needed.

Drag the desired UI JSON from workflows/ onto the canvas. For full INT8 use [V4 INT8](workflows/NoiraDEVILNodes_V4_098_int8.json); the dependency helper still validates the original BF16 release requirements and has not been adapted for an INT8-only installation. The `_api.json` files are for API submission, not the canvas. Set your own prompt and reference. The public example is T2V until you add a reference. Start with the [native 32B workflow](workflows/NoiraDEVILNodes_V105_098_native.json), which has completed text-to-video and reference-to-video runs. See the [validation record](VALIDATION.md) for the status of each workflow. Keep bank refresh enabled when reference, resolution, prompt or clip length changes. Reuse only unchanged conditioning.

## NoiraDEVIL Mixed and pi-H3 turbo workflows

These two workflows do not use the V105 BF16 loader, so the BF16 file checks above do not apply to them.

| File | Location relative to ComfyUI | Workflow |
|---|---|---|
| NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors | models/diffusion_models/ | [Mixed, 50 steps](workflows/NoiraDEVILNodes_Mixed_50step.json) and [Mixed + pi-H3 turbo, 2 steps](workflows/NoiraDEVILNodes_Mixed_piH3_Turbo_2step.json) |
| pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors | models/loras/ | turbo only, from [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) |

Download the NoiraDEVIL Mixed file from [NoiraDEVIL/NoiraDEVIL-H3-Mixed](https://huggingface.co/NoiraDEVIL/NoiraDEVIL-H3-Mixed), or build it from the official Comfy-Org BF16 and INT8 ConvRot files. From the inner ComfyUI directory:

```powershell
cd models\diffusion_models
& $comfyPython ..\..\custom_nodes\NoiraDEVILNodes\tools\make_mixed_fl2va.py minimax_h3_fl2va_bf16.safetensors minimax_h3_fl2va_int8_convrot.safetensors NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors
```

Extra node packs, installed manually (`setup_dependencies.py` does not install them): [ComfyUI-H3-PowerLoraStack](https://github.com/cicalooo/ComfyUI-H3-PowerLoraStack) for both workflows; [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) v1.4.2 and [ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton) (needs [triton-windows](https://github.com/woct0rdho/triton-windows)) for the turbo workflow. The tested revisions are listed under `optional_mixed_and_turbo` in [compatibility.json](compatibility.json). After the first run, the Cache V4 Curve node stores its AdaLN schedule table (about 1 GB) in `NoiraDEVIL_H3_HyperDriveV4Curve/adaln_store/` and reuses it on later runs with the same schedule. The turbo workflow loads the same file with the **NoiraDEVILNodes | Curve Loader** node; its first load converts the AdaLN in about 30 seconds and stores the result (about 85 MB) in `NoiraDEVIL_H3_CurveLoader/curve_store/`.

### Triton (needed by the turbo workflow)

Sol-Attn compiles its kernels with Triton. On Windows portable, from the `ComfyUI_windows_portable` folder:

```powershell
.\python_embeded\python.exe -s -m pip install "triton-windows<3.9"
```

Triton also needs `Python.h` and `python3XX.lib`, which the embedded Python of ComfyUI portable does not ship. Without them the console shows `include file 'Python.h' not found` and `[sol_attn] kernel failed`. Close ComfyUI and run [tools/fix_triton_python.bat](tools/fix_triton_python.bat). It detects the Python version (3.10 to 3.13) and extracts the matching `include` and `libs` package from the [triton-windows releases](https://github.com/woct0rdho/triton-windows/releases/tag/v3.0.0-windows.post1) into `python_embeded`. A full Python install or a virtual environment already has these files.

Summary of what the mixed and turbo workflows need besides ComfyUI: the node packs above, `psutil` and `av` (from `requirements.txt` and ComfyUI), `triton-windows` with `Python.h` / `libs`, the models in the table above and the RAFT weights.

### RTX 30 series and smaller GPUs

The mixed and turbo workflows need an NVIDIA GPU with compute capability 8.0 or newer (RTX 30, RTX 40 or RTX 50). They use no FP8. With 32 GB of system RAM, set the Windows page file to at least 32 GB on an SSD, because the weights and the Qwen3-VL 32B text encoder are streamed through RAM. The turbo workflow completed at full resolution with only 6.4 GB of free VRAM in a test that held the rest of the GPU memory (see [README](README.md#rtx-30-series-and-smaller-gpus)). If a run stops with an out-of-memory error, lower the megapixels on the RESOLUTION node or shorten the clip.

## Troubleshooting

- `include file 'Python.h' not found` or `[sol_attn] kernel failed`: run [tools/fix_triton_python.bat](tools/fix_triton_python.bat) with ComfyUI closed (see Triton above).
- ComfyUI-Manager "Nodes requiring reinstallation": shown for packs not installed through the Manager. It is only a notice; do not reinstall them there, because that deletes the folder and installs a different revision.
- Missing nodes: run the dependency helper, check pinned revisions/upstream requirements, restart ComfyUI and reload the UI workflow.
- Stock mode after a ComfyUI update / reviewed functions changed / live code differs: the update changed a ComfyUI function the accelerated paths hook. NoiraDEVIL_CHECK.cmd names it. The workflow still renders at stock speed; the acceleration returns once that function is reviewed in a NoiraDEVILNodes update. First update NoiraDEVILNodes (`git pull` in `ComfyUI\custom_nodes\NoiraDEVILNodes`, or run NoiraDEVIL_INSTALL.cmd again): ComfyUI v0.48.0 is already reviewed. Check the H3-Optimizations commit as well. Never edit guards.
- Unexpected source path: use the exact BF16 file and documented package directory.
- Native admission/direct-file activation not witnessed: the required V105 raw-only candidate path was not exercised; inspect RAM and offload configuration. A prior dynamic-prompt run did not activate staging; this limitation remains.
- Quarantined buffers / cleanup failure: stop queueing and restart the idle ComfyUI process. Never force-free live buffers.
- Bank mismatch: refresh when conditioning changes.
- Slower than published time: the published coffee benchmarks used fresh conditioning; timings vary with workloads and cache use. New prompts, disk, free RAM, GPU utilization and cache-hit counts can change timing.

## Optional Plato's Key 9B workflow

Install the separately licensed upstream ComfyUI-H3-Text-Encoders package only if using the optional workflow. The observed installed snapshot was version 0.6.1; it has no independent Git checkout, so its commit is not verified. See the source fingerprints in compatibility.json. Obtain the Qwen3.5 9B INT8 ConvRot encoder and the vision-enabled key listed there separately. Ensure tokenizers are already available locally if offline. Do not replace the BF16 diffusion checkpoint. The adapter path completed a local render but the public candidate is not GPU-qualified; the default native 32B workflow remains independent. No automatic download is performed by this package.

The raw-only candidate does not include the workstation-specific lossless compressed cache. Admission waits for the full raw ring budget instead of attempting a compressed mode. Do not lower resource guards.
