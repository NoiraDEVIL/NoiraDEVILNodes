"""Check a pinned installation and optionally clone only missing node packs."""
import argparse
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys
import struct
import os

PACKAGE = Path(__file__).resolve().parent
LOCK = json.loads((PACKAGE / "compatibility.json").read_text(encoding="utf-8"))

def function_review():
    """NoiraDEVIL_reviewed.py: compares only the ComfyUI functions the accelerated paths hook."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("NoiraDEVIL_reviewed", PACKAGE / "NoiraDEVIL_reviewed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--install-missing", action="store_true")
    parser.add_argument("--comfy-root", type=Path, default=PACKAGE.parent.parent)
    args = parser.parse_args()
    core = args.comfy_root.resolve()
    issues = []
    if os.name != "nt" and sys.platform != "linux":
        issues.append("Windows or Linux is required by the reviewed readers.")
    if not (core / "nodes.py").is_file() or not (core / "custom_nodes").is_dir():
        raise SystemExit("Invalid ComfyUI root.")
    try:
        rev = git(core, "rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        rev = "unavailable"
    notes = []
    if rev != LOCK["comfyui_commit"]:
        notes.append(f"Core revision: {rev}; tested {LOCK['comfyui_commit']} (accepted when the reviewed ComfyUI functions match)")
    if args.install_missing and issues:
        raise SystemExit("\n".join(issues) + "\nNo changes made.")
    for item in LOCK["dependencies"]:
        dest = core / "custom_nodes" / item["directory"]
        if not dest.exists() and args.install_missing:
            print("Cloning pinned dependency:", item["directory"], flush=True)
            subprocess.run(["git", "-c", "core.autocrlf=true", "clone", "--no-checkout", item["url"], str(dest)], check=True)
            subprocess.run(["git", "-C", str(dest), "-c", "core.autocrlf=true", "-c", "core.eol=crlf", "checkout", "--detach", item["commit"]], check=True)
        if not dest.is_dir():
            issues.append("Missing node pack: " + item["directory"])
            continue
        try:
            rev = git(dest, "rev-parse", "HEAD")
        except (OSError, subprocess.CalledProcessError):
            rev = "unavailable"
        if rev != item["commit"]:
            issues.append(f"Dependency revision mismatch: {item['directory']} {rev}")
        req = dest / "requirements.txt"
        if req.is_file():
            print("Review upstream requirements:", req.relative_to(core))
    also = LOCK.get("also_reviewed_sha256", {})
    review = function_review()
    for rel, expected in LOCK["guarded_upstream_sha256"].items():
        p = core / rel
        if rel in review.data()["files"]:
            diff = review.changed(rel, core)
            if diff:
                issues.append("Reviewed functions changed: " + rel + " (" + ", ".join(diff[:4]) + ")")
        elif not p.is_file() or (digest(p) != expected and digest(p) not in also.get(rel, ())):
            issues.append("Guarded upstream source mismatch: " + rel)
    source = json.loads((PACKAGE / "source_manifest.json").read_text(encoding="utf-8"))
    for rel, expected in source["sha256"].items():
        p = PACKAGE / rel
        if not p.is_file() or digest(p) != expected:
            issues.append("Bundled source mismatch: " + rel)
    if ".".join(map(str, sys.version_info[:3])) != LOCK["runtime"]["python"]:
        notes.append("Python version differs from tested runtime")
    for package, version in LOCK["runtime"].items():
        if package == "python":
            continue
        try:
            actual = md.version(package)
        except md.PackageNotFoundError:
            actual = "missing"
        if actual == "missing" and package in ("torch", "safetensors", "psutil"):
            issues.append(f"Runtime: {package} missing")
        elif actual != version:
            notes.append(f"Runtime: {package} {actual}; tested {version}")
    model = core / "models/diffusion_models/minimax_h3_fl2va_bf16.safetensors"
    if not model.is_file() or model.stat().st_size != LOCK["model_bytes"]:
        issues.append("Original BF16 checkpoint missing or wrong size")
    else:
        try:
            with model.open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                if not 0 < length < 1024**2:
                    raise ValueError("header length")
                header = json.loads(f.read(length))
            actual = hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest()
            if actual != LOCK["model_header_sha256"]:
                issues.append("Original BF16 checkpoint header mismatch")
        except Exception as e:
            issues.append("Invalid safetensors header: " + str(e))
    for rel in ("models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "models/vae/minimax_h3_video_vae_fp16.safetensors",
                "models/vae/minimax_h3_audio_vae_fp32.safetensors",
                "models/optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.pth"):
        if not (core / rel).is_file():
            issues.append("Missing model: " + rel)
    for note in notes:
        print("note:", note)
    if issues:
        print("NOT READY:")
        for problem in issues:
            print("-", problem)
        return 1
    print("PASS: pinned core, dependency commits, reviewed ComfyUI functions, runtime versions and model file/header checks.")
    print("This is an installation check, not a GPU render or proof of output correctness.")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
