"""Build reviewed_functions.json from the reviewed ComfyUI revisions (maintainer tool).

    python tools/build_reviewed_functions.py <ComfyUI git checkout>

For every guarded file it takes each reviewed revision whose file hash is listed in
compatibility.json, collects the units the accelerated paths start from (SEEDS) plus everything
they reach by name inside the guarded files, and stores the allowed sha256 of each unit.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import NoiraDEVIL_reviewed as R  # noqa: E402

REVISIONS = ["84cae57637451eb1f5001605fb502ea823167b80", "891844365", "5df1b045e", "fdeffc249"]

SEEDS = {
    "nodes.py": ["UNETLoader"],
    "comfy/utils.py": ["load_torch_file", "load_safetensors"],
    "comfy/storage.py": ["annotate_state_dict"],
    "comfy/sd.py": ["load_diffusion_model", "load_diffusion_model_state_dict"],
    "comfy/model_prefetch.py": ["malloc_graph_recording", "prefetch_queue_pop", "malloc_graph_enabled", "PREFETCH_QUEUES",
                                "pin_modules", "make_prefetch_queue", "pause_malloc_graph"],
    "comfy/patcher_extension.py": ["WrappersMP", "CallbacksMP", "WrapperExecutor"],
    "comfy/pinned_memory.py": ["pin_memory", "get_pin", "flush_pin", "_steal_pin"],
    "comfy/ops.py": ["cast_modules_with_vbar", "CastBiasWeightContext", "MixedPrecisionOp", "cast_bias_weight"],
    "comfy/model_management.py": ["sync_all_offload_streams", "TOTAL_PINNED_MEMORY", "PENDING_VBAR_CASTS", "cast_to_gathered"],
    "comfy/memory_management.py": ["vram_aligned_size", "read_tensor_file_slice_into", "TensorFileSlice"],
    "comfy/model_patcher.py": ["ModelPatcherDynamic", "ModelPatcher", "LowVramPatch"],
    "comfy/model_base.py": ["BaseModel.apply_model", "BaseModel._apply_model", "MiniMaxH3.__init__"],
    "comfy/ldm/minimax/model.py": ["MiniMaxH3Model", "AdalnProj", "time_shift_sigma", "rope_rotation_table", "DiTBlock"],
}

# caller checks: key -> (file, code qualname, line in the reviewed base revision)
LINES = {
    "pf.prefetch_queue_pop->pin_modules": ("comfy/model_prefetch.py", "prefetch_queue_pop", 309),
    "pf.pin_modules->cast_modules_with_vbar": ("comfy/model_prefetch.py", "pin_modules", 121),
    "ops.handle_pin->pin_memory": ("comfy/ops.py", "cast_modules_with_vbar.<locals>.handle_pin", 279),
    "ops.cast_modules_with_vbar->handle_pin": ("comfy/ops.py", "cast_modules_with_vbar", 284),
    "mm.cast_to_gathered->read_tensor_file_slice_into": ("comfy/model_management.py", "cast_to_gathered", 1627),
}


def show(repo, rev, rel):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def sha_variants(raw):
    lf = raw.replace(b"\r\n", b"\n")
    return {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def module_name(rel):
    return rel[:-3].replace("/", ".")


def codes(code):
    yield code
    for c in code.co_consts:
        if hasattr(c, "co_code"):
            yield from codes(c)


def main(repo):
    compat = json.loads((HERE / "compatibility.json").read_text(encoding="utf-8"))
    allowed = {rel: {d} | set(compat.get("also_reviewed_sha256", {}).get(rel, ())) for rel, d in compat["guarded_upstream_sha256"].items()}
    versions = {}  # rel -> [(rev, text, file sha)]
    for rel in SEEDS:
        for rev in REVISIONS:
            raw = show(repo, rev, rel)
            if raw is None:
                continue
            match = sha_variants(raw) & allowed[rel]
            if match and all(v[2] != next(iter(match)) for v in versions.get(rel, [])):
                versions.setdefault(rel, []).append((rev, raw.decode("utf-8"), next(iter(match))))
        if rel not in versions:
            raise SystemExit("no reviewed revision found for " + rel)
    by_module = {module_name(rel): rel for rel in SEEDS}

    selected = {rel: set() for rel in SEEDS}
    hashes = {rel: {} for rel in SEEDS}
    for rel, vs in versions.items():
        for rev, text, _ in vs:
            for name, (digest, _) in R.entries(text).items():
                hashes[rel].setdefault(name, set()).add(digest)

    parsed = {rel: [(R.entries(t), R.imports(t)) for _, t, _ in vs] for rel, vs in versions.items()}

    def resolve(rel, units, imps, name, reviewed_classes):
        """Units a referenced name can reach: a name in this file, an imported unit of another guarded
        file, a module attribute (mm.foo), or obj.attr: that method of any reviewed class in this file."""
        found = set()
        if name.startswith("."):
            for cls in reviewed_classes:
                if cls + name in units:
                    found.add((rel, cls + name))
            return found
        head, _, rest = name.partition(".")
        if not rest:
            if name in units:
                found.add((rel, name))
            target = imps.get(name, "")
            if ":" in target:
                mod, attr = target.split(":")
                if mod in by_module:
                    found.add((by_module[mod], attr))
            return found
        target = imps.get(head)
        if target and ":" not in target:
            parts = (target + "." + rest).split(".")
            for i in range(len(parts) - 1, 0, -1):
                mod = ".".join(parts[:i])
                if mod in by_module:
                    found.add((by_module[mod], parts[i]))
                    break
        return found

    class_names = {rel: {k.rsplit(".", 1)[0] for k in hashes[rel] if "." in k} for rel in SEEDS}
    todo = []
    for rel, seeds in SEEDS.items():
        for s in seeds:
            todo.append((rel, s))
            if s in class_names[rel]:  # a seeded class is reviewed with all of its methods
                todo += [(rel, k) for k in hashes[rel] if k.startswith(s + ".")]
    while True:
        while todo:
            rel, name = todo.pop()
            if name in selected[rel] or name not in hashes[rel]:
                continue
            selected[rel].add(name)
            if "." in name:  # a method brings its class header
                todo.append((rel, name.rsplit(".", 1)[0]))
        grew = False
        for rel in SEEDS:
            reviewed_classes = selected[rel] & class_names[rel]
            for name in list(selected[rel]):
                for units, imps in parsed[rel]:
                    if name not in units:
                        continue
                    for ref in units[name][1]:
                        for hit in resolve(rel, units, imps, ref, reviewed_classes):
                            if hit[1] not in selected[hit[0]] and hit[1] in hashes[hit[0]]:
                                todo.append(hit)
                                grew = True
        if not grew:
            break

    out = {"comment": "Built by tools/build_reviewed_functions.py; see NoiraDEVIL_reviewed.py", "revisions": REVISIONS,
           "files": {}, "lines": {}}
    for rel in SEEDS:
        # A unit that a reviewed revision does not have may also be absent (null): that revision's
        # reviewed units do not call it, e.g. a method removed upstream.
        out["files"][rel] = {"file_sha256": sorted(v[2] for v in versions[rel]),
                             "units": {n: sorted(hashes[rel][n]) + ([None] if any(n not in u for u, _ in parsed[rel]) else [])
                                       for n in sorted(selected[rel])}}
    for key, (rel, qual, base_line) in LINES.items():
        base = versions[rel][0][1].replace("\r\n", "\n").split("\n")
        marker = base[base_line - 1].strip()
        rels = set()
        for rev, text, _ in versions[rel]:
            text = text.replace("\r\n", "\n")
            code = [c for c in codes(compile(text, rel, "exec", dont_inherit=True)) if c.co_qualname == qual]
            if len(code) != 1:
                raise SystemExit(f"{key}: {qual} not found in {rev}")
            code = code[0]
            src = text.split("\n")
            lines = sorted({ln for _, _, ln in code.co_lines() if ln and src[ln - 1].strip() == marker})
            if len(lines) != 1:
                raise SystemExit(f"{key}: marker {marker!r} not unique in {rev}")
            rels.add(lines[0] - code.co_firstlineno)
        out["lines"][key] = sorted(rels)
        print(f"{key}: {marker[:70]!r} -> {sorted(rels)}")
    (HERE / "reviewed_functions.json").write_text(json.dumps(out, indent=1, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    for rel in SEEDS:
        total = len(hashes[rel])
        print(f"{rel}: {len(selected[rel])}/{total} units reviewed, revisions {[v[0][:9] for v in versions[rel]]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
