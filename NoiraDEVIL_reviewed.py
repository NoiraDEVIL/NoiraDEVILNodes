"""Function-level review of the upstream ComfyUI sources the accelerated paths depend on.

A whole-file hash breaks on every unrelated edit (a renamed display name in nodes.py, a new
text encoder in sd.py). Here each guarded file is split into functions, methods, class headers
and module-level assignments, and only the ones the accelerated paths call, directly or
through other reviewed code, are compared with the reviewed sources (reviewed_functions.json,
built by tools/build_reviewed_functions.py). An update that leaves them unchanged keeps the
acceleration; one that changes any of them falls back to stock ComfyUI, as before.

Caller checks use the line inside the calling function (f_lineno - co_firstlineno), so code
added above a reviewed function does not move it.
"""
import ast
import hashlib
import json
import os
import sys
import textwrap
from pathlib import Path

DATA_FILE = Path(__file__).with_name("reviewed_functions.json")
_DATA = None
_CACHE = {}


def data():
    global _DATA
    if _DATA is None:
        _DATA = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return _DATA


def comfy_root():
    comfy = sys.modules.get("comfy")
    if comfy is not None and getattr(comfy, "__file__", None):
        return Path(comfy.__file__).resolve().parent.parent
    # comfy has no __init__.py (namespace package): use its search path, not this file's location,
    # which points at the wrong ComfyUI when custom_nodes is a link shared between installs.
    for entry in getattr(comfy, "__path__", None) or ():
        return Path(entry).resolve().parent
    return Path(__file__).resolve().parents[2]


def _normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _names(node):
    found = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            found.add(n.id)
        elif isinstance(n, ast.Attribute):
            found.add("." + n.attr)  # obj.attr: a method or attribute of some object
            parts = []
            value = n
            while isinstance(value, ast.Attribute):
                parts.append(value.attr)
                value = value.value
            if isinstance(value, ast.Name):
                parts.append(value.id)
                found.add(".".join(reversed(parts)))
    return found


def entries(text):
    """Map each reviewed unit of a source file to (sha256 of its normalized text, names it uses)."""
    text = _normalize(text)
    tree = ast.parse(text)
    lines = text.split("\n")
    units = {}

    def span(node):
        start = min([d.lineno for d in getattr(node, "decorator_list", ())] + [node.lineno])
        return start, node.end_lineno

    def body(start, end, skip=()):
        keep = [lines[i - 1].rstrip() for i in range(start, end + 1) if not any(a <= i <= b for a, b in skip)]
        return textwrap.dedent("\n".join(keep)).strip("\n")

    def add(name, src, node):
        old = units.get(name)
        units[name] = (old[0] + "\n" + src if old else src, (old[1] if old else set()) | _names(node))

    def visit_class(node, prefix):
        name = prefix + node.name
        skip = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(name + "." + item.name, body(*span(item)), item)
                skip.append(span(item))
            elif isinstance(item, ast.ClassDef):
                visit_class(item, name + ".")
                skip.append(span(item))
        header = ast.Module(body=[i for i in node.body if not isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))] + node.bases + node.decorator_list, type_ignores=[])
        add(name, body(*span(node), skip=skip), header)

    def targets(node):
        out = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
        return out

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.name, body(*span(node)), node)
        elif isinstance(node, ast.ClassDef):
            visit_class(node, "")
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr)):
            continue
        else:
            src = body(*span(node))
            for name in targets(node):
                add(name, src, node)
            for sub in node.body if hasattr(node, "body") else ():
                if isinstance(sub, ast.ClassDef):
                    visit_class(sub, "")
    return {k: (_digest(src), names) for k, (src, names) in units.items()}


def imports(text):
    """Local names bound to other modules: {'mm': 'comfy.model_management', 'foo': 'comfy.x:foo'}."""
    out = {}
    for node in ast.walk(ast.parse(_normalize(text))):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
                else:
                    out[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                out[a.asname or a.name] = node.module + ":" + a.name
    return out


def _live(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(key)
    if hit is None:
        raw = Path(path).read_bytes()
        try:
            units = {k: v[0] for k, v in entries(raw.decode("utf-8")).items()}
        except (SyntaxError, UnicodeDecodeError, ValueError):
            units = None
        hit = (hashlib.sha256(raw).hexdigest(), units)
        _CACHE[key] = hit
    return hit


def changed(rel, root=None):
    """Reviewed units of an upstream file that differ from every reviewed version; [] when it is safe."""
    spec = data()["files"].get(rel)
    if spec is None:
        return ["<not reviewed>"]
    live = _live(Path(root or comfy_root()) / rel)
    if live is None:
        return ["<missing>"]
    digest, units = live
    if digest in spec["file_sha256"]:
        return []
    if units is None:
        return ["<unparsable>"]
    return sorted(name for name, allowed in spec["units"].items() if units.get(name) not in allowed)


def ok(rel, root=None):
    return not changed(rel, root)


def module_rel(module):
    path = Path(module.__file__).resolve()
    root = comfy_root()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def module_ok(module):
    return ok(module_rel(module))


def all_changed(root=None, files=None):
    out = {}
    for rel in files or data()["files"]:
        diff = changed(rel, root)
        if diff:
            out[rel] = diff
    return out


def line(key, frame):
    """True when frame is on the reviewed line of its function for this caller check."""
    return frame is not None and frame.f_lineno - frame.f_code.co_firstlineno in data()["lines"][key]
