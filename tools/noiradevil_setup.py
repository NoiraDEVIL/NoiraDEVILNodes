"""One-click setup and check for NoiraDEVILNodes on ComfyUI portable (Windows).

Started by NoiraDEVIL_INSTALL.cmd (install + check) or NoiraDEVIL_CHECK.cmd (check only).
It installs only what is missing: node packs at their tested commits, small Python
packages, Python.h for Triton, and (if you say yes) the model files. Existing node
folders, Torch and CUDA are never replaced. ComfyUI itself is never modified.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

PKG = Path(__file__).resolve().parent.parent
COMFY = PKG.parent.parent
PORTABLE = COMFY.parent
EMBED = PORTABLE / 'python_embeded'
LOCK = json.loads((PKG / 'compatibility.json').read_text(encoding='utf-8'))


def function_review():
    """NoiraDEVIL_reviewed.py: compares only the ComfyUI functions the accelerated paths hook."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("NoiraDEVIL_reviewed", PKG / "NoiraDEVIL_reviewed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
GB = 1024 ** 3

HF = 'https://huggingface.co/{}/resolve/main/{}'
MODELS = {  # file: (folder, url, bytes or None)
    'minimax_h3_fl2va_bf16.safetensors': ('diffusion_models', HF.format('Comfy-Org/MiniMax-H3', 'diffusion_models/minimax_h3_fl2va_bf16.safetensors'), 66280487368),
    'NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors': ('diffusion_models', HF.format('NoiraDEVIL/NoiraDEVIL-H3-Mixed', 'NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors'), 50337189240),
    'qwen3vl_32b_minimax_h3_int8_convrot.safetensors': ('text_encoders', HF.format('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors'), 27141342152),
    'minimax_h3_video_vae_fp16.safetensors': ('vae', HF.format('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_fp16.safetensors'), 5207808496),
    'minimax_h3_audio_vae_fp32.safetensors': ('vae', HF.format('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors'), 605254808),
    'pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors': ('loras', HF.format('Lakonik/pi-H3', 'pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors'), 2192176240),
    'raft_large_C_T_SKHT_V2-ff5fadd5.pth': ('optical_flow', 'https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth', None),
}
COMMON = ['qwen3vl_32b_minimax_h3_int8_convrot.safetensors', 'minimax_h3_video_vae_fp16.safetensors',
          'minimax_h3_audio_vae_fp32.safetensors', 'raft_large_C_T_SKHT_V2-ff5fadd5.pth']
WORKFLOWS = {
    'Mixed, 50 steps': ['NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors'] + COMMON,
    'Mixed + pi-H3 turbo, 2 steps': ['NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors', 'pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors'] + COMMON,
    'Original BF16 + V105': ['minimax_h3_fl2va_bf16.safetensors'] + COMMON,
}
PYZIP = {'3.10': '3.10.11', '3.11': '3.11.9', '3.12': '3.12.7', '3.13': '3.13.2'}
TRITON = {6: '<3.3', 7: '<3.4', 8: '<3.5', 9: '<3.6', 10: '<3.7', 14: '<3.9'}  # torch 2.x minor -> triton-windows

problems, notes = [], []


def say(text=''):
    print(text, flush=True)


def head(text):
    say()
    say('=== ' + text + ' ' + '=' * max(3, 66 - len(text)))


def bad(text):
    problems.append(text)
    say('  [X] ' + text)


def ok(text):
    say('  [OK] ' + text)


def info(text):
    say('  [..] ' + text)


def ask(question, default='y'):
    try:
        answer = input('  ' + question + (' [Y/n] ' if default == 'y' else ' [y/N] ')).strip().lower()
    except EOFError:
        answer = ''
    return (answer or default).startswith('y')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size=None):
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={'User-Agent': 'NoiraDEVILNodes-setup', **({'Range': f'bytes={have}-'} if have else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:
            have = 0
        total = size or (int(r.headers.get('Content-Length', 0)) + have) or None
        start, last = time.time(), 0
        with open(part, 'ab' if have else 'wb') as f:
            done = have
            while True:
                block = r.read(8 << 20)
                if not block:
                    break
                f.write(block)
                done += len(block)
                if time.time() - last > 2:
                    last = time.time()
                    speed = (done - have) / max(1e-3, last - start) / 1024 ** 2
                    pct = f'{100 * done / total:5.1f}%' if total else ''
                    print(f'\r     {pct} {done / GB:6.2f} GB  {speed:6.1f} MB/s   ', end='', flush=True)
    print()
    if size and part.stat().st_size != size:
        raise RuntimeError(f'{dest.name}: got {part.stat().st_size} bytes, expected {size}; run the installer again to resume')
    os.replace(part, dest)


def packs():
    items = list(LOCK['dependencies'])
    items += [p for p in LOCK['optional_mixed_and_turbo']['node_packs'] if p.get('commit')]
    return items


def revision(path):
    marker = path / '.noiradevil_commit'
    if (path / '.git').exists():
        try:
            return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
        try:
            import pygit2
            return str(pygit2.Repository(str(path)).head.target)
        except Exception:
            return None
    return marker.read_text().strip() if marker.exists() else None


def install_pack(item, dest):
    url, commit = item['url'], item['commit']
    if shutil.which('git'):
        subprocess.run(['git', '-c', 'core.autocrlf=true', 'clone', '-q', '--no-checkout', url, str(dest)], check=True)
        subprocess.run(['git', '-C', str(dest), '-c', 'core.autocrlf=true', '-c', 'core.eol=crlf', '-c', 'advice.detachedHead=false',
                        'checkout', '-q', '--detach', commit], check=True)
        return
    # No git: download the exact commit as a zip; .py files get CRLF like a Windows git checkout.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / 'pack.zip'
        download(url[:-4] + f'/archive/{commit}.zip', archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        inner = next(p for p in Path(tmp).iterdir() if p.is_dir())
        for py in inner.rglob('*.py'):
            data = py.read_bytes()
            py.write_bytes(data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
        (inner / '.noiradevil_commit').write_text(commit)
        shutil.move(str(inner), str(dest))


def pip(*args):
    constraints = Path(tempfile.gettempdir()) / 'noiradevil_constraints.txt'
    pinned = []
    for name in ('torch', 'torchvision', 'torchaudio', 'numpy'):
        try:
            pinned.append(f'{name}=={md.version(name)}')
        except md.PackageNotFoundError:
            pass
    constraints.write_text('\n'.join(pinned))
    cmd = [sys.executable, '-s', '-m', 'pip', 'install', '--no-warn-script-location', '-c', str(constraints), *args]
    return subprocess.run(cmd).returncode == 0


def step_packs(install):
    head('Node packs')
    root = COMFY / 'custom_nodes'
    for item in packs():
        dest = root / item['directory']
        if not dest.exists() and install:
            info(f"installing {item['directory']} ({item['commit'][:7]}) ...")
            try:
                install_pack(item, dest)
            except Exception as e:
                bad(f"{item['directory']}: install failed: {e}")
                continue
        if not dest.is_dir():
            bad(f"{item['directory']} is missing ({item['nodes']})")
            continue
        rev = revision(dest)
        if rev == item['commit']:
            ok(f"{item['directory']} {rev[:7]}")
        elif rev is None:
            ok(f"{item['directory']} (installed, revision unknown)")
        else:
            notes.append(f"{item['directory']} is at {rev[:7]}, tested {item['commit'][:7]}; it was left as it is")
            ok(f"{item['directory']} {rev[:7]} (tested {item['commit'][:7]}, left as it is)")


def step_python(install):
    head('Python packages')
    need = []
    for module, package in (('psutil', 'psutil'), ('av', 'av')):
        try:
            __import__(module)
            ok(package)
        except ImportError:
            need.append(package)
    if need and install:
        info('installing ' + ' '.join(need) + ' ...')
        pip(*need)
        need = [p for p in need if subprocess.run([sys.executable, '-s', '-c', f'import {"av" if p == "av" else p}']).returncode]
    for package in need:
        bad(f'Python package {package} is missing')
    torch_version = md.version('torch') if _has('torch') else None
    if torch_version is None:
        bad('Torch is not installed in this Python; use the official ComfyUI portable build')
        return
    ok('torch ' + torch_version)
    try:
        import triton  # noqa: F401
        ok('triton ' + md.version('triton-windows') if _has('triton-windows') else 'triton')
    except ImportError:
        minor = int(re.match(r'2\.(\d+)', torch_version).group(1)) if re.match(r'2\.(\d+)', torch_version) else None
        spec = TRITON.get(minor)
        if install and spec:
            info(f'installing triton-windows{spec} (turbo workflow) ...')
            pip(f'triton-windows{spec}')
        try:
            import triton  # noqa: F401,F811
            ok('triton')
        except ImportError:
            notes.append('Triton is missing: only the turbo workflow needs it; see https://github.com/woct0rdho/triton-windows for the version that matches your Torch')
            info('triton missing (only the turbo workflow needs it)')
    header = Path(sys.base_prefix) / 'include' / 'Python.h'
    if header.is_file():
        ok('Python.h for Triton')
        return
    version = f'{sys.version_info[0]}.{sys.version_info[1]}'
    if install and version in PYZIP and EMBED.is_dir():
        info('adding Python.h and libs for Triton ...')
        archive = Path(tempfile.gettempdir()) / f'python_{PYZIP[version]}_include_libs.zip'
        try:
            download(f'https://github.com/woct0rdho/triton-windows/releases/download/v3.0.0-windows.post1/python_{PYZIP[version]}_include_libs.zip', archive)
            with zipfile.ZipFile(archive) as z:
                z.extractall(EMBED)
            archive.unlink()
        except Exception as e:
            info(f'could not add Python.h: {e}')
    if header.is_file():
        ok('Python.h for Triton')
    else:
        notes.append('Python.h is missing: the turbo workflow (Sol-Attn / Triton) will fail; run tools/fix_triton_python.bat')
        info('Python.h missing (only the turbo workflow needs it)')


def _has(dist):
    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


def page_file_gb():
    # GlobalMemoryStatusEx works where the psutil performance counters are disabled.
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong)] + \
                   [(n, ctypes.c_ulonglong) for n in ('phys', 'availPhys', 'pageFile', 'availPageFile', 'virtual', 'availVirtual', 'ext')]
    s = Status()
    s.dwLength = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        return None
    return max(0, s.pageFile - s.phys) / GB


def step_system():
    head('GPU, RAM and disk')
    try:
        import warnings
        warnings.filterwarnings('ignore')
        import torch
        if not torch.cuda.is_available():
            bad('No CUDA GPU visible to Torch (NVIDIA driver or CUDA build of Torch missing)')
        else:
            p = torch.cuda.get_device_properties(0)
            cap = f'{p.major}.{p.minor}'
            line = f'{p.name}, {p.total_memory / GB:.1f} GB VRAM, compute {cap}'
            if (p.major, p.minor) < (8, 0):
                bad(line + ': the workflows need an RTX 30 series or newer (compute 8.0+)')
            else:
                ok(line)
            if p.total_memory < 11 * GB:
                notes.append('Less than 12 GB VRAM: lower the megapixels on the RESOLUTION node if a run stops with out of memory')
    except Exception as e:
        bad(f'Torch could not start: {e}')
    try:
        import psutil
        ram = psutil.virtual_memory().total / GB
        ok(f'{ram:.0f} GB RAM')
        if ram < 60:
            swap = page_file_gb()
            if swap is not None and swap < 30:  # page file size reads ~1 GB low
                notes.append(f'{ram:.0f} GB RAM and a {swap:.0f} GB page file: set the Windows page file to at least 32 GB on an SSD')
    except Exception:
        pass
    free = shutil.disk_usage(COMFY).free / GB
    ok(f'{free:.0f} GB free on the ComfyUI disk')


def step_core():
    head('ComfyUI version')
    try:
        rev = subprocess.check_output(['git', '-C', str(COMFY), 'rev-parse', '--short', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        try:
            import pygit2
            rev = str(pygit2.Repository(str(COMFY)).head.target)[:9]
        except Exception:
            rev = 'unknown'
    info('ComfyUI ' + rev)
    also = LOCK.get('also_reviewed_sha256', {})
    v4_files = ('comfy/ldm/minimax/model.py', 'comfy/model_prefetch.py')
    review = function_review()
    changed, line_endings, functions = [], [], []
    for rel, expected in LOCK['guarded_upstream_sha256'].items():
        path = COMFY / rel
        if not path.is_file():
            changed.append(rel)
            continue
        digest = sha(path)
        if digest == expected or digest in also.get(rel, ()):
            continue
        if rel in review.data()['files']:
            diff = review.changed(rel, COMFY)
            if diff:
                changed.append(rel)
                functions.append(f"{rel}: {', '.join(diff[:4])}" + (' ...' if len(diff) > 4 else ''))
            continue
        if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest() == expected:
            line_endings.append(rel)
        else:
            changed.append(rel)
    for rel in line_endings:
        notes.append(f'{rel} has the reviewed content with LF line endings; check out ComfyUI with core.autocrlf=true')
    for text in functions:
        notes.append('changed reviewed functions: ' + text)
    if not changed and not line_endings:
        ok('the ComfyUI functions the acceleration hooks are unchanged: V4 cache and BF16 + V105 can run')
        return
    if any(r in changed + line_endings for r in v4_files):
        notes.append('comfy/ldm/minimax/model.py or comfy/model_prefetch.py differs from the reviewed ComfyUI: the V4 cache switches itself off (stock speed, same result)')
        info('V4 cache: stock mode on this ComfyUI')
    v105 = [r for r in changed + line_endings if r not in v4_files]
    if v105:
        notes.append('BF16 + V105 runs in stock mode on this ComfyUI (differs in ' + ', '.join(v105[:3]) + (' ...' if len(v105) > 3 else '') + '): '
                     "the workflow still works at stock speed until NoiraDEVILNodes reviews the changed functions")
        info('V105 BF16 path: stock mode on this ComfyUI')


def step_models(install):
    head('Models')
    models = COMFY / 'models'
    missing = []
    for name, (folder, url, size) in MODELS.items():
        path = models / folder / name
        if path.is_file() and (size is None or path.stat().st_size == size):
            ok(f'{folder}/{name}')
        elif path.is_file():
            bad(f'{folder}/{name} has the wrong size ({path.stat().st_size} bytes); delete it and download it again')
        else:
            missing.append(name)
            info(f'missing {folder}/{name}')
    ready = [w for w, files in WORKFLOWS.items() if not set(files) & set(missing)]
    if install and missing:
        say()
        say('  Download missing models for which workflows?')
        choices = list(WORKFLOWS) + ['all of them']
        for i, w in enumerate(choices, 1):
            files = [f for f in (WORKFLOWS.get(w) or MODELS) if f in missing]
            total = sum(MODELS[f][2] or 0 for f in files) / GB
            say(f'    {i}) {w}  ({len(files)} files, {total:.1f} GB)')
        say('    0) none, I will copy them myself')
        try:
            pick = input('  Choice [0]: ').strip() or '0'
        except EOFError:
            pick = '0'
        if pick.isdigit() and 1 <= int(pick) <= len(choices):
            w = choices[int(pick) - 1]
            files = [f for f in (WORKFLOWS.get(w) or MODELS) if f in missing]
            need = sum(MODELS[f][2] or 0 for f in files)
            if need > shutil.disk_usage(COMFY).free - 5 * GB:
                bad(f'not enough free disk space for {need / GB:.0f} GB of models')
            else:
                for f in files:
                    folder, url, size = MODELS[f]
                    (models / folder).mkdir(parents=True, exist_ok=True)
                    say(f'  downloading {f} ...')
                    try:
                        download(url, models / folder / f, size)
                        missing.remove(f)
                        ok(f)
                    except Exception as e:
                        bad(f'{f}: download failed: {e} (run the installer again to resume)')
        ready = [w for w, files in WORKFLOWS.items() if not set(files) & set(missing)]
    if not ready:
        bad('no workflow has all its models yet')
    for w, files in WORKFLOWS.items():
        lack = [f for f in files if f in missing]
        if w in ready:
            ok('models complete for: ' + w)
        else:
            info(f'{w}: needs ' + ', '.join(lack))


def step_import_test():
    head('Loading ComfyUI once to test every node pack')
    info('this takes about a minute ...')
    cmd = [sys.executable, '-s', 'main.py', '--quick-test-for-ci', '--windows-standalone-build', '--disable-auto-launch']
    cli = COMFY / 'comfy' / 'cli_args.py'
    if cli.is_file() and '--disable-assets' in cli.read_text(encoding='utf-8', errors='replace'):
        cmd.append('--disable-assets')  # lets the test run while ComfyUI itself is open
    # The child writes to a pipe, where Windows Python defaults to the ANSI code page; a node that
    # prints an emoji would then crash ComfyUI with UnicodeEncodeError. Force UTF-8 output.
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    r = subprocess.run(cmd, cwd=COMFY, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    log = r.stdout + r.stderr
    names = [p['directory'] for p in packs()] + [PKG.name]
    failed = [n for n in names if re.search(r'IMPORT FAILED\): .*[\\/]custom_nodes[\\/]' + re.escape(n) + r'\s*$', log, re.M)]
    for n in failed:
        bad(f'{n} failed to load; see the ComfyUI console for its error')
    if r.returncode != 0 and not failed:
        bad('ComfyUI did not start: ' + (log.strip().splitlines() or ['no output'])[-1][:200])
    elif not failed:
        ok('ComfyUI started and all NoiraDEVILNodes dependencies loaded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', action='store_true', help='install what is missing, then check')
    parser.add_argument('--no-import-test', action='store_true')
    args = parser.parse_args()
    say('NoiraDEVILNodes setup' + (' (install + check)' if args.install else ' (check only)'))
    say('ComfyUI folder: ' + str(COMFY))
    if os.name != 'nt':
        bad('Windows is required')
    if not (COMFY / 'main.py').is_file():
        raise SystemExit('ComfyUI was not found next to custom_nodes/NoiraDEVILNodes')
    step_packs(args.install)
    step_python(args.install)
    step_system()
    step_core()
    step_models(args.install)
    if not args.no_import_test:
        step_import_test()
    head('Result')
    for n in notes:
        say('  note: ' + n)
    if problems:
        say(f'  {len(problems)} problem(s) left:')
        for p in problems:
            say('   - ' + p)
        say('  Fix them and run NoiraDEVIL_CHECK.cmd again. Details: custom_nodes/NoiraDEVILNodes/INSTALL.md')
        return 1
    say('  READY. Start ComfyUI with NoiraDEVIL_START.cmd and drag a workflow from')
    say('  custom_nodes/NoiraDEVILNodes/workflows onto the canvas.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
