"""NoiraDEVIL start-of-render banner, shared by every NoiraDEVILNodes node."""
import logging
import os
import sys
import time

import comfy.patcher_extension as pe

KEY = "noiradevil_banner"
LOG = logging.getLogger("NoiraDEVILNodes")
TEXT = "Let's make open-source models leave closed-source models in the dust."
SIGN = "- NoiraDEVIL"
WIDTH = 60
_last = [0.0]


def _console():
    """True when output goes to a console window; on Windows also turns on ANSI colours."""
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if k.GetConsoleMode(h, ctypes.byref(mode)):
                k.SetConsoleMode(h, mode.value | 0x0004)  # virtual terminal processing
                return True
        except Exception:
            pass
    # ComfyUI wraps sys.stdout in a log interceptor, so ask the original stream
    real = sys.__stdout__ or sys.stdout
    return bool(getattr(real, "isatty", lambda: False)())


def _rgb(r, g, b):
    return f"\x1b[38;2;{r};{g};{b}m"


def _gradient(s, a, b):
    n = max(len(s) - 1, 1)
    out = []
    for i, ch in enumerate(s):
        t = i / n
        out.append(_rgb(*(round(a[j] + (b[j] - a[j]) * t) for j in range(3))) + ch)
    return "".join(out)


def _coloured():
    reset, bold = "\x1b[0m", "\x1b[1m"
    rule = _gradient("=" * WIDTH, (150, 0, 24), (190, 40, 255))
    return ("\n" + rule + reset + "\n"
            + bold + _gradient(TEXT, (255, 40, 70), (200, 80, 255)) + reset + "\n"
            + " " * (WIDTH - len(SIGN) - 2) + bold + _rgb(255, 255, 255) + SIGN + reset + "\n"
            + rule + reset)


def _plain():
    rule = "=" * WIDTH
    return "\n" + rule + "\n" + TEXT + "\n" + " " * (WIDTH - len(SIGN) - 2) + SIGN + "\n" + rule


def show():
    """Prints the banner once per render (nodes that share a render print it once)."""
    now = time.monotonic()
    if now - _last[0] < 5.0:
        return
    _last[0] = now
    # colour by default, like other ComfyUI packs; set NO_COLOR=1 for plain text
    colour = os.environ.get("NO_COLOR") is None
    if colour:
        _console()
    LOG.info(_coloured() if colour else _plain())


def _outer(executor, *args, **kwargs):
    show()
    return executor(*args, **kwargs)


def attach(model_patcher):
    """Adds the banner to a (cloned) model so it prints when sampling starts."""
    if not model_patcher.get_wrappers(pe.WrappersMP.OUTER_SAMPLE, KEY):
        model_patcher.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, KEY, _outer)
    return model_patcher
