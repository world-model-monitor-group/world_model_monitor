"""Import shim that makes `import libero` resolve to third_party/LIBERO-plus.

Why this exists: hf-libero (pulled in by lerobot[libero]) installs `libero` as a *regular*
package (it has an __init__.py), while LIBERO-plus's top-level `libero/` is a *namespace*
package. Python always prefers a regular package over a namespace package, regardless of
sys.path order, so putting the LIBERO-plus clone on PYTHONPATH is not enough. lerobot's own
Dockerfile.benchmark.libero_plus works around that by uninstalling hf-libero; this shim avoids
touching the environment instead.

This file is a regular package whose __path__ points at the LIBERO-plus clone, so
`libero.libero`, `libero.lifelong`, ... load from there. Activate it by putting this shim's
parent directory *first* on PYTHONPATH (see .envrc, WMM_LIBERO_VARIANT=plus).
"""

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_PLUS = os.path.abspath(os.path.join(_HERE, "..", "..", "LIBERO-plus", "libero"))
if not os.path.isdir(_PLUS):
    raise ImportError(
        f"LIBERO-plus checkout not found at {_PLUS}; run `git submodule update --init third_party/LIBERO-plus`"
    )
__path__ = [_PLUS]  # noqa: F841  (module attribute, read by the import system)
