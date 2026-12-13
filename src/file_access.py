"""Keep saved Windows project files accessible through inherited folder permissions."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_prepared_directories: set[Path] = set()


def _inheritance_disabled(path: Path) -> bool:
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL('advapi32', use_last_error=True)
    get_security = api.GetFileSecurityW
    get_security.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p,
                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    needed = wintypes.DWORD()
    get_security(str(path), 4, None, 0, ctypes.byref(needed))
    if not needed.value:
        raise ctypes.WinError(ctypes.get_last_error())
    descriptor = ctypes.create_string_buffer(needed.value)
    if not get_security(str(path), 4, descriptor, needed.value, ctypes.byref(needed)):
        raise ctypes.WinError(ctypes.get_last_error())
    control, revision = wintypes.WORD(), wintypes.DWORD()
    get_control = api.GetSecurityDescriptorControl
    get_control.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.WORD),
                            ctypes.POINTER(wintypes.DWORD)]
    if not get_control(descriptor, ctypes.byref(control), ctypes.byref(revision)):
        raise ctypes.WinError(ctypes.get_last_error())
    return bool(control.value & 0x1000)  # SE_DACL_PROTECTED


def inherit_project_access(path: Path, *, refresh: bool = False) -> None:
    """Enable inheritance on a saved file and newly created parent directories."""
    if os.name != 'nt':
        return
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError('Permission changes must stay inside the project')
    parents = list(path.relative_to(PROJECT_ROOT).parents)[:-1]
    targets = [PROJECT_ROOT / parent for parent in reversed(parents)] + [path]
    for target in targets:
        if target in _prepared_directories:
            continue
        if not _inheritance_disabled(target) and not (refresh and target == path):
            if target.is_dir():
                _prepared_directories.add(target)
            continue
        result = subprocess.run(
            ['icacls.exe', str(target), '/inheritance:e'],
            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode:
            raise PermissionError(f'Cannot restore inherited access: {target}')
        if target.is_dir():
            _prepared_directories.add(target)
