# -*- mode: python ; coding: utf-8 -*-
import importlib.util
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = [('assets', 'assets')]
binaries = []
hiddenimports = [
    'PIL._tkinter_finder',
    'cuda_backend',
    'processing_logic',
    'plotting_logic',
    'report_logic',
    'scipy.special._cdflib',
    'sklearn.utils._typedefs',
    'sklearn.neighbors._partition_nodes',
]

# Pacotes obrigatorios com binarios/dados dinamicos
for pkg in ('nolds', 'antropy', 'ttkthemes', 'PIL', 'numba', 'llvmlite'):
    if importlib.util.find_spec(pkg) is not None:
        tmp_ret = collect_all(pkg)
        datas += tmp_ret[0]
        binaries += tmp_ret[1]
        hiddenimports += tmp_ret[2]

# Pacotes CUDA opcionais (empacotados automaticamente se instalados no ambiente de build)
cuda_pkgs = ('cupy', 'cupy_backends', 'cuda')
for pkg in cuda_pkgs:
    if importlib.util.find_spec(pkg) is not None:
        tmp_ret = collect_all(pkg)
        datas += tmp_ret[0]
        binaries += tmp_ret[1]
        hiddenimports += tmp_ret[2]

# Coleta direta das bibliotecas compartilhadas NVIDIA CUDA 12/13 (Linux .so e Windows .dll)
import site as _site
_nvidia_dirs = []
for _sp in (_site.getsitepackages() if hasattr(_site, 'getsitepackages') else []):
    _cand = Path(_sp) / 'nvidia'
    if _cand.is_dir():
        _nvidia_dirs.append(_cand)
for _nv_root in _nvidia_dirs:
    for _ext in ('*.so*', '*.dll'):
        for _lib in _nv_root.rglob(_ext):
            if _lib.is_file():
                _rel_parent = str(Path('nvidia') / _lib.relative_to(_nv_root).parent)
                binaries.append((str(_lib), _rel_parent))
    for _inc in _nv_root.rglob('include'):
        if _inc.is_dir():
            _rel_inc = str(Path('nvidia') / _inc.relative_to(_nv_root))
            datas.append((str(_inc), _rel_inc))

icon_file = 'assets/lacev-App.ico' if Path('assets/lacev-App.ico').exists() else None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# Modo --onedir: inicializacao instantanea (<1s) e compatibilidade total com bibliotecas CUDA
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='LacevApp',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[icon_file] if icon_file else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='LacevApp',
)
