# PyInstaller spec for bundling the Muse Django backend as a single binary.
# Usage: from the backend/ dir, run `pyinstaller --clean --noconfirm muse_backend.spec`.
# Output: dist/muse-backend (single-file executable).

from PyInstaller.utils.hooks import collect_all, collect_submodules, collect_data_files

def collect(name):
    datas, binaries, hidden = collect_all(name)
    return datas, binaries, hidden

# Heavy ML deps with dynamic imports — collect_all picks up .so/.dylib + data files.
HEAVY_PACKAGES = [
    "django",
    "rest_framework",
    "corsheaders",
    "huggingface_hub",
    "transformers",
    "torch",
    "torchaudio",
    "demucs",
    "librosa",
    "soundfile",
    "scipy",
    "numpy",
    "sklearn",
    "safetensors",
    "pretty_midi",
    "mido",
    "music21",
    "basic_pitch",
    "nara_wpe",
]

all_datas = []
all_binaries = []
all_hidden = []
for pkg in HEAVY_PACKAGES:
    try:
        d, b, h = collect(pkg)
        all_datas += d
        all_binaries += b
        all_hidden += h
    except Exception as e:
        print(f"  [spec] warn: collect_all({pkg!r}) failed: {e}")

# Project modules: Python finds them via sys.path rooted at backend/, but PyInstaller
# needs them listed explicitly so its tree-shaker doesn't miss the Django lazy imports.
project_hidden = [
    "muse_backend.urls",
    "muse_backend.settings",
    "muse_backend.wsgi",
    "muse_backend.asgi",
    "api.urls",
    "api.views",
    "api.tasks",
    "api.models",
    "api.serializers",
    *collect_submodules("api"),
    *collect_submodules("ml_models"),
    *collect_submodules("ml_models.prod"),
]

project_datas = [
    ("muse_backend", "muse_backend"),
    ("api", "api"),
    ("ml_models", "ml_models"),
]

excludes = [
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pandas.tests",
    "pytest",
]

a = Analysis(
    ["muse_app_entry.py"],
    pathex=["."],
    binaries=all_binaries,
    datas=project_datas + all_datas,
    hiddenimports=project_hidden + all_hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="muse-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
