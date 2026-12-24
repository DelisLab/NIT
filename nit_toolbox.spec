# PyInstaller spec for the Network-Information Toolbox (NIT) (one-folder, windowed).
#   pyinstaller nit_toolbox.spec --noconfirm
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = [(f"nit_toolbox/resources/{d}", f"nit_toolbox/resources/{d}")
         for d in ("neural_pid", "neural_pid_121", "neural_pid_221", "icon")]
datas += collect_data_files("leidenalg")
datas += collect_data_files("igraph")
datas += collect_data_files("scipy.stats", includes=["*.npz"])     # Sobol table (stable_null.py)

hidden = collect_submodules("nit_toolbox") + ["leidenalg", "igraph", "h5py", "scipy.special._cdflib",
                                              "matplotlib.backends.backend_qtagg", "openpyxl",
                                              # figure formats are loaded by name when saving (SVG, PDF)
                                              "matplotlib.backends.backend_svg", "matplotlib.backends.backend_pdf"]

a = Analysis(
    ["app.py"],
    pathex=["."],
    datas=datas,
    hiddenimports=hidden,
    excludes=["torch", "torchvision", "torchaudio", "numba", "llvmlite", "sklearn", "PyQt5", "PyQt6",
              "tkinter", "IPython", "jupyter", "notebook", "pytest", "skimage", "statsmodels",
              "pyqtgraph", "networkx"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="NIT", console=False,
          debug=False, strip=False, upx=False, icon="nit_toolbox/resources/icon/nit_black.ico")
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="NIT")
