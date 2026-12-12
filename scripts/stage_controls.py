"""Prepare the Windows CI comparison tree without touching candidate files."""
from pathlib import Path
import shutil
root = Path(__file__).resolve().parents[1]
out = root.parent / 'controls'
out.mkdir(exist_ok=False)
for sub in ('experiments', 'kernels', 'ci/controls'):
    shutil.copytree(root/sub, out/sub)
shutil.copytree(root/'ci/controls/v83', out/'kernels', dirs_exist_ok=True)
shutil.copytree(root/'ci/controls/v82', out/'build/v82-reference/kernels')
