"""Stage comparison-only kernels in a disposable Windows CI checkout."""
from pathlib import Path
import os, shutil, subprocess
root = Path(__file__).resolve().parents[1]
if os.environ.get('GITHUB_ACTIONS') != 'true' or root.name != 'frozen':
    raise SystemExit('Only run in a fresh frozen CI checkout')
if subprocess.check_output(['git','status','--porcelain','--','kernels'],cwd=root):
    raise SystemExit('Refusing to overlay a modified kernel tree')
shutil.copytree(root/'ci/controls/v83', root/'kernels', dirs_exist_ok=True)
shutil.copytree(root/'ci/controls/v82', root/'build/v82-reference/kernels')
