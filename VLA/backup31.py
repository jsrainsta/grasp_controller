from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
root=Path(__file__).resolve().parents[1]
h=root/'VLA/V3.1_20261217'
rows=json.loads((h/'data.json').read_text(encoding='utf8'))
files=set(h.glob('*'))|set(h.parent.glob('*31.py'))|{h.parent/'vla_v11_worker.py',h.parent/'bottle30.py'}
files.update(root/'k210_camera'/n for n in ['grasp_controller.py','vla_v11_trial.py','vla_versions.py','vla_bottle30.py','bottle_grasp_policy.py'])
files.update(Path(r[k]) for r in rows for k in ('image','source'))
dest=Path('E:/medicine_vla/training')/h.name/'training_backup.zip'
with ZipFile(dest,'x',ZIP_DEFLATED) as z:
    for f in sorted(files):z.write(f,f.relative_to(root).as_posix())
with ZipFile(dest) as z:
    assert z.testzip() is None
    print(len(z.namelist()),dest,dest.stat().st_size)
