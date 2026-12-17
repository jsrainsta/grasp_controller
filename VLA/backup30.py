from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
root=Path(__file__).resolve().parents[1]
h=root/'VLA/V3.0_20261217'
rows=json.loads((h/'samples.json').read_text(encoding='utf8'))
files=set(h.glob('*'))|set(h.parent.glob('*30.py'))|{h.parent/'vla_v11_worker.py',root/'yolo/dataset/medicine-boxes.ndjson'}
files.update(root/'k210_camera'/n for n in ['grasp_controller.py','vla_v11_trial.py','vla_versions.py','vla_bottle30.py','test_vla_bottle30.py','bottle_omeprazole.json','bottle_grasp_policy.py'])
files.update(Path(r['file']) for r in rows)
dest=Path('E:/medicine_vla/training')/h.name/'training_backup.zip'
entries=[(f,f.relative_to(root).as_posix()) for f in sorted(files) if f.is_file()]
assert len(entries)==len(files)
with ZipFile(dest,'x',ZIP_DEFLATED) as z:
    for f,name in entries:z.write(f,name)
with ZipFile(dest) as z:
    assert z.testzip() is None
    print(len(z.namelist()),dest,dest.stat().st_size)
