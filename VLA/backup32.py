"""Local, versioned training backup. No uploading and no modifications to prior runs."""
from pathlib import Path
import json,zipfile
base=Path(__file__).resolve().parent
h=base/'V3.2_20261217'
out=Path('E:/medicine_vla/training')/h.name
def read(f):return json.loads(f.read_text(encoding='utf8'))
data=base/'V3.0_20261217'
pics=set(Path(r['file']) for r in read(data/'samples.json')+read(h/'extra.json'))
for r in read(h/'live32.json'):
    f=base.parent/'k210_camera/controller_results'/(r['run']+'.json')
    pics.add(f)
for r in read(h/'steps.json'):
    pics.add(base.parent/'k210_camera/controller_results'/(r['run']+'.json'))
with zipfile.ZipFile(out/'training_backup.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in [*sorted(pics),*base.glob('*32.py'),base/'vla_v11_worker.py',*h.glob('*.json'),
              *h.glob('*.md'),*h.glob('*.html'),data/'caps.json',data/'samples.json',
              base/'V3.1_20261217/ensemble.json',*[(base.parent/'k210_camera'/s) for s in
              ('vla_versions.py','vla_v11_trial.py','grasp_controller.py','vla_bottle30.py','test_vla_box32.py')]]:
        z.write(f,f.resolve().relative_to(base.parent))
    for f in [out/'motion.json',out/'vision10.safetensors',out/'vision19.safetensors']:
        z.write(f,'weights/'+f.name)
with zipfile.ZipFile(out/'training_backup.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'files', (out/'training_backup.zip').stat().st_size)
