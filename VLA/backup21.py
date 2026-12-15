"""Create a new E-drive snapshot, leaving prior snapshots untouched."""
from boardless21 import *
import hashlib,shutil
from datetime import datetime
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':
    target=Path('E:/medicine_vla/training')/DIR.name
    out=target/('backup_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    (out/'images').mkdir(parents=True,exist_ok=False)
    files={Path(f) for r in read(DIR/'samples.json') for f in (r['image'],r.get('previous')) if f}
    for r in read(DIR/'near_data.json'):
        files.add(Path(read(read(CAM/'vision_grasp_results'/r['episode'])['source'])['image']))
    index={}
    for f in files:
        name=digest(f)
        dest=out/'images'/(name+f.suffix)
        if not dest.exists():shutil.copyfile(f,dest)
        assert digest(dest)==name
        index[str(f)]=dest.name
    (out/'images.json').write_text(json.dumps(index,ensure_ascii=False,indent=1),encoding='utf8')
    for folder in (CAM,DIR.parent):
        (out/folder.name).mkdir()
        for f in folder.glob('*.py'):shutil.copyfile(f,out/folder.name/f.name)
    shutil.copytree(DIR,out/'VLA'/DIR.name)
    for name in ('guard.pt','guard.npz','vision.npz'):
        shutil.copyfile(target/name,out/name)
    print(out,len(index),sum(f.stat().st_size for f in out.rglob('*') if f.is_file()))
