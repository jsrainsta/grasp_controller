from bottle30 import *
from safetensors.torch import save_file
from pathlib import Path
import json
H=Path(__file__).with_name('V3.0_20261217')
O=Path('E:/medicine_vla/training')/H.name
rng=np.random.default_rng(30)
data=json.loads((H/'samples.json').read_text(encoding='utf8'))
samples=[]
for r in data:
    if r['test'] or r['kind']!='first' or 'shift' in r:continue
    mat=np.array(r['board'])
    base=(mat@np.r_[r['axis'],0,1])[:3]*10
    tcp=(mat@np.r_[r['tcp'],1])[:3]*10
    for i in range(100):
        target=base+rng.uniform([-40,-60,-45],[40,60,20])
        samples.append((hover_input(target+[0,0,64],tcp+rng.uniform(-20,20,3)),target+[0,0,r['hover']*10]))
X,Y=map(np.stack,zip(*samples))
W=np.linalg.lstsq(X,Y,rcond=None)[0]
save_file({'weights':torch.tensor(W).contiguous()},O/'hover.safetensors')
print(len(X),W)
