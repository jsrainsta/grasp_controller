from cache23 import *
p=policy('2.41')
results={}
for f in sorted((C/'vision_grasp_images').glob('2026121*/*.jpg')):
    try: results[f.name]=p.propose_v12(str(f),'2.41')['boxes']
    except Exception as e:print(f.name,str(e));results[f.name]=[]
v1.write(B.parent/'height_boxes2.json',results)
print(len(results))