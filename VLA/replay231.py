from cache231 import *
p=policy('2.31')
rows=v1.read(DOC/'data.json')['rows']
out={}
for i,r in enumerate(rows):
    if r['source']=='manual' or r['split']=='test' and r['labels']:
        out[r['path']]=p.process(dict(stage='propose',image=r['path']),'2.31')['boxes']
v1.write(DOC/'proposals.json',out)
print(len(out))
r=next(r for r in v1.read(B/'closure_rows.json') if r['split']=='live')
print(p.process(dict(stage='near',image=r['image'],instruction=r['instruction'],state=r['state'],height_mm=r['h'],target_height_mm=r['z']),'2.31')['phase'])
