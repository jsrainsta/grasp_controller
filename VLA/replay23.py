from cache23 import *
p=policy('2.3')
out={}
for r in v1.read(B/'frames.json'):
    if r['source']=='manual':
        out[r['path']]=p.process(dict(stage='propose',image=r['path']),'2.3')['boxes']
v1.write(B/'proposals.json',out)
data=[]
for r in v1.read(B/'closure_rows.json'):
    if r['split'] not in ['live','test']:continue
    pred=p.process(dict(stage='near',image=r['image'],instruction=r['instruction'],state=r['state'],height_mm=r['h'],target_height_mm=r['z']),'2.3')
    data.append(dict(split=r['split'],label=r['close'],image=r['image'],**pred))
v1.write(B/'replayed.json',data)
print(Counter((r['split'],r['label'],r['phase']=='ready_for_closure_check') for r in data))
