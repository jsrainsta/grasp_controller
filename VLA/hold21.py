from boardless21 import *
def check(q0,q1,tracked):
    step=tcp(q1)-tcp(q0)
    scale=tracked['print_scale']
    return dict(rise_mm=float(step[2]),travel_allowed=False,
                candidate=bool(step[2]>=16 and np.linalg.norm(step[:2])<7 and scale is not None and .94<=scale<=1.06 and tracked['points']>=20))
if __name__=='__main__':
    rows=[]
    for r in read(DIR/'lift.json'):
        if r['task']==4:
            tracked=next(a for a in read(DIR/'verification.json') if a['image']==r['image'])
            x=check(r['before'],r['state'],tracked)
            rows.append(dict(**r,**x))
            print(r['split'],r['held'],x['candidate'],round(x['rise_mm'],1))
    save('hold.json',rows)
