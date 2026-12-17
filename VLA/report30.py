import json
from pathlib import Path
H=Path(__file__).with_name("V3.0_20261217")
read=lambda f:json.loads((H/(f+".json")).read_text(encoding="utf8"))
rows=read("samples")
real={x["i"]:x for x in read("real")}
html=['''<!doctype html><meta charset=utf-8><title>V3.0 药瓶回放</title>
<style>body{background:#142235;color:white;font:16px system-ui;margin:4%}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:18px}article{background:#23344a;padding:12px}svg{width:100%}p{line-height:1.6}</style>
<h1>V3.0 · 首图和闭爪回放</h1><p>橙框是模型定位，红点是模型估计的瓶盖中心，青圈是轮廓修正结果，白十字是人工参考。先看留出图，再看训练图。数字为样本编号。</p><section>''']
def start(i):
    path=Path(rows[i]["file"]).as_uri()
    return f'<article><svg viewBox="0 0 640 480"><image href="{path}" width="640" height="480"/>'
for g in sorted(read("geometry"),key=lambda x:(not x["test"],-x["px_error"])):
    i=g["i"]
    a=real[i]
    _,x,y,u,v,c,d,*_=a["prediction"]
    m,n,_=next(r["manual"] for r in read("scores")["vision"] if r["i"]==i)
    pts=" ".join(f"{p:.2f},{q:.2f}" for p,q in g["ring"])
    html.append(start(i)+f"""<rect x="{x}" y="{y}" width="{u-x}" height="{v-y}" stroke="orange" stroke-width="3" fill="none"/>
<circle cx="{c}" cy="{d}" r="5" fill="red"/><polygon points="{pts}" stroke="cyan" stroke-width="2" fill="none"/>
<path d="M{m-10} {n}h20 M{m} {n-10}v20" stroke="white" stroke-width="3"/></svg>
<p>#{i} · {'留出' if g['test'] else '训练'} · 修正后差 {g['px_error']:.1f} px · 台面与旧估计差 {g['z_error']:+.1f} mm</p></article>""")
html.append("</section><h2>留出的 27 张近图 · 按历史动作拍摄顺序分组</h2><p>新模型使用首图瓶轴和关节回读。旧程序每步重新估算瓶轴。橙色标题表示两者意见不同。</p><section>")
for r in read("scores")["near"]:
    if not r["test"]:continue
    i=r["i"];a=real[i]
    before=bool(r["expected"][3]);after=a["close_score"]>=.9
    html.append(start(i)+f"""</svg><p style="color:{'orange' if before!=after else 'white'}">#{i} · 旧{'闭爪' if before else '继续'} / 新{'闭爪' if after else '继续'} · 高 {a['height']:.1f} mm<br>到轴心 XY {a['error'][0]:+.1f}, {a['error'][1]:+.1f} mm · 分数 {a['close_score']:.4f}</p></article>""")
(H/"review.html").write_text("".join(html)+"</section>",encoding="utf8")
