from pathlib import Path
import json,html
D=Path(__file__).with_name('V2.31_20261215')
rows=json.loads((D/'data.json').read_text(encoding='utf8'))['rows']
a=json.loads((D/'mix_report.json').read_text(encoding='utf8'))
page=['''<!doctype html><meta charset="utf-8"><title>首图定位对照</title>
<style>body{background:#12202b;color:white;font:16px system-ui;margin:3%}svg{width:49%;margin-right:1%}article{padding:1em 0;border-top:1px solid #567}select{padding:.5em}</style>
<h1>V2.3 与 V2.31 首图对照</h1><p>左边为旧版，右边为新版。绿色虚线为参考框，实线和圆点为预测框和中心。蓝色代表阿昔洛韦，橙色代表红霉素，紫色代表丁酸。点击图片打开原图。</p>
<select onchange="document.querySelectorAll('article').forEach(e=>e.hidden=!e.classList.contains(this.value))">''']
for n in ['全部','多盒','边缘','抬头','有漏检或不够准','仅药瓶']:
    page.append('<option>'+n+'</option>')
page.append('</select>')
def draw(b,c,ref):
    x,y,u,v=b
    color=['#00adff','#ff7400','#e530ff'][int(c)]
    return f'<rect x="{x}" y="{y}" width="{u-x}" height="{v-y}" stroke-width="3" fill="none" '+('stroke="#00ff83" stroke-dasharray="6 4"/>' if ref else f'stroke="{color}"/><circle cx="{(x+u)/2}" cy="{(y+v)/2}" r="5" fill="{color}"/>')
for x,y in zip(a['v23']['details'],a['v231']['details']):
    r=rows[x['index']];labels=r['labels'];p=Path(r['path'])
    tags=['全部']
    if len(labels)>1:tags.append('多盒')
    if not labels:tags.append('仅药瓶')
    if r['head']:tags.append('抬头')
    for c,(l,t,u,b) in labels.items():
        if min(l,t,640-u,480-b)<=40:tags.append('边缘')
        L,T,U,B=y['boxes'][int(c)]
        area=max(0,min(u,U)-max(l,L))*max(0,min(b,B)-max(t,T))
        if y['scores'][int(c)]<.25 or 3*area<(u-l)*(b-t)+(U-L)*(B-T):tags.append('有漏检或不够准')
    page.append(f'<article class="{" ".join(tags)}"><p>{html.escape(p.name)} {" ".join(dict.fromkeys(tags[1:]))}</p>')
    url='../../'+p.relative_to(D.parents[1]).as_posix()
    for pred in [x,y]:
        page.append(f'<a href="{url}"><svg viewBox="0 0 640 480"><image href="{url}" width="640" height="480"/>')
        page.extend(draw(b,c,True) for c,b in labels.items())
        page.extend(draw(b,c,False) for c,b in enumerate(pred['boxes']) if pred['scores'][c]>=.25 and b[0]<b[2] and b[1]<b[3])
        page.append('</svg></a>')
    page.append('</article>')
(D/'compare.html').write_text(''.join(page),encoding='utf8')
