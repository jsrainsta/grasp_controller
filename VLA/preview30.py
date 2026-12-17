"""Replay recorded first images and robot states. No network or device."""
import sys, json
from pathlib import Path
H=Path(__file__).resolve().with_name("V3.0_20261217")
C=H.parents[1]/"k210_camera"
sys.path.insert(0,str(C))
from vla_v11_trial import Trial
from unittest.mock import Mock
read=lambda path: json.loads(path.read_text(encoding="utf8"))
rows=read(H/"samples.json")
out=[]
views=[]
for a in read(H/"real.json"):
    if "view" not in a:continue
    r=rows[a["i"]]
    state=next(o["after"] for o in read(C/"controller_results"/r["run"])["observations"] if o.get("visual"))
    t=Trial(dict(arm_url="disabled",motion_profile=str(C/"grasp_motion_fixed_placement_trial.json"),vla_version="3.0",vla_support_z_cm=-4.38),None,"请抓取奥美拉唑肠溶胶囊",preview=True,worker_factory=Mock)
    t.worker.query=Mock(side_effect=[dict(score=1.),a])
    t.observe=Mock(return_value=(dict(stage="identify",image=r["file"],state=r["q"]),state))
    t.save=Mock()
    t.move=Mock(side_effect=AssertionError)
    try:
        result=t.run(None)
        json.dumps(result,allow_nan=False)
        msg=result["status"]
    except Exception as exc:msg=repr(exc)
    for view in ["LOOK_UP","LOOK_DOWN"]:
        t.worker.query=Mock(side_effect=[dict(score=1.),dict(view=view)])
        try:
            v=t.run(None)["status"]
        except Exception as exc:v=repr(exc)
        views.append(dict(i=a["i"],view=view,result=v))
    print(a["i"],msg,flush=True)
    out.append(dict(i=a["i"],test=r["test"],status=msg))
(H/"preview.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")

(H/"views.json").write_text(json.dumps(views,ensure_ascii=False,indent=2),encoding="utf8")
