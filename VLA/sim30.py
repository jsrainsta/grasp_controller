"""Run controller against ideal servo readbacks and scripted near outputs. No devices."""
from pathlib import Path
from unittest.mock import Mock
import json, sys, copy
H=Path(__file__).resolve().with_name("V3.0_20261217")
C=H.parents[1]/"k210_camera"
sys.path.insert(0,str(C))
from vla_v11_trial import Trial
read=lambda path: json.loads(path.read_text(encoding="utf8"))
rows=read(H/"samples.json")
for a in read(H/"real.json"):
    if "view" not in a or not rows[a["i"]]["test"]:continue
    r=rows[a["i"]]
    state=copy.deepcopy(next(o["after"] for o in read(C/"controller_results"/r["run"])["observations"] if o.get("visual")))
    t=Trial(dict(arm_url="disabled",motion_profile=str(C/"grasp_motion_fixed_placement_trial.json"),vla_version="3.0",vla_support_z_cm=-4.38),None,"请抓取奥美拉唑肠溶胶囊",preview=False,worker_factory=Mock)
    def response(stage,**kw):
        if stage=="bottle_language":return dict(score=1)
        if stage=="bottle_first":return a
        return dict(delta_mm=[*kw["error"],-min(15,kw["height"]-20)],close_score=float(kw["height"]<=22),context=[0]*6)
    def move(targets,s,purpose,**kw):
        state["joint_median"].update(targets)
        for sample in state["pose_samples"]:
            for v in sample["data"]["joint_positions"]:
                v["position"]=state["joint_median"][str(v["id"])]
        return state
    t.worker.query=response
    t.observe=lambda cam,stage:(dict(stage=stage,image=r["file"],state=r["q"]),state)
    t.save=lambda:json.dumps(t.report,allow_nan=False)
    t.move=move
    assert t.run(None)["status"]=="vla24_lifted"
    print("ideal",a["i"],"ok")
