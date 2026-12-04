"""Replay one archived bottle observation. No camera, HTTP, or motion calls."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bottle_grasp_policy import approach_decision, plan_to, tcp_board
from fit_grasp_handeye import robot_frame
from grasp_controller import load_config
from run_bottle_trial import BottleTrial, Detector, load_profile
from check_grasp_board import ROOT, LARGE_GRASP_BOARD_PROFILE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'controller_pc_fixed_placement_trial.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.source.read_text(encoding='utf-8'))
    index=next(i for i,x in enumerate(data['observations']) if 'npoints' in x.get('error',''))
    previous=next(x for x in reversed(data['observations'][:index]) if x.get('visual'))
    failed=data['observations'][index]
    config=load_config(a.config)
    if config.get('yolo_python'):os.environ['GRASP_YOLO_PYTHON']=config['yolo_python']
    a.output.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(calibration=Path(config['calibration']),board_profile=LARGE_GRASP_BOARD_PROFILE,
                         arm_url='offline://no-hardware',result=a.output/'replayed_observation.json')
    trial=BottleTrial(args,load_profile(),Detector(load_profile()))
    trial.board=np.array(previous['T_base_board_cm'])
    trial.axis=np.array(previous['visual']['selected']['axis_board_xy_cm'])
    nominal=robot_frame(previous['after']['joint_median'],trial.model,'pitch_tool')@trial.mount
    trial.camera_correction=np.array(previous['T_base_camera_cm'])@np.linalg.inv(nominal)
    reads=iter([failed['before'],failed['after']])
    trial.read_state=lambda:next(reads)
    class ArchivedCamera:
        calls=0
        def capture(self,*args,**kwargs):
            self.calls+=1
            assert self.calls==1,'the valid archived image should work without recapture'
            assert not kwargs,'board shortage must not force exposure change'
            return failed['capture']
    camera=ArchivedCamera()
    tcp,state=trial.observe(camera)
    packet=trial.report['observations'][-1]
    decision=approach_decision(tcp,trial.axis,trial.profile)
    result=dict(source=str(a.source.resolve()),image=failed['capture']['image_path'],
                hardware_commands_sent=False,offline_archived_joint_reads=True,
                capture_count=camera.calls,camera_pose_source=packet['camera_pose_source'],
                axis_board_xy_cm=trial.axis.tolist(),tcp_board_cm=tcp.tolist(),decision=decision,
                cap_residual_cm=packet['visual']['selected']['radial_residual_cm'])
    if not decision['ready']:
        current=tcp_board(state['joint_median'],trial.model,trial.offset,trial.board)
        floor=float(tcp[2]-current[2])
        try:
            result['next_step_preview']=plan_to(current+decision['delta_board_cm'],state['joint_median'],
                     trial.model,trial.offset,trial.limits(state),trial.board,floor)
        except Exception as exc:result['planning_error']=str(exc)
    (a.output/'replay_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
