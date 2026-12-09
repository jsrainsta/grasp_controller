"""Compare original search and failure-only retry on archived images; no motion."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'k210_camera'))
from grasp_visual_observer import GraspVisualObserver,inverse
from box_rim_geometry import RimEvidence,refine_grounded_rim,refine_grounded_rim_from_previous


def main():
    directory=ROOT/'k210_camera/vision_grasp_results'
    reports=sorted(directory.glob('visual_approach_*.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:12]
    target=directory/'visual_approach_20261209_160416_67be2b.json'
    if target not in reports:reports.append(target)
    rows=[]
    for path in reports:
        record=json.loads(path.read_text(encoding='utf-8'))
        if not record.get('source') or not record.get('tcp_profile'):continue
        observer=GraspVisualObserver(record['source'],record['tcp_profile'])
        prior_world=observer.template
        for packet in record.get('observations',[]):
            visual=packet.get('visual')
            image=Path(packet['capture']['image_path'])
            if visual and visual.get('object_pose_basis')!='known_stationary_support_plane':continue
            if not image.is_file():continue
            gray=cv2.imdecode(np.frombuffer(image.read_bytes(),np.uint8),0)
            if visual:
                camera=np.array(visual['T_base_camera'])
            elif 'visual_error' in packet and path==target:
                camera,_,_=observer.estimate_camera(gray,image,packet['after']['joint_median'])
            else:continue
            evidence=RimEvidence(gray,observer.K,observer.D,observer.corner_local)
            nominal=inverse(camera)@observer.template
            prior=inverse(camera)@prior_world
            kwargs={'allow_cropped':True,'prior_pose':prior}
            original=refine_grounded_rim(evidence,nominal,**kwargs)
            revised=refine_grounded_rim_from_previous(evidence,nominal,**kwargs)
            unchanged=(original is not None and revised is not None
                       and np.array_equal(original[0],revised[0])
                       and original[1]['mean_edge_distance_px']==revised[1]['mean_edge_distance_px'])
            row=dict(report=path.name,image=image.name,archived_success=visual is not None,
                     original_pass=original is not None,revised_pass=revised is not None,
                     original_success_unchanged=unchanged,
                     search_seed=revised[1].get('search_seed') if revised else None)
            rows.append(row)
            # Use archived accepted state for both algorithms; no feedback from a synthetic success.
            if visual:
                observer.last_camera=camera
                observer.last_object=np.array(visual['T_camera_object'])
                prior_world=camera@observer.last_object
    summary=dict(images=len(rows),original_pass=sum(r['original_pass'] for r in rows),
                 revised_pass=sum(r['revised_pass'] for r in rows),
                 changed_original_success=sum(r['original_pass'] and not r['original_success_unchanged'] for r in rows))
    result={'summary':summary,'images':rows}
    (Path(__file__).parent/'near_rim_search_regression.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary))
    for r in rows:
        if r['report']==target.name:print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':main()
