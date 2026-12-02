"""Inspect bottle cap fitting on held-out dataset labels; NO arm/camera connection.

Uses labelled ROIs, not YOLO inference. Phone images do not validate K210 metric geometry.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from bottle_geometry import cap_candidates, BottleError


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label in sorted((a.dataset/'labels/test').glob('*.txt')):
        boxes=[list(map(float,line.split())) for line in label.read_text().splitlines() if line.startswith('3 ')]
        if not boxes:continue
        path=a.dataset/'images/test'/label.with_suffix('.jpg').name
        image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        h,w=image.shape[:2];overlay=image.copy()
        for box in boxes:
            _,x,y,bw,bh=box
            bounds=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]
            row=dict(image=str(path.resolve()),roi_source='dataset_annotation_not_model_prediction',bounds_px=bounds,
                     metric_position_verified=False,hardware_commands_sent=False)
            try:
                candidates=cap_candidates(image,bounds)
                row.update(status='cap_candidates_found',candidate_count=len(candidates),selected=candidates[0],
                           alternatives=candidates[1:4])
                # Draw best observed contour green; do not draw invented hidden arcs.
                for index,c in enumerate(candidates[:3]):
                    points=np.rint(c['points_px']).astype(np.int32)
                    cv2.polylines(overlay,[points],True,(0,255,0) if index==0 else (0,160,255),1)
                c=candidates[0];center=tuple(np.rint(c['center_px']).astype(int))
                cv2.drawMarker(overlay,center,(0,0,255),cv2.MARKER_CROSS,12,1)
            except BottleError as exc:row.update(status='failed',error=exc.as_dict())
            rows.append(row)
        cv2.imwrite(str(a.output/(path.stem+'_cap.jpg')),overlay)
    summary=dict(test_images=len(rows),cap_candidates_found=sum(r['status']=='cap_candidates_found' for r in rows),
                 caveat='ROI from labels; no YOLO inference, no metric pose or physical success claim',records=rows)
    (a.output/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=False))


if __name__=='__main__':main()
