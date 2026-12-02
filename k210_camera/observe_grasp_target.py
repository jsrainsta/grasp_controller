"""Current-box observation using commissioned camera candidate; no arm writes."""
from medicine_match import name_matches
import argparse
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
from pathlib import Path
import uuid

import cv2
import numpy as np

from check_grasp_board import ROOT
from box_rim_geometry import overview_rim
from box_segmentation import coverage, image_detections, optional_image_masks, overview_mask, polygon_mask
from grasp_medicine import confirmed_target, medicine, target_ocr_lines
from box_rim_geometry import associated
from functools import lru_cache


@lru_cache(maxsize=3)
def tie_ocr_runner(target_id):
    from ocr_photo import OCRRunner
    return OCRRunner(target_id=target_id)


def choose_rim_by_text(candidates, lines, name):
    polygons=[row['polygon'] for row in lines
              if row.get('confidence',0)>=.8 and name_matches(row.get('text',''),name)]
    matched=[candidate for candidate in candidates
             if associated(candidate[1]['corners_pixel'],polygons)]
    return matched[0] if len(matched)==1 else None, len(polygons), len(matched)
from collect_grasp_reference import read_arm
from detect_box_outline import detect
from fit_grasp_handeye import robot_frame
from jpeg_integrity import check_jpeg
from sample_grasp_handeye import nominal_model
from vision_task import VisionTaskSession


def clipped_box_top(image, ocr):
    """Return observed frame intersections for a target-associated blue face.

    This only requests a better view; these points are not box corners and
    must never be used to authorize grasping from an incomplete outline.
    """
    identity = [np.asarray(row['polygon'], float) for row in ocr.get('lines', [])
                if name_matches(row.get('text',''), '阿昔洛韦乳膏') and row.get('confidence', 0) >= .8]
    if not identity:
        return None
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
                       np.array([84, 65, 45], np.uint8), np.array([135, 255, 255], np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for polygon in identity:
        center = polygon.mean(axis=0)
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if (area < 200 or y > 5 or not x - 20 <= center[0] <= x + width + 20
                    or not y - 20 <= center[1] <= y + height + 180):
                continue
            rows, columns = np.nonzero(labels[:6] == index)
            if len(columns) >= 8:
                return [[float(columns.min()), float(rows.min())],
                        [float(columns.max()), float(rows.min())]]
    return None


def select_detection(path, target):
    detections = image_detections(path)
    matches = [box for box in detections if box['class_id'] == target['class_id']]
    return {'target':target, 'boxes':detections, 'selected':matches[0] if len(matches)==1 else None,
            'status':'target_found' if len(matches)==1 else ('ambiguous' if matches else 'target_missing')}


def detection_face_filter(detection):
    bounds=np.asarray(detection['selected']['xyxy'],dtype=np.float32)
    lo,hi=bounds[:2],bounds[2:]
    rectangle=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]],dtype=np.float32)
    others=[row['xyxy'] for row in detection['boxes'] if row != detection['selected']]
    def accepts(corners):
        face=np.asarray(corners,dtype=np.float32)
        area=abs(cv2.contourArea(face))
        center=face.mean(0)
        if area<=0 or not np.all((center>=lo)&(center<=hi)):
            return False
        intersection,_=cv2.intersectConvexConvex(face,rectangle)
        if intersection<.65*area:
            return False
        for x1,y1,x2,y2 in others:
            other=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],dtype=np.float32)
            overlap,_=cv2.intersectConvexConvex(face,other)
            if overlap>=intersection:
                return False
        return True
    return accepts


def locate(im, ocr, joints, handeye, camera_override=None, *, image_path=None, detection=None, ocr_target=None):
    if detection is not None:
        def read_text():
            return tie_ocr_runner(detection['target']['id']).run(
                Path(image_path),ROOT/'ocr_results')['lines']
        return _locate(im, ocr, joints, handeye, camera_override, detection=detection,
                       read_tie_text=read_text if image_path else None)
    if ocr_target is not None:
        return _locate(im, ocr, joints, handeye, camera_override, ocr_target=ocr_target)
    result = _locate(im, ocr, joints, handeye, camera_override)
    if result['selected'] is not None or result['outline'].get('frame_edge'):
        return result
    masks = optional_image_masks(image_path)
    if masks:
        box = overview_mask(masks, im.shape[:2], ocr)
        if box is not None:
            assisted = _locate(im, ocr, joints, handeye, camera_override, box=box)
            if assisted['selected'] is not None:
                assisted['outline']['segmentation'] = {
                    'model':'expv4s', 'instances':len(masks), 'associated':True,
                    'role':'geometry_fallback',
                }
                return assisted
    return result


def _locate(im, ocr, joints, handeye, camera_override, *, box=None, detection=None,
            prefer_rim=False, read_tie_text=None, ocr_target=None):
    intrinsic = json.loads((ROOT/'camera_calibration_results'/'diagnostic_20261026_58dc9618'/'intrinsics_candidate.json').read_text(encoding='utf-8'))
    K,D = np.array(intrinsic['camera_matrix_px']),np.array(intrinsic['distortion_coefficients'])
    camera = robot_frame(joints,nominal_model(),'pitch_tool') @ np.array(handeye['T_mount_camera_cm'])
    if camera_override is not None:
        camera=np.array(camera_override,dtype=np.float64)
    board = np.array(handeye['T_base_board_cm'])
    normal = board[:3,2]
    target = detection['target'] if detection is not None else ocr_target
    dimensions = target['dimensions_cm'] if target else (10.5,3.4,2.5)
    length,width,height = dimensions
    surface = board[:3,3]-normal*height
    face_filter = None if detection is None else detection_face_filter(detection)
    name = target['name'] if target else '阿昔洛韦乳膏'
    if ocr_target is not None:
        ocr = {**ocr, 'lines': target_ocr_lines(ocr, ocr_target)}
    outline = detect(im,ocr,name,accept_face=face_filter)
    def inside_target(corners):
        return coverage(box, polygon_mask(box.shape, corners)) >= .85
    if box is not None:
        outline['candidates'] = [c for c in outline['candidates'] if inside_target(c['corners_pixel'])]
    if not outline['candidates'] or prefer_rim:
        diagnostics={}
        def resolve_tie(candidates):
            try:
                selected, lines, matches=choose_rim_by_text(candidates,read_tie_text(),name)
            except (ValueError,RuntimeError,OSError,ImportError) as error:
                diagnostics['ocr_error']=str(error)
                return None
            diagnostics.update(ocr_name_lines=lines,ocr_matching_candidates=matches)
            if selected is not None:
                diagnostics['resolved_by']='ocr_name_position'
            return selected
        identity=[row['polygon'] for row in ocr.get('lines',[])
                  if name_matches(row.get('text',''), name) and row.get('confidence',0)>=.8]
        fitted=overview_rim(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),K,D,
                            np.linalg.solve(camera,board),dimensions,identity,
                            accept_face=inside_target if box is not None else face_filter,
                            resolve_tie=resolve_tie if read_tie_text else None,diagnostics=diagnostics)
        if diagnostics:
            outline['rim_diagnostics']=diagnostics
        if fitted is None and diagnostics.get('reason')=='ambiguous_rim_candidates':
            count=len(diagnostics['candidates'])
            word='两个' if count==2 else f'{count} 个'
            outline['reason']=f'没能从{word}盒面候选里选定一个'
            scores='、'.join(f"{item['mean_edge_distance_px']:.3f}" for item in diagnostics['candidates'])
            outline['reason']+=f'，候选盒边平均误差为 {scores} 像素'
            if 'ocr_error' in diagnostics:
                outline['reason']+='，OCR 复核失败：'+diagnostics['ocr_error']
            elif 'ocr_matching_candidates' in diagnostics:
                outline['reason']+=f"，OCR 找到 {diagnostics['ocr_name_lines']} 条目标药名，完整落入 {diagnostics['ocr_matching_candidates']} 个候选"
        if fitted is not None:
            _,rim=fitted
            pixels=rim['corners_pixel']
            h,w=im.shape[:2]
            complete=bool(np.all(pixels[:,0]>=6) and np.all(pixels[:,0]<w-6)
                          and np.all(pixels[:,1]>=6) and np.all(pixels[:,1]<h-8)
                          and all(value is not None for value in rim['coverage']))
            candidate={'corners_pixel':pixels.tolist(),'center_pixel':pixels.mean(0).tolist(),
                       'edge_coverage':rim['coverage'],'mean_edge_distance_px':rim['mean_edge_distance_px'],
                       'image_geometry_supported':complete,'method':'metric_visible_rim_fit'}
            outline['metric_edge_fit']=candidate
            if complete:
                outline['candidates']=[candidate]
            elif pixels[:,1].min()<6:
                outline['frame_edge']='upper'
            elif pixels[:,1].max()>=h-8:
                outline['frame_edge']='lower'
    supported = []
    for candidate in outline['candidates']:
        pixel = np.array(candidate['corners_pixel'],np.float64)
        xy = cv2.undistortPoints(pixel.reshape(-1,1,2),K,D).reshape(-1,2)
        rays = (camera[:3,:3] @ np.column_stack((xy,np.ones(4))).T).T
        denominator = rays@normal
        if np.any(abs(denominator)<.05):
            continue
        distance = ((surface-camera[:3,3])@normal)/denominator
        if np.any(distance<=0):
            continue
        points = camera[:3,3]+rays*distance[:,None]
        edges = np.roll(points,-1,axis=0)-points
        lengths = np.linalg.norm(edges,axis=1)
        long = float((lengths[0]+lengths[2])/2)
        short = float((lengths[1]+lengths[3])/2)
        axis_long = edges[0]-edges[2]
        axis_long /= np.linalg.norm(axis_long)
        axis_short = edges[1]-edges[3]
        axis_short /= np.linalg.norm(axis_short)
        orthogonality = abs(float(axis_long@axis_short))
        dimensional_error = abs(long/length-1)+abs(short/width-1)
        row = {**candidate, 'top_corners_base_cm':points.tolist(),
            'top_center_base_cm':points.mean(0).tolist(),
            'geometric_center_base_cm':(points.mean(0)+normal*height/2).tolist(),
            'length_axis_base':axis_long.tolist(),'width_axis_base':axis_short.tolist(),
            'measured_length_cm':long,'measured_width_cm':short,
            'dimensional_error':dimensional_error,'orthogonality_error':orthogonality,
            'dimensions_independently_measured':candidate.get('method')!='metric_visible_rim_fit',
            'dimension_note':'Metric edge fit imposes the known size; its dimensional residual is not independent validation.' if candidate.get('method')=='metric_visible_rim_fit' else 'Ray-plane estimate; depends on plane and assumed height.',
            'geometry_supported':bool(abs(long/length-1)<=.18 and abs(short/width-1)<=.18 and orthogonality<.18)}
        supported.append(row)
    supported.sort(key=lambda row:row['dimensional_error']+row['orthogonality_error'])
    accepted = [r for r in supported if r['geometry_supported']]
    if ocr_target is not None:
        # Require all readings of the requested name to agree on one box.
        polygons = [row['polygon'] for row in ocr['lines']]
        accepted = [r for r in accepted if polygons and all(
            associated(np.asarray(r['corners_pixel'],np.float32), [polygon]) for polygon in polygons)]
        if len(accepted) != 1:
            outline['reason'] = 'OCR 药名无法唯一关联到通过几何验收的盒边'
            accepted = []
    if detection is not None and not accepted and outline['candidates'] and not prefer_rim and 'metric_edge_fit' not in outline:
        return _locate(im,ocr,joints,handeye,camera_override,detection=detection,prefer_rim=True,
                       read_tie_text=read_tie_text)
    if detection is not None and not accepted and 'rim_diagnostics' not in outline:
        if supported:
            outline['reason']=f'有 {len(supported)} 个候选，但尺寸或直角检查未通过'
        elif not outline.get('frame_edge'):
            outline['reason']='检测到目标药盒，但未拟合出有足够盒边支持的完整上表面'
    return {'outline':outline,'metric_candidates':supported,'selected':accepted[0] if accepted else None,
            'T_base_camera_cm':camera.tolist(),'table_down_normal_base':normal.tolist(),
            'assumed_box_dimensions_cm':list(dimensions),
            'for_motion':False,'grasp_tcp_validated':False}


def main(argv=None, camera=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm-url',default='http://127.0.0.1:18000/v1/arm')
    parser.add_argument('--port',default='COM5')
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--exposure-scale',type=float,choices=(.5,.75))
    parser.add_argument('--yolo',metavar='药名')
    args = parser.parse_args(argv)
    target=medicine(args.yolo) if args.yolo else None
    cal = json.loads(args.calibration.read_text(encoding='utf-8'))
    best = next(r for r in cal['candidates'] if r['mount_hypothesis']=='pitch_tool')
    if best['max_validation_position_cm']>.3 or best['max_validation_orientation_deg']>1:
        raise RuntimeError('相机候选的保留验证未通过本阶段门槛')
    from types import SimpleNamespace
    session_context = nullcontext(camera) if camera is not None else VisionTaskSession(
        args.port,target['id'] if target else 'med_003',
        images=ROOT/'vision_grasp_images'/datetime.now().strftime('%Y%m%d'),
        runner=SimpleNamespace(target=target) if target else None)
    with session_context as session:
        for attempt in range(2):
            before = read_arm(args.arm_url)
            if abs(before['joint_median']['2']-496)>3:
                raise RuntimeError('腕轴状态与本次安装标定基准不符')
            captured = session.capture('observe_'+uuid.uuid4().hex, **({'exposure_scale': args.exposure_scale} if args.exposure_scale is not None else {}))
            if captured['status']!='captured':
                raise RuntimeError(str(captured))
            after = read_arm(args.arm_url)
            path = Path(captured['image_path'])
            integrity = check_jpeg(path)
            if integrity['valid']:
                break
            print('照片解码检查未通过；最多重拍一次，不发送机械臂动作。',flush=True)
        else:
            raise RuntimeError('两次图像均未通过完整性检查')
        stable = (all(abs(before['joint_median'][j]-after['joint_median'][j])<=2 for j in before['joint_median'])
                  and all(v<=6 for r in (before,after) for v in r['joint_span'].values())
                  and all(v<=2 for r in (before,after) for v in r['joint_mad'].values()))
        if not stable:
            raise RuntimeError('本次图像前后关节反馈不稳定，未用于定位')
        ocr = {} if args.yolo else session.runner.run(path,ROOT/'ocr_results',known_box_focus=True)
    raw = path.read_bytes()
    im = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    report = {'type':'commissioning_box_observation','image':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
              'before':before,'after':after,'ocr':ocr,'calibration':str(args.calibration.resolve()),
              'jpeg_integrity':integrity,'arm_motion_commands_sent':False}
    if target:
        detection = select_detection(path,target)
        if detection['status'] == 'target_missing':
            print(f"YOLO 未检测到{target['name']}，尝试用同一张图做 OCR 和盒边拟合。",flush=True)
            ocr = tie_ocr_runner(target['id']).run(path,ROOT/'ocr_results')
            report.update(target=target, yolo_attempt=detection, ocr=ocr)
        else:
            report['detection'] = detection
    if confirmed_target(report):
        report['geometry'] = locate(im,ocr,before['joint_median'],best,image_path=None if args.yolo else path,
                                    detection=report.get('detection'),ocr_target=report.get('target'))
    else:
        report['geometry'] = None
    directory=ROOT/'vision_grasp_results'
    directory.mkdir(exist_ok=True)
    stem=path.stem+'_'+uuid.uuid4().hex[:8]+'_commissioning'
    out=directory/(stem+'.json')
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if report['geometry']:
        for row in report['geometry']['metric_candidates']:
            pts=np.rint(row['corners_pixel']).astype(np.int32)
            cv2.polylines(im,[pts],True,(0,255,0) if row['geometry_supported'] else (0,0,255),2)
    ok,encoded=cv2.imencode('.png',im)
    if ok:
        (directory/(stem+'.png')).write_bytes(encoded.tobytes())
    print('观察记录：',out)
    print('定位候选：',json.dumps(report.get('geometry',{}).get('selected') if report['geometry'] else None,ensure_ascii=False))
    if args.yolo and not confirmed_target(report):
        if 'yolo_attempt' in report:
            raise ValueError(f"YOLO 漏检，OCR 未确认指定药盒全名：{target['name']}")
        raise ValueError('首图未找到唯一指定药盒：'+report['detection']['status'])


if __name__=='__main__':
    main()
