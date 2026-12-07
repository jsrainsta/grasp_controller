"""Opt-in upright bottle trial: detection, cap fit, hover, visual approach, close, lift.

Preview never sends motion; this experiment does not authorize automatic travel.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import uuid
import cv2
import numpy as np
from bottle_geometry import BottleError, cap_candidates, locate_bottle
from bottle_grasp_policy import approach_decision, plan_hover, plan_to, tcp_board
from check_grasp_board import ROOT, inspect, make_board
from collect_grasp_reference import read_arm
from fit_grasp_handeye import robot_frame
from jpeg_integrity import check_jpeg
from sample_grasp_handeye import nominal_model, call
from vision_task import VisionTaskSession


def write_report(path, report):
    """Replace a complete snapshot; retry file I/O only, never robot commands."""
    path=Path(path).resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(report,ensure_ascii=False,indent=2)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        for attempt in range(3):
            try:
                temp.write_text(payload,encoding='utf-8')
                os.replace(temp,path)
                return
            except OSError:
                if attempt==2:raise
                time.sleep(.1*(attempt+1))
    finally:
        try:temp.unlink(missing_ok=True)
        except OSError:pass


def terminal_summary(report, path):
    error=report.get('error') or {}
    return {'status':report['status'],'stage':error.get('stage',report.get('phase')),
            'error_code':error.get('code'),'reason':str(error.get('message','')).split('；详情=')[0],
            'closure_confirmed':report.get('closure_confirmed',False),
            'lift_completed':report.get('lift_completed',False),'report':str(path)}


def load_profile(path=None):
    path = Path(path or ROOT/'bottle_omeprazole.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    data['model'] = str((path.parent/data['model']).resolve())
    if not (0 < data['grasp_height_range_cm'][0] <= data['grasp_height_target_cm']
            <= data['grasp_height_range_cm'][1] <= data['body_height_cm'] < data['height_cm']):
        raise BottleError('配置','invalid_height','瓶身、总高与允许抓高的关系不正确',profile=data)
    return data


class Detector:
    def __init__(self, profile):
        if not Path(profile['model']).is_file():
            raise BottleError('YOLO加载','model_missing','找不到药瓶检测权重',model=profile['model'])
        self.model_path=profile['model']
        self.class_id=profile['class_id']

    def detect(self,image):
        from box_segmentation import image_detections
        try: rows=image_detections(image,model_path=self.model_path)
        except Exception as exc:
            raise BottleError('YOLO识别','detector_unavailable',
                              '新模型推理失败；检查GRASP_YOLO_PYTHON所指解释器的torch和ultralytics',
                              model=self.model_path,cause=str(exc)) from exc
        return [row for row in rows if row['class_id']==self.class_id]


def select_detection(rows, predicted_pixel=None):
    if not rows:
        raise BottleError('YOLO识别','target_missing','本张照片没有检测到奥美拉唑药瓶；原地补拍，不发送运动')
    if predicted_pixel is None:
        return max(rows,key=lambda r:r['confidence'])
    point=np.asarray(predicted_pixel)
    def score(r):
        box=np.asarray(r['xyxy']); inside=np.all(point>=box[:2]) and np.all(point<=box[2:])
        distance=np.linalg.norm((box[:2]+box[2:])/2-point)
        return (not inside, distance, -r['confidence'])
    return min(rows,key=score)


def board_pose(image_path,K,D,profile_path=None):
    from board_marker_pose import marker_plane_candidates_with_contrast
    from register_current_scene import robust_board_pose_candidates
    record=inspect(Path(image_path),profile_path)
    board=make_board(record['profile'])
    image=cv2.imdecode(np.frombuffer(Path(image_path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    detector=cv2.aruco.ArucoDetector(board.getDictionary(),cv2.aruco.DetectorParameters())
    poses,meta=marker_plane_candidates_with_contrast(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),K,D,board,detector,
                                                   allow_three=True,allow_isolated_outlier=True,
                                                   allow_wide_inlier_support=True)
    if not poses:
        try: poses,meta2=robust_board_pose_candidates(record,K,D); meta['corners_fallback']=meta2
        except (ValueError,cv2.error) as exc: meta['corners_error']=str(exc)
    if not poses:
        raise BottleError('标定板定位','board_pose_missing','无法建立本次支撑面；检查板配置及可见标记',diagnostic=meta)
    return poses[0][0], record['profile'], meta


class BottleTrial:
    def __init__(self,args,profile,detector=None):
        self.args,self.profile,self.detector=args,profile,detector
        self.model=nominal_model()
        intrinsic=json.loads((ROOT/'camera_calibration_results/diagnostic_20261026_58dc9618/intrinsics_candidate.json').read_text(encoding='utf-8'))
        self.K,self.D=np.array(intrinsic['camera_matrix_px']),np.array(intrinsic['distortion_coefficients'])
        cal=json.loads(args.calibration.read_text(encoding='utf-8'))
        self.mount=np.asarray(next(r for r in cal['candidates'] if r['mount_hypothesis']=='pitch_tool')['T_mount_camera_cm'])
        tcp=json.loads((ROOT/'calibration_boards/grasp_tcp_hover_candidate_20261105.json').read_text(encoding='utf-8'))
        self.offset=np.asarray(tcp['offset_tool_cm'])
        self.board=None;self.board_profile=args.board_profile;self.axis=None;self.camera_correction=np.eye(4)
        self.report=dict(type='bottle_grasp_trial',status='starting',grasp_confirmed=False,
                         closure_confirmed=False,lift_completed=False,travel_allowed=False,
                         profile=profile,observations=[],commands=[],phase='startup',
                         started_at=datetime.now(timezone.utc).isoformat(),
                         physical_contact_accuracy_validated=False)

    def save(self):
        write_report(self.args.result,self.report)

    def read_state(self):
        try: return read_arm(self.args.arm_url)
        except Exception as exc:
            raise BottleError('关节回读','arm_read_failed','无法取得新的空闲关节反馈，未继续下发动作',
                              phase=self.report['phase'],arm_url=self.args.arm_url,cause=str(exc)) from exc

    def observe(self,camera):
        errors=[]
        lower_exposure=False
        for attempt in range(2):
            packet={}; self.report['observations'].append(packet)
            try:
                before=self.read_state()
                c=camera.capture('bottle_'+uuid.uuid4().hex,**({'exposure_scale':.5} if lower_exposure else {}))
                packet.update(capture=c,before=before);self.save()
                if c.get('status')!='captured':
                    raise BottleError('拍照','capture_failed','相机未返回本次照片',capture=c)
                path=Path(c['image_path']);integrity=check_jpeg(path);packet['integrity']=integrity
                if not integrity['valid']:
                    raise BottleError('JPEG校验','invalid_jpeg','照片解码失败，将原地补拍',diagnostic=integrity)
                after=self.read_state();packet['after']=after
                if max(abs(before['joint_median'][k]-after['joint_median'][k]) for k in ('3','4','5','6'))>10:
                    raise BottleError('观测','arm_changed_during_photo','拍照前后关节变化较大，本图不用于运动',
                                      before=before['joint_median'],after=after['joint_median'])
                image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                nominal_camera=robot_frame(after['joint_median'],self.model,'pitch_tool')@self.mount
                if self.board is None:
                    cb,profile,meta=board_pose(path,self.K,self.D,self.board_profile)
                    self.board=nominal_camera@cb
                    self.board_profile=path.parent/('bottle_board_'+uuid.uuid4().hex+'.json')
                    self.board_profile.write_text(json.dumps(profile),encoding='utf-8')
                    source='initial_board';camera_pose=nominal_camera;packet['board_diagnostic']=meta
                else:
                    try:
                        cb,_,meta=board_pose(path,self.K,self.D,self.board_profile)
                        camera_pose=self.board@np.linalg.inv(cb)
                        self.camera_correction=camera_pose@np.linalg.inv(nominal_camera)
                        packet['board_diagnostic']=meta;source='visible_board'
                    except (ValueError,BottleError,cv2.error) as exc:
                        source='last_board_and_joint_prediction';packet['board_warning']=str(exc)
                        camera_pose=self.camera_correction@nominal_camera
                        print('近图标定板不完整，沿用本轮支撑面与新关节反馈，继续拟合当前瓶盖。',flush=True)
                board_camera=np.linalg.inv(self.board)@camera_pose
                predicted=None
                if self.axis is not None:
                    point=np.r_[self.axis,-self.profile['height_cm'],1.]
                    camera_point=np.linalg.inv(board_camera)@point
                    predicted=cv2.projectPoints(np.ascontiguousarray(camera_point[:3].reshape(1,3)),np.zeros(3),np.zeros(3),self.K,self.D)[0].reshape(2)
                rows=self.detector.detect(path)
                if not rows and self.axis is not None:
                    # Retain the original identity and use fresh contours in a
                    # projected cylinder ROI when the close-view detector misses.
                    theta=np.linspace(0,2*np.pi,32)
                    ring=np.column_stack((self.axis[0]+self.profile['body_diameter_cm']/2*np.cos(theta),
                                          self.axis[1]+self.profile['body_diameter_cm']/2*np.sin(theta)))
                    points=np.vstack([np.c_[ring,np.full(len(ring),z),np.ones(len(ring))]
                                      for z in (0.,-self.profile['height_cm'])])
                    cam_points=np.ascontiguousarray((points@np.linalg.inv(board_camera).T)[:,:3])
                    if np.any(cam_points[:,2]<=0):
                        raise BottleError('近景关联','target_behind_camera','原目标的预测位置已在相机后方')
                    pixels=cv2.projectPoints(cam_points,np.zeros(3),np.zeros(3),self.K,self.D)[0].reshape(-1,2)
                    target=dict(class_id=self.profile['class_id'],confidence=None,
                                xyxy=[*pixels.min(0).tolist(),*pixels.max(0).tolist()],
                                association='previous_identity_projected_roi_not_new_detection')
                else:target=select_detection(rows,predicted)
                visual=locate_bottle(image,target['xyxy'],self.K,self.D,board_camera,self.profile,self.axis)
                if visual['selected']['radial_residual_cm']>self.profile['xy_tolerance_cm']:
                    raise BottleError('瓶盖拟合','cap_size_inconsistent','轮廓与32mm瓶盖模型不一致，位置误差已大于允许的XY误差',
                                      residual_cm=visual['selected']['radial_residual_cm'])
                self.axis=np.asarray(visual['selected']['axis_board_xy_cm'])
                tcp=(np.linalg.inv(self.board)@camera_pose@np.linalg.inv(self.mount)@np.r_[self.offset,1.])[:3]
                packet.update(visual=visual,target=target,camera_pose_source=source,tcp_board_cm=tcp.tolist(),
                              T_base_board_cm=self.board.tolist(),T_base_camera_cm=camera_pose.tolist())
                self.save();return tcp,after
            except (BottleError,ValueError,cv2.error) as exc:
                packet['error']=str(exc);errors.append(str(exc));self.save()
                if isinstance(exc,BottleError) and exc.code in ('no_cap_contour','cap_size_inconsistent','no_metric_cap'):
                    lower_exposure=True
                print('药瓶观测未成功，原地补拍：',getattr(exc,'reason',str(exc).split('；详情=')[0]),flush=True)
        reasons=[]
        for packet in self.report['observations'][-2:]:
            capture_error=(packet.get('capture',{}).get('error') or {})
            text=capture_error.get('message') or packet.get('error','未知原因')
            if 'JPEG' in text: text='照片JPEG损坏，不能用于定位'
            elif isinstance(text,str): text=text.split('；详情=')[0].split('\n')[0]
            reasons.append(text)
        raise BottleError('近景观测','observation_retries_exhausted',
                          '原地补拍仍失败：'+'；'.join(f'第{i+1}次：{r}' for i,r in enumerate(reasons)),attempts=errors)

    def move(self,targets,purpose,*,smooth_duration_ms=0):
        self.report['phase']=purpose
        entry=dict(purpose=purpose,request=dict(request_id='bottle_'+uuid.uuid4().hex,
                    targets=[dict(id=int(k),position=int(v)) for k,v in targets.items()],duration_ms=20))
        if purpose=='闭爪' and set(targets)=={'1'}:
            entry['request']['position_tolerance']=self.profile['close_position_tolerance']
        if smooth_duration_ms:
            entry['request']['smooth_duration_ms']=smooth_duration_ms
        self.report['commands'].append(entry);self.save()
        # There is no automatic POST retry: a lost response is an unknown action.
        try:
            reply=call(self.args.arm_url,'move',entry['request']);task=reply['task'];entry['task']=task;self.save()
            deadline=time.monotonic()+25
            while task['status'] in ('sent','running') and time.monotonic()<deadline:
                time.sleep(.25);task=call(self.args.arm_url,'tasks/'+task['task_id']);entry['task']=task;self.save()
            if task['status']!='reached':
                raise BottleError('运动反馈','motion_not_confirmed',
                                  '本次动作未确认到位，保留现场，不重复下发',purpose=purpose,task=task)
        except BottleError: raise
        except Exception as exc:
            raise BottleError('机械臂通信','motion_result_unknown','请求或反馈读取失败，不能确认此前运动结果',
                              purpose=purpose,request=entry['request'],cause=str(exc)) from exc

    def limits(self,state):
        return {r['id']:(r['min'],r['max']) for r in state['status']['data']['servo_limits']}

    def settled_closure(self):
        """Fresh serial bursts only; widening closure acceptance never rescues lost communication."""
        deadline=time.monotonic()+self.profile['close_stability_wait_s']
        reads=[]
        while True:
            state=self.read_state();reads.append(state)
            self.report['closure_settle_reads']=reads;self.save()
            actual=state['joint_median']['1'];span=state['joint_span']['1']
            if (abs(actual-self.profile['close_target'])<=self.profile['close_position_tolerance']
                    and span<=self.profile['close_stability_tolerance']):
                self.report['closure_acceptance']=dict(target=self.profile['close_target'],actual=actual,
                    position_tolerance=self.profile['close_position_tolerance'],span=span,
                    note='药瓶专用接触到位容差；位置稳定不代表已经独立确认持物')
                print(f"药瓶闭爪完成：目标{self.profile['close_target']}，实读{actual}，允许偏差±{self.profile['close_position_tolerance']}；继续提取。",flush=True)
                return state
            if time.monotonic()>=deadline:
                raise BottleError('闭爪稳定确认','closure_not_settled','闭爪后反馈仍不稳定或超出本次放宽范围，未继续提取',
                                  actual=actual,target=self.profile['close_target'],span=span,
                                  tolerance=self.profile['close_position_tolerance'])
            time.sleep(.25)

    def execute_path(self,path,purpose,*,single_segment=False):
        if single_segment:
            self.move({k:path['end_joints'][k] for k in ('3','4','5','6')},purpose,smooth_duration_ms=3000)
        else:
            for segment in path['segments']: self.move(segment,purpose)

    def execute_preapproach(self,tcp,hover):
        single=getattr(self.args,'single_segment_pregrasp',True)
        self.report['single_segment_pregrasp']=single
        initial_xy=tcp[:2].copy();height=hover['hover_height_cm']
        if single:
            state=self.read_state()
            if not state['status']['data']['capabilities'].get('host_smooth_move_supported'):
                raise BottleError('预接近','smooth_service_required','树莓派 HTTP 服务尚不支持平滑预接近，请更新服务后重试')
            current=tcp_board(state['joint_median'],self.model,self.offset,self.board)
            try:
                path=plan_to([*self.axis,-height],state['joint_median'],self.model,self.offset,
                             self.limits(state),self.board,min(-current[2],0.),
                             preferred_pitch=hover['approach_paths'][-1]['pitch_deg'])
            except BottleError as error:
                self.report['direct_preapproach_fallback']=error.as_dict();self.save()
                print('药瓶直达悬停路径不通过，沿用原来的先升高、后预接近路线；每次移动均平滑执行。',flush=True)
            else:
                self.report['direct_preapproach_plan']=path;self.save()
                print('药瓶单段平滑预接近：直接前往最终悬停位。',flush=True)
                self.execute_path(path,'预接近',single_segment=True)
                return
        # Keep the original elevation route as an explicit mode and a fallback.
        for index,(point,purpose) in enumerate((([*initial_xy,-height],'原位升到悬停高度'),([*self.axis,-height],'预接近'))):
            state=self.read_state()
            current=tcp_board(state['joint_median'],self.model,self.offset,self.board)
            floor=min(-current[2],0.) if purpose.startswith('原位') else self.profile['height_cm']
            path=plan_to(point,state['joint_median'],self.model,self.offset,self.limits(state),self.board,floor,
                         preferred_pitch=hover['approach_paths'][index]['pitch_deg'])
            self.execute_path(path,purpose,single_segment=single)

    def run(self,camera):
        tcp,state=self.observe(camera);limits=self.limits(state)
        self.report['phase']='preapproach_planning';self.save()
        hover=plan_hover(self.axis,state['joint_median'],self.model,self.offset,limits,self.board,self.profile)
        self.report['hover_plan']=hover;self.save()
        if self.args.preview:
            self.report['status']='path_preview_passed';return
        self.move({'1':self.profile['open_target']},'预张开')
        self.execute_preapproach(tcp,hover)
        for i in range(self.profile['maximum_corrections']+1):
            tcp,state=self.observe(camera)
            decision=approach_decision(tcp,self.axis,self.profile)
            self.report.setdefault('decisions',[]).append(decision);self.save()
            print(f"药瓶近景步{i}：高度{-tcp[2]:.2f}cm，XY误差{decision['error_xy_cm']}cm，允许抓高1～3cm",flush=True)
            if decision['ready']: break
            if i==self.profile['maximum_corrections']:
                raise BottleError('近景纠偏','correction_budget','已用完本轮纠偏次数，仍未进入允许抓取区域',
                                  last_decision=decision,budget=self.profile['maximum_corrections'])
            # Convert visually measured error into a model-space delta, avoiding nominal/visual origin mismatch.
            current=tcp_board(state['joint_median'],self.model,self.offset,self.board)
            point=current+np.asarray(decision['delta_board_cm'])
            # Same plane clearance, expressed in nominal planner coordinates.
            # Do not reject a valid measured height because model/vision origins differ.
            floor=float(tcp[2]-current[2])
            planned_scale=1.
            try: path=plan_to(point,state['joint_median'],self.model,self.offset,self.limits(state),self.board,floor)
            except BottleError as exc:
                attempts=[exc.as_dict()];path=None
                for scale in (.5,.25):
                    try:
                        path=plan_to(current+np.asarray(decision['delta_board_cm'])*scale,
                                     state['joint_median'],self.model,self.offset,self.limits(state),self.board,floor)
                        planned_scale=scale
                        break
                    except BottleError as retry: attempts.append(retry.as_dict())
                if path is None:
                    raise BottleError('近景纠偏','near_path_unavailable','当前误差完整步、半步及四分之一步均无路径',
                                      decision=decision,attempts=attempts)
            decision['planned_step_scale']=planned_scale
            decision['planned_delta_board_cm']=(np.asarray(decision['delta_board_cm'])*planned_scale).tolist()
            self.save()
            print(f"近景本步：请求下降{max(0.,decision['delta_board_cm'][2]):.2f}cm，路径采用{planned_scale:g}倍步长，计划下降{max(0.,decision['planned_delta_board_cm'][2]):.2f}cm",flush=True)
            self.execute_path(path,'近景纠偏')
        self.move({'1':self.profile['close_target']},'闭爪')
        state=self.settled_closure()
        self.report.update(closure_confirmed=True,status='closure_completed');self.save()
        self.report['postclosure_feedback']=state
        self.report['jaw_note']='未使用药盒持物区间；闭爪到位不等同于已确认夹住药瓶'
        current=tcp_board(state['joint_median'],self.model,self.offset,self.board)
        goal=current+np.array([0.,0.,-self.profile['lift_cm']])
        path=plan_to(goal,state['joint_median'],self.model,self.offset,self.limits(state),self.board,0.)
        self.execute_path(path,'提取')
        after=self.read_state()
        actual=tcp_board(after['joint_median'],self.model,self.offset,self.board)
        self.report.update(status='bottle_trial_completed',lift_completed=True,
                           model_lift_cm=float(current[2]-actual[2]),postlift_feedback=after,
                           outcome_note='闭爪及提取动作完成；实际夹到由现场确认，统计时夹到即成功。未自动返航。')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm-url',default='http://127.0.0.1:18000/v1/arm')
    p.add_argument('--port',required=True);p.add_argument('--camera-baudrate',type=int,default=921600)
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--result',type=Path,required=True)
    p.add_argument('--board-profile',type=Path);p.add_argument('--bottle-profile',type=Path)
    p.add_argument('--strength',type=int)
    from pregrasp_options import add_pregrasp_options
    add_pregrasp_options(p)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',action='store_true');mode.add_argument('--execute',action='store_true')
    a=p.parse_args(argv);profile=load_profile(a.bottle_profile)
    if a.strength is not None: profile['close_target']=a.strength
    trial=BottleTrial(a,profile);code=0
    try:
        trial.detector=Detector(profile)
        with VisionTaskSession(a.port,profile['id'],images=ROOT/'vision_grasp_images'/datetime.now().strftime('%Y%m%d'),
                               baudrate=a.camera_baudrate,boot_wait=15,runner=SimpleNamespace(target=profile)) as camera:
            trial.run(camera)
    except BaseException as exc:
        trial.report.update(status='failed',error=exc.as_dict() if isinstance(exc,BottleError) else
                            dict(stage=trial.report['phase'],code=type(exc).__name__,message=str(exc)),
                            exception_traceback=traceback.format_exc(),
                            recovery='保留现场，不自动重发运动、松爪、复位或重连')
        print('药瓶流程失败：',getattr(exc,'reason',str(exc).split('；详情=')[0]),file=sys.stderr,flush=True);code=1
    finally:
        trial.report['completed_at']=datetime.now(timezone.utc).isoformat()
        try:trial.save()
        except OSError as exc:
            trial.report['status']='failed';code=1
            if not trial.report.get('error'):
                trial.report['error']=dict(stage='日志保存',code='report_write_failed',message=str(exc))
            print('完整报告保存失败：'+str(exc),file=sys.stderr,flush=True)
        print(json.dumps(terminal_summary(trial.report,a.result),ensure_ascii=False))
    return code


if __name__=='__main__': sys.exit(main())
