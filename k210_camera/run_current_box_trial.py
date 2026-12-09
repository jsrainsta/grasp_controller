"""One entry point for the current-box commissioning workflow; no GPT calls.

PC currently owns the camera and dispatches the existing Pi HTTP executor.
This is not yet the final Pi-owned coordinator or a general bottle detector.
"""
import argparse,hashlib,json,os,re,time
from pathlib import Path
from datetime import datetime
from check_grasp_board import ROOT

def newest(pattern,start,predicate=lambda d:True):
    matches=[]
    for path in (ROOT/'vision_grasp_results').glob(pattern):
        if path.stat().st_mtime>=start:
            data=json.loads(path.read_text(encoding='utf-8'))
            if predicate(data):matches.append(path)
    if not matches:raise RuntimeError('本阶段没有生成对应的完成记录：'+pattern)
    return max(matches,key=lambda p:p.stat().st_mtime)

def approach_resume_reference(saved):
    if saved.get('gripper_close_sent') or any(c.get('task',{}).get('status')!='reached' for c in saved.get('commands',[])):
        raise ValueError('存在未知运动或已经闭爪，不能接续')
    valid=[p for p in saved['observations'] if p.get('visual')]
    if not valid:
        raise ValueError('没有已验收的近景观测')
    last=valid[-1]['after']
    expected=last['joint_median']
    if saved.get('commands'):
        task=saved['commands'][-1]['task']
        feedback=task.get('position_feedback') or {}
        last_image_at=last['pose']['data'].get('observed_at')
        last_move_at=feedback.get('observed_at') or task.get('updated_at')
        if last_image_at and last_move_at and datetime.fromisoformat(last_move_at)>datetime.fromisoformat(last_image_at):
            positions=feedback.get('joint_positions',{})
            if feedback.get('within_tolerance') is not True or not all(j in positions for j in expected):
                raise ValueError('最后一条已完成动作缺少可核对的关节反馈')
            return positions,'last_confirmed_move'
    return expected,'last_accepted_observation'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',required=True)
    p.add_argument('--camera-baudrate',type=int,default=921600)
    p.add_argument('--camera-boot-wait',type=float,default=5)
    p.add_argument('--yolo',metavar='药名')
    p.add_argument('--strength',type=int,metavar='闭合目标')
    p.add_argument('--vla',action='store_true',help='近景纠偏使用本机 SmolVLA')
    p.add_argument('--vla-raw',action='store_true',help='使用 VLA 原始位移，不做软件限幅')
    p.add_argument('--arm-url',default='http://127.0.0.1:18000/v1/arm')
    p.add_argument('--calibration',type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execute',action='store_true',help='允许本盒一次接近、按药盒配置闭合及试提')
    mode.add_argument('--preview',action='store_true',help='仅拍照、定位和预览抓取路径')
    mode.add_argument('--hover-only',action='store_true',help='执行预接近并拍摄悬停近图')
    p.add_argument('--saved-plane',action='store_true',help='复用 --calibration 中的台面，仅用于预览')
    p.add_argument('--close-only',action='store_true',help='闭爪反馈稳定后等待现场收臂')
    p.add_argument('--result',type=Path)
    p.add_argument('--stow-service',help=argparse.SUPPRESS)
    p.add_argument('--stow-run-id',help=argparse.SUPPRESS)
    p.add_argument('--motion-profile',type=Path)
    from pregrasp_options import add_pregrasp_options
    add_pregrasp_options(p)
    p.add_argument('--board-profile',type=Path,help='指定板配置，默认按初图自动识别')
    p.add_argument('--fallback-motion-profile',type=Path)
    resume=p.add_mutually_exclusive_group()
    resume.add_argument('--resume-hover',type=Path,help='只接续同场景已完成的预接近，不重发旧动作')
    resume.add_argument('--resume-approach',type=Path,help='只接续同场景、所有运动结果已确认的视觉阶段')
    a=p.parse_args()
    if a.vla_raw:a.vla=True
    if a.vla and not a.execute:
        p.error('--vla 需要 --execute')
    if a.strength is not None and not a.execute:
        p.error('--strength 需要 --execute')
    if a.saved_plane and not (a.preview or a.hover_only):
        p.error('--saved-plane 仅支持 --preview 或 --hover-only')
    if (a.preview or a.hover_only) and (a.resume_hover or a.resume_approach):
        p.error('路径预览需要从观察位拍摄新场景')
    verifier=None
    if a.stow_service is not None or a.stow_run_id is not None:
        if not (a.stow_service and a.stow_run_id and a.close_only and a.execute and a.result):
            p.error('自动收臂须配合到站任务、--execute、--close-only 和 --result')
        if re.fullmatch('[0-9a-f]{32}',a.stow_run_id) is None:
            p.error('自动收臂需要有效的抓取记录编号')
        from verify_stowed_grasp import StowedGraspVerifier
        verifier=StowedGraspVerifier({'auto_stow':{'unit':a.stow_service},
                                      'arm_url':a.arm_url,'results_dir':a.result.parent})
        verifier.service('is-active')
    from vision_task import VisionTaskSession
    images=ROOT/'vision_grasp_images'/datetime.now().strftime('%Y%m%d')
    from grasp_medicine import medicine
    from types import SimpleNamespace
    target=medicine(a.yolo) if a.yolo else None
    runner=SimpleNamespace(target=target) if target else None
    from box_segmentation import close_worker, preload_detector
    vla_policy=None
    try:
        if a.vla:
            from vla_near_policy import NearPolicy
            vla_policy=NearPolicy()
            vla_policy.start()
        if target and not (a.resume_hover or a.resume_approach):
            preload_detector()
        with VisionTaskSession(a.port,target['id'] if target else 'med_003',images=images,
                               baudrate=a.camera_baudrate,boot_wait=a.camera_boot_wait,runner=runner) as camera:
            if vla_policy is None:
                report=run_trial(a,camera)
            else:
                report=run_trial(a,camera,vla_policy=vla_policy)
            if verifier is not None:
                if report.get('closure_confirmed') is not True:
                    raise RuntimeError('闭爪反馈未通过')
                jaw_target=report.get('jaw_target')
                if type(jaw_target) is not int:
                    raise RuntimeError('抓取结果缺少本轮闭爪目标')
                print('复用本轮 K210 串口，复位后拍照验收。',flush=True)
                report['stow_verification']=verifier.verify(a.stow_run_id,camera,jaw_target)
                report.update(status='stowed_verified',grasp_confirmed=True)
                a.result.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    finally:
        try:
            if vla_policy is not None:
                vla_policy.close()
        finally:
            close_worker()


def run_trial(a,camera,*,vla_policy=None):
    from grasp_medicine import confirmed_target, medicine, observation_target
    from grasp_motion_profile import load_motion_profile
    from observe_grasp_target import main as observe
    from register_current_scene import BoardPoseAmbiguous,ObservationBoxEdgeUnclear,register
    from approach_grasp_candidate import main as approach,retract_for_observation
    from guarded_visual_approach import main as correct
    from verify_same_box_grasp import main as verify
    camera_stages={
        'observe_grasp_target.py':observe,
        'approach_grasp_candidate.py':approach,
        'guarded_visual_approach.py':correct,
        'verify_same_box_grasp.py':verify,
    }
    start=time.time();stages=[]
    out=a.result or ROOT/'vision_grasp_results'/('single_entry_trial_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    motion=load_motion_profile(a.motion_profile)
    target=medicine(a.yolo) if getattr(a,'yolo',None) else None
    identity_args=('--yolo',target['name']) if target else ()
    hover_only=getattr(a,'hover_only',False)
    motion_args=[] if a.motion_profile is None else ['--motion-profile',str(a.motion_profile.resolve())]
    tracked_sources=(*camera_stages,'run_current_box_trial.py','grasp_controller.py','register_current_scene.py','box_segmentation.py',
                     'check_grasp_board.py','board_marker_pose.py','detect_box_outline.py','fit_grasp_handeye.py',
                     'grasp_visual_observer.py','box_rim_geometry.py','tcp_pose_planner.py','grasp_approach_policy.py',
                     'grasp_medicine.py')
    report={'stages':stages,'grasp_confirmed':False,
        'trial_conditions':{'mode':'hover_only' if hover_only else ('execute' if a.execute else 'preview'),
            'camera_port':a.port,'camera_baudrate':a.camera_baudrate,
            'box_segmentation':'expv4s' if os.environ.get('GRASP_YOLO_PYTHON') else 'legacy',
            'first_frame_detector':'exp_v5_detect' if target else None,'target':target,
            'motion_profile':motion,'calibration_sha256':hashlib.sha256(a.calibration.read_bytes()).hexdigest(),
            'core_source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in tracked_sources}}}
    def save():
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def select_motion(path,selected,selection):
        nonlocal motion,motion_args
        motion=selected
        motion_args=['--motion-profile',path] if path else []
        report['selected_motion_profile']=path
        report['motion_profile_selection']=selection
        report['trial_conditions']['motion_profile']=motion
        save()
    def record_high_start(recovery):
        report['high_start']=recovery
        save()
    def run(script,*args,previous_registration=None):
        row={'script':script,'started_at':time.time()};stages.append(row)
        save()
        try:
            outcome=None
            if script=='register_current_scene.py':
                registered=register(Path(args[0]),motion=motion,saved_plane=getattr(a,"saved_plane",False),
                                    previous_registration=previous_registration,board_profile=a.board_profile)
                scene=json.loads(registered.read_text(encoding='utf-8'))
                report.update(registered_scene=str(registered),
                    nominal_scene_geometry=scene['scene_registration']['nominal_scene_geometry'],
                    board_pose_rmse_px=scene['scene_registration']['board_pnp_rmse_px'],
                    box_alignment_deg=scene['grasp_scope']['long_axis_to_radial_deg'])
            elif script=='approach_grasp_candidate.py':
                outcome=approach(list(map(str,args)),camera,on_plan=select_motion,on_high_start=record_high_start)
            elif script=='guarded_visual_approach.py' and vla_policy is not None:
                correct(list(map(str,args)),camera,vla_policy=vla_policy)
            else:
                camera_stages[script](list(map(str,args)),camera)
            row['returncode']=0
            return outcome
        except Exception as error:
            reason=f'{type(error).__name__}: {error}'
            row.update(returncode=1,error=reason)
            raise RuntimeError('本轮结束于'+script+'；原因：'+reason+'；保留现场状态，不自动恢复') from error
        finally:
            row['completed_at']=time.time()
            save()
    common=('--port',a.port,'--arm-url',a.arm_url)
    def check_resume_target(registered):
        saved_target=observation_target(json.loads(registered.read_text(encoding='utf-8')))
        if (saved_target and saved_target['id']) != (target and target['id']):
            raise ValueError('接续参数与原场景目标不一致')
    seed_args=[]
    if a.resume_approach:
        from collect_grasp_reference import read_arm
        from grasp_start_state import require_start_state
        seed=a.resume_approach.resolve();saved=json.loads(seed.read_text(encoding='utf-8'))
        if time.time()-seed.stat().st_mtime>3600:raise ValueError('视觉接续记录已过期')
        expected,reference_kind=approach_resume_reference(saved)
        registered=Path(saved['source']);hover=Path(saved['hover_handoff']['report'])
        check_resume_target(registered)
        hover_profile=json.loads(hover.read_text(encoding='utf-8')).get('motion_profile')
        saved_profile=saved.get('motion_profile')
        if saved_profile and hover_profile and Path(saved_profile).resolve()!=Path(hover_profile).resolve():
            raise ValueError('视觉接近和悬停记录的运动配置不一致，不能接续')
        if saved_profile or hover_profile:
            path=str(Path(saved_profile or hover_profile).resolve())
            select_motion(path,load_motion_profile(path),{'mode':'resume'})
        actual=read_arm(a.arm_url);require_start_state(actual['joint_median'],motion=motion)
        if any(abs(actual['joint_median'][j]-expected[j])>5 for j in ('2','3','4','5','6')):
            raise ValueError('现场关节反馈已偏离最后确认的位置，不能接续')
        report['approach_resume_reference']=reference_kind
        seed_args=['--seed-approach',str(seed)]
    elif a.resume_hover:
        from collect_grasp_reference import read_arm
        from grasp_start_state import require_start_state
        hover=a.resume_hover.resolve();saved=json.loads(hover.read_text(encoding='utf-8'))
        if not saved.get('hover_motion_completed'):raise ValueError('不能从未完成的预接近接续')
        if time.time()-hover.stat().st_mtime>3600:raise ValueError('悬停记录已超过本次现场接续时限，需要新场景准备')
        registered=Path(saved['source'])
        check_resume_target(registered)
        if saved.get('motion_profile'):
            path=str(Path(saved['motion_profile']).resolve())
            select_motion(path,load_motion_profile(path),{'mode':'resume'})
        actual=read_arm(a.arm_url);require_start_state(actual['joint_median'],motion=motion)
        expected=saved['captures'][-1]['after']['joint_median']
        if any(abs(actual['joint_median'][j]-expected[j])>5 for j in ('2','3','4','5','6')):
            raise ValueError('现场姿态已离开悬停点，不执行接续动作')
    else:
        run('observe_grasp_target.py',*common,'--calibration',a.calibration,*identity_args)
        # Register today's board before requiring a world-space box fit.
        observation=newest('*_commissioning.json',start,confirmed_target)
        report['initial_observation']=str(observation)
        while True:
            try:
                run('register_current_scene.py',observation)
                break
            except RuntimeError as error:
                cause=error.__cause__
                if isinstance(cause,BoardPoseAmbiguous) and 'registration_retry_observation' not in report:
                    print('初图板位姿有歧义，原地补拍一次。',flush=True)
                    record_key='registration_retry_observation'
                elif (isinstance(cause,ObservationBoxEdgeUnclear) and (a.execute or hover_only)
                      and 'observation_retract' not in report):
                    tcp_profile=ROOT/'calibration_boards/grasp_tcp_hover_candidate_20261105.json'
                    recovery={'source_observation':str(observation),'reason':str(cause)}
                    report['observation_retract']=recovery
                    save()
                    edge='上沿疑似出框' if cause.upper_edge_pixels is not None else '下沿证据不足'
                    print(f'药盒{edge}，检查观察位调整路径。',flush=True)
                    try:
                        retract_for_observation(a.arm_url,json.loads(observation.read_text(encoding='utf-8')),
                            cause.board_pose,json.loads(tcp_profile.read_text(encoding='utf-8')),motion,recovery,save,
                            upper_edge_pixels=cause.upper_edge_pixels)
                    except Exception as retract_error:
                        recovery['error']=str(retract_error)
                        raise
                    finally:
                        save()
                    record_key='observation_after_retract'
                elif (isinstance(cause,ValueError) and str(cause).startswith('新场景中药盒边界拟合失败')
                      and 'registration_exposure_retry' not in report):
                    report['registration_exposure_retry']={'reason':str(cause),'requested_scale':.5}
                    save()
                    print('盒边拟合失败，保持机械臂静止，尝试半曝光补拍一次。',flush=True)
                    record_key='observation_after_exposure_retry'
                else:
                    raise
                retry_start=time.time()
                exposure_args=['--exposure-scale','0.5'] if record_key=='observation_after_exposure_retry' else []
                run('observe_grasp_target.py',*common,'--calibration',a.calibration,*identity_args,*exposure_args)
                observation=newest('*_commissioning.json',retry_start,confirmed_target)
                report[record_key]=str(observation)
                save()
        registered=observation.with_name(observation.stem+'_registered.json')
        execute_args=['--execute'] if a.execute or hover_only else []
        fallback_args=['--fallback-motion-profile',a.fallback_motion_profile] if a.fallback_motion_profile else []
        approach_args=(*common,'--tcp-profile',ROOT/'calibration_boards/grasp_tcp_hover_candidate_20261105.json',
                       *motion_args,*fallback_args,*execute_args)
        approach_args=(*approach_args,'--single-segment-pregrasp' if a.single_segment_pregrasp else '--multi-segment-pregrasp')
        high_args=[] if a.saved_plane else ['--high-start']
        high_start=run('approach_grasp_candidate.py',registered,*approach_args,*high_args)
        if high_start:
            report['high_start']=high_start
            save()
            if not execute_args:
                report.update(status='high_start_preview_passed',hardware_motion_sent=False)
                save()
                print('高台面起步预检通过。记录：',out,flush=True)
                return
            reread_start=time.time()
            run('observe_grasp_target.py',*common,'--calibration',a.calibration,*identity_args)
            observation=newest('*_commissioning.json',reread_start,confirmed_target)
            report['high_start']['observation_after_lift']=str(observation)
            run('register_current_scene.py',observation,previous_registration=registered)
            registered=observation.with_name(observation.stem+'_registered.json')
            run('approach_grasp_candidate.py',registered,*approach_args)
        if not a.execute and not hover_only:
            report.update(status='path_preview_passed',hardware_motion_sent=False)
            save()
            print('新场景路径预览通过。记录：',out,flush=True)
            return
        hover=newest('hover_*.json',start,lambda d:Path(d.get('source','')).resolve()==registered.resolve() and d.get('hover_motion_completed'))
        if hover_only:
            report.update(status='hover_observation_captured',hover_report=str(hover))
            save()
            print('悬停近图已保存，机械臂保持在悬停位。记录：',hover,flush=True)
            return
    vla_args=('--vla',) if getattr(a,'vla',False) else ()
    if getattr(a,'vla_raw',False):vla_args=('--vla','--vla-raw')
    run('guarded_visual_approach.py',*common,'--observation',registered,'--hover-report',hover,*seed_args,*motion_args,*vla_args,'--execute')
    approach_report=newest('visual_approach_*.json',start,lambda d:Path(d.get('source','')).resolve()==registered.resolve() and d.get('completed'))
    close_args=['--close-only'] if a.close_only else []
    if getattr(a,'strength',None) is not None:
        close_args.extend(['--strength',str(a.strength)])
    run('verify_same_box_grasp.py',approach_report,*common,'--execute',*close_args)
    trial=newest('grasp_trial_*.json',start,lambda d:Path(d.get('source','')).resolve()==approach_report.resolve())
    result=json.loads(trial.read_text(encoding='utf-8'))
    report.update(verification=str(trial),grasp_confirmed=result.get('grasp_confirmed',False))
    if 'jaw_target' in result:
        report['jaw_target']=result['jaw_target']
    if a.close_only and result.get('closure_confirmed') is True:
        report.update(status='awaiting_stow_confirmation',closure_confirmed=True)
    save()
    print('整轮记录：',out)
    return report

if __name__=='__main__':main()
