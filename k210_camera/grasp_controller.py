"""Arrival-triggered local coordinator. No GPT/API model dependency.

Runs on the host to which K210 is attached. On Pi, use the Pi-local arm URL.
Supported medicine profiles are defined in grasp_medicine. A process lock and
persistent event journal prevent concurrent execution or duplicate arrivals.
"""
import argparse,hashlib,importlib.util,json,os,subprocess,sys,time,uuid
from collections import deque
from pathlib import Path
from datetime import datetime,timezone
from grasp_start_state import start_state_error,OPEN_JAW_POSITION,WRIST_POSITION,WRIST_TOLERANCE
from grasp_motion_profile import load_motion_profile
from pregrasp_options import add_pregrasp_options,pregrasp_mode_argument
from grasp_medicine import ACYCLOVIR_ID, LEGACY_ACYCLOVIR_ID, medicine, medicine_by_id
from vla_versions import VERSIONS, BOARD_VERSIONS

ROOT=Path(__file__).resolve().parent

def now():return datetime.now(timezone.utc).isoformat()


def terminal_result(result):
    """The full event/pipeline remains in files; terminal shows an actionable summary."""
    summary={k:v for k,v in result.items() if k!='pipeline'}
    if result.get('pipeline'):
        pipeline=result['pipeline']
        summary['report']=pipeline.get('report_path',str(ROOT/'controller_results'/(result['run_id']+'_pipeline.json')))
    return summary

class ControllerLock:
    def __init__(self,path):self.path=Path(path);self.file=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open('a+b');self.file.seek(0)
        if self.path.stat().st_size==0:self.file.write(b'0');self.file.flush();self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.file.close();raise RuntimeError('已有总控实例在运行，拒绝并行抓取')
        return self
    def __exit__(self,*args):self.file.close()

def load_config(path):
    path=Path(path).resolve();c=json.loads(path.read_text(encoding='utf-8'))
    profile=c.get('object_profile',{})
    if (profile.get('id')!='med_003' or profile.get('dimensions_cm')!=[10.5,3.4,2.5]
            or profile.get('close_target')!=520):
        raise ValueError('object_profile 须保留旧版默认值 med_003、10.5×3.4×2.5cm 和 520；新药盒由抓取目录定义')
    for name in ('calibration','results_dir'):
        c[name]=str((path.parent/c[name]).resolve())
    if 'yolo_python' in c:
        if not isinstance(c['yolo_python'],str) or not c['yolo_python'].strip():
            raise ValueError('yolo_python 须为 YOLO 解释器路径')
        c['yolo_python']=str((path.parent/c['yolo_python']).resolve())
    if c.get('board_profile'):
        board_profile=(path.parent/c['board_profile']).resolve()
        if not board_profile.is_file():raise ValueError('找不到所选的标定板配置文件')
        c['board_profile']=str(board_profile)
    for name in ('motion_profile','fallback_motion_profile'):
        if c.get(name):
            c[name]=str((path.parent/c[name]).resolve())
            load_motion_profile(c[name])
    if not Path(c['calibration']).is_file():raise ValueError('缺少相机安装标定文件')
    if not isinstance(c.get('camera_port'),str) or not c['camera_port']:raise ValueError('未设置K210串口')
    baudrate=c.get('camera_baudrate',921600)
    if type(baudrate) is not int or not 0<baudrate<=5000000:
        raise ValueError('K210 串口波特率无效')
    c['camera_baudrate']=baudrate
    return c

def resolve_port(value):
    if value!='auto':return value
    from serial.tools import list_ports
    for attempt in range(3):
        found=[p.device for p in list_ports.comports()
               if 'CH340' in (p.description or '').upper() or p.vid==0x1a86]
        if found or attempt==2:
            break
        time.sleep(.4)
    if not found:
        raise ValueError('连续三次未发现 K210 串口，请检查摄像头 USB 连接和驱动')
    if len(found)>1:
        raise ValueError(f'发现多个 K210 候选串口 {found}，请在配置 camera_port 指定摄像头串口')
    return found[0]

def yolo_python(config, detecting):
    configured = config.get('yolo_python',sys.executable) if detecting else None
    return os.environ.get('GRASP_YOLO_PYTHON') or configured


def check_environment(config):
    modules=('numpy','cv2','serial','PIL','rapidocr','onnxruntime')
    missing=[m for m in modules if importlib.util.find_spec(m) is None]
    files=[ROOT/'run_current_box_trial.py',ROOT/'camera_calibration_results/diagnostic_20261026_58dc9618/intrinsics_candidate.json',
           ROOT/'calibration_boards/charuco_7x5_print96_v1.json',ROOT/'calibration_boards/charuco_12x8_14p4mm_v1.json',
           ROOT/'calibration_boards/grasp_tcp_hover_candidate_20261105.json',
           ROOT.parent/'arm_service_review/received_20261105/arm_service/kinematics.py',
           ROOT.parent/'arm_service_review/received_20261105/config.serial.integration.json']
    detecting=bool(config.get('yolo'))
    bottle=bool(detecting and medicine(config['yolo']).get('shape')=='upright_cylinder')
    detector_model='yolo/exp_v5.1_detect.pt' if bottle else ('yolo/exp_v5_detect.pt' if detecting else 'yolo/expv4s.pt')
    inference_python=yolo_python(config,detecting)
    files.append(ROOT/'box_segmentation.py')
    absent=[str(p) for p in files if not p.is_file()]
    missing_features=[]
    if 'cv2' not in missing:
        import cv2
        if not hasattr(cv2,'SIFT_create'):missing_features.append('cv2.SIFT_create')
        if not hasattr(cv2,'solvePnPRefineLM'):missing_features.append('cv2.solvePnPRefineLM')
        for attr in ('CharucoBoard','CharucoDetector','ArucoDetector'):
            if not hasattr(getattr(cv2,'aruco',None),attr):missing_features.append('cv2.aruco.'+attr)
    inference_error=None
    if inference_python:
        optional_files=(Path(inference_python),ROOT.parent/detector_model)
        optional_missing=[str(path) for path in optional_files if not path.is_file()]
        if optional_missing:
            inference_error='缺少 YOLO 文件：'+', '.join(optional_missing)
        else:
            try:
                probe_command=[inference_python,'-B','-X','utf8',str(ROOT/'box_segmentation.py'),'--self-check',
                               'detect' if detecting else 'segment']
                if bottle:probe_command.extend(['--model',str(ROOT.parent/detector_model)])
                probe=subprocess.run(probe_command,
                                     capture_output=True,encoding='utf-8',errors='replace',timeout=45)
                if probe.returncode:
                    inference_error=(probe.stderr.strip().splitlines() or ['YOLO 自检失败'])[-1]
            except (OSError,subprocess.TimeoutExpired) as error:
                inference_error=str(error)
    return {'type':'controller_environment_check','missing_modules':missing,'missing_files':absent,
            'missing_opencv_features':missing_features,'box_segmentation':'exp_v5.1_detect' if bottle else ('exp_v5_detect' if detecting else ('expv4s' if inference_python else 'legacy')),
            'yolo_inference_error':inference_error,
            'yolo_python':inference_python,
            'ready_for_connection_check':not missing and not absent and not missing_features and (not detecting or inference_error is None),
            'hardware_commands_sent':False,
            'independent_full_run_validated':False,'pi_hardware_validated':False}

class Coordinator:
    def __init__(self,config,runner=None):
        self.config=config;self.directory=Path(config['results_dir']);self.directory.mkdir(parents=True,exist_ok=True)
        self.runner=runner or self.run_pipeline
    def run_pipeline(self,event,record,*,preview=False,auto_stow=False):
        if self.config.get('vla_version') in VERSIONS:
            from vla_v11_trial import run_pipeline
            return run_pipeline(self.config, self.directory/(record['run_id']+'_pipeline.json'),
                                self.instruction(event), preview=preview)
        target=self.event_target(event)
        bottle=bool(target and target.get('shape')=='upright_cylinder')
        if self.config.get('vla'):
            if bottle:
                raise ValueError('--vla 目前只支持药盒')
            from vla_near_policy import NearPolicy
            NearPolicy()
        if bottle and (auto_stow or self.config.get('resume_hover') or self.config.get('resume_approach')):
            raise ValueError('药瓶试验尚不支持药盒接续记录或自动收臂；请单独完成本轮药瓶试验')
        port=resolve_port(self.config['camera_port'])
        # Fresh status before opening serial or dispatching motion. A held box
        # must never be silently opened for the next arrival.
        from collect_grasp_reference import read_arm
        state=read_arm(self.config['arm_url']);j=state['joint_median']
        issue=start_state_error(j,motion=load_motion_profile(self.config.get('motion_profile')))
        if issue:
            raise RuntimeError(issue+'；若正在持物，先完成放置任务。总控不自动松爪或复位')
        log=self.directory/(record['run_id']+'.log')
        command=[sys.executable,'-X','utf8',str(ROOT/'run_current_box_trial.py'),'--port',port,
                 '--camera-baudrate',str(self.config.get('camera_baudrate',921600)),
                 '--camera-boot-wait',str(self.config.get('camera_boot_wait',5)),
                 '--arm-url',self.config['arm_url'],'--calibration',self.config['calibration'],
                 '--result',str(self.directory/(record['run_id']+'_pipeline.json')),
                 '--preview' if preview else '--execute']
        if target:
            command.extend(['--yolo',target['name']])
        if self.config.get('vla'):
            command.append('--vla')
        if self.config.get('vla_raw'):
            command.append('--vla-raw')
        if self.config.get('strength') is not None:
            command.extend(['--strength',str(self.config['strength'])])
        if self.config.get('resume_hover'):
            command.extend(['--resume-hover',self.config['resume_hover']])
        if self.config.get('resume_approach'):
            command.extend(['--resume-approach',self.config['resume_approach']])
        if self.config.get('motion_profile'):
            command.extend(['--motion-profile',self.config['motion_profile']])
        if self.config.get('fallback_motion_profile'):
            command.extend(['--fallback-motion-profile',self.config['fallback_motion_profile']])
        if self.config.get('board_profile'):
            command.extend(['--board-profile',self.config['board_profile']])
        if bottle:
            command=[sys.executable,'-X','utf8',str(ROOT/'run_bottle_trial.py'),'--port',port,
                     '--camera-baudrate',str(self.config.get('camera_baudrate',921600)),
                     '--arm-url',self.config['arm_url'],'--calibration',self.config['calibration'],
                     '--result',str(self.directory/(record['run_id']+'_pipeline.json')),
                     '--preview' if preview else '--execute']
            if self.config.get('board_profile'):
                command.extend(['--board-profile',self.config['board_profile']])
            if self.config.get('strength') is not None:
                command.extend(['--strength',str(self.config['strength'])])
        command.append(pregrasp_mode_argument(self.config))
        close_only=self.config.get('close_only') is True
        if close_only and not preview:
            command.append('--close-only')
        if auto_stow:
            command.extend(['--stow-service',self.config['auto_stow']['unit'],
                            '--stow-run-id',record['run_id']])
        tail=deque(maxlen=80)
        child_env=None
        if target:
            child_env={**os.environ,'GRASP_YOLO_PYTHON':yolo_python(self.config,detecting=True)}
        with log.open('w',encoding='utf-8') as stream:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                     text=True,encoding='utf-8',errors='replace',env=child_env)
            try:
                for line in process.stdout:
                    stream.write(line);stream.flush()
                    tail.append(line.strip())
                    print(line,end='',file=sys.stderr,flush=True)
                code=process.wait()
            finally:
                process.stdout.close()
                if process.poll() is None:
                    # Do not release the single-controller lock while its
                    # writer child is still executing. Child motions already
                    # have bounded task/vision waits; no reset/stop is sent.
                    process.wait()
        if code:
            if bottle:
                report_path=self.directory/(record['run_id']+'_pipeline.json')
                detail=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
                error=detail.get('error') or {}
                reason=(f"【{error.get('stage','未知阶段')}】{error.get('message','未知原因')}（{error.get('code','unknown')}）"
                        if isinstance(error,dict) and error else '\n'.join(tail)[-600:])
                raise RuntimeError('药瓶流程失败：'+reason+'；日志：'+str(log))
            reason=next((line for line in reversed(tail) if line.startswith(('ValueError:','RuntimeError:','OSError:','PermissionError:','TimeoutError:'))),'未取得具体错误')
            raise RuntimeError('抓取流程失败：'+reason+'；日志：'+str(log))
        result=json.loads((self.directory/(record['run_id']+'_pipeline.json')).read_text(encoding='utf-8'))
        if result.get('selected_motion_profile'):
            record['motion_profile']=result['selected_motion_profile']
        if preview:return result
        if bottle:
            if result.get('status')!='bottle_trial_completed':
                raise RuntimeError('药瓶未完成闭爪及提取动作：'+str(result.get('error',result.get('status'))))
            return result
        if auto_stow:
            if (result.get('status')!='stowed_verified' or result.get('closure_confirmed') is not True
                    or result.get('grasp_confirmed') is not True or not result.get('stow_verification')):
                raise RuntimeError('流程未提供收臂验收通过证据')
            return result
        if close_only and result.get('closure_confirmed') is True and result.get('status')=='awaiting_stow_confirmation':
            return result
        if result.get('grasp_confirmed') is not True:raise RuntimeError('流程未提供持物验收通过证据')
        return result
    def instruction(self,event):
        from vla_text_grounding import validate_instruction
        return validate_instruction(event.get('instruction', self.config.get('instruction')))

    def event_target(self,event):
        if 'medicine_name' in event:
            target=medicine(event['medicine_name'])
            if 'target_id' in event and medicine_by_id(event['target_id'])['id']!=target['id']:
                raise ValueError('target_id 与药名不一致')
            return target
        if 'target_id' in event:
            return medicine_by_id(event['target_id'])
        if self.config.get('yolo'):
            return medicine(self.config['yolo'])
        return None

    def handle(self,event):
        if not isinstance(event,dict) or event.get('type')!='arrival' or event.get('status')!='OK':
            raise ValueError('事件须为arrival且status=OK')
        key=event.get('request_id')
        if not isinstance(key,str) or not 1<=len(key)<=128:raise ValueError('必须提供1..128字符的唯一到站request_id')
        versioned=self.config.get('vla_version') in VERSIONS
        instruction=self.instruction(event) if versioned else None
        target=None if versioned else self.event_target(event)
        profile_id=target['id'] if target else LEGACY_ACYCLOVIR_ID
        target_id=None if versioned else event.get('target_id',profile_id)
        if target and profile_id==LEGACY_ACYCLOVIR_ID and 'target_id' not in event:
            target_id=ACYCLOVIR_ID
        with ControllerLock(self.directory/'controller.lock'):
            path=self.directory/(hashlib.sha256(key.encode()).hexdigest()+'.json')
            if path.exists():
                old=json.loads(path.read_text(encoding='utf-8'))
                if versioned:
                    if (old.get('vla_version') != self.config['vla_version'] or old.get('instruction') != instruction
                            or bool(old.get('vla_raw')) != bool(self.config.get('vla_raw'))):
                        raise ValueError('request_id 已用于其他指令或流程')
                elif old.get('vla_version') or medicine_by_id(old.get('target_id',LEGACY_ACYCLOVIR_ID))['id']!=profile_id:
                    raise ValueError('request_id 已用于其他目标或流程')
                return {**old,'target_id':old.get('target_id') if versioned else target_id,'deduplicated':True}
            r={'type':'autonomous_grasp_result','version':1,'request_id':key,'run_id':uuid.uuid4().hex,
               'target_id':target_id,'started_at':now(),'status':'running','grasp_confirmed':False,
               'grasp_quality_validated':False,
               'motion_profile':self.config.get('motion_profile'),
               'deduplicated':False,'gpt_runtime_required':False}
            if versioned:r.update(vla_version=self.config['vla_version'],instruction=instruction)
            if self.config.get('vla_raw'):r['vla_raw']=True
            if target:r['medicine_name']=target['name']
            def save():
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
            save()
            try:
                result=self.runner(event,r)
                if isinstance(result,dict) and 'height_measurement' in result:
                    r['height_measurement']=result['height_measurement']
                if isinstance(result,dict) and 'jaw_target' in result:
                    r['jaw_target']=result['jaw_target']
                if (self.config.get('vla_version') in ('2.4','2.41','3.0','3.1','3.2','3.3') and isinstance(result,dict)
                        and result.get('trial_lift_completed') is True
                        and result.get('status')=='vla24_lifted' and result.get('closure_confirmed') is True):
                    selected=result['target']
                    r.update(status='vla24_lifted',target_id=selected['id'],medicine_name=selected['name'],
                             closure_confirmed=True,trial_lift_completed=True,travel_allowed=False,
                             grasp_confirmed=False,grasp_quality_validated=False,jaw_samples=result['jaw_samples'],
                             outcome_note='闭爪和试提动作完成，未验收持物，不自动返程')
                elif versioned and isinstance(result,dict) and result.get('status') in ('vla11_held_candidate','vla21_held_candidate'):
                    selected=result['target']
                    r.update(status=result['status'],target_id=selected['id'],medicine_name=selected['name'],
                             model_hold_confirmed=True,travel_allowed=False,pipeline=result)
                elif versioned and isinstance(result,dict) and result.get('grasp_confirmed') is True:
                    selected=result['target']
                    r.update(status='held_verified',target_id=selected['id'],medicine_name=selected['name'],
                             grasp_confirmed=True,pipeline=result)
                elif (target and target.get('shape')=='upright_cylinder' and isinstance(result,dict)
                        and result.get('status')=='bottle_trial_completed'):
                    r.update(status='bottle_trial_completed',closure_confirmed=True,grasp_confirmed=False,
                             travel_allowed=False,pipeline=result,
                             outcome_note='闭爪及提取动作完成；实际夹到请现场确认，日报夹到即成功')
                elif (self.config.get('close_only') is True and isinstance(result,dict)
                        and result.get('closure_confirmed') is True and result.get('status')=='awaiting_stow_confirmation'):
                    r.update(status='awaiting_stow_confirmation',closure_confirmed=True,pipeline=result)
                elif not isinstance(result,dict) or result.get('grasp_confirmed') is not True:
                    raise RuntimeError('缺少持物验收通过结果')
                elif (self.config.get('auto_stow') and result.get('status')=='stowed_verified'
                        and result.get('stow_verification')):
                    r.update(status='stowed_verified',grasp_confirmed=True,closure_confirmed=True,pipeline=result)
                else:
                    r.update(status='held_verified',grasp_confirmed=True,pipeline=result)
            except BaseException as error:
                r.update(status='failed',error=str(error),recovery='No automatic reset, open, reconnect, release, or retry.')
                if self.config.get('vla_version') in ('2.4','2.41','3.0','3.1','3.2','3.3'):
                    try:
                        report=self.directory/(r['run_id']+'_pipeline.json')
                        detail=json.loads(report.read_text(encoding='utf-8'))
                        if isinstance(detail,dict) and 'height_measurement' in detail:
                            r['height_measurement']=detail['height_measurement']
                    except (OSError,ValueError):
                        pass  # Preserve the original failure even if no report was saved.
                if isinstance(error,(KeyboardInterrupt,SystemExit)):r['status']='interrupted'
            r['completed_at']=now();save();return r

def prepare_empty_gripper(config,confirmed_empty,reader=None,sender=None):
    """An explicit empty-jaw setup task, separate from an arrival/grasp.

    No automatic inference of an empty gripper from joint position. Only ID1
    is commanded; all task IDs and the subsequent body feedback are recorded.
    """
    if confirmed_empty is not True:raise ValueError('准备张爪需要明确确认已取出物体')
    motion=load_motion_profile(config.get('motion_profile'))
    if reader is None:
        from collect_grasp_reference import read_arm
        reader=read_arm
    if sender is None:
        from sample_grasp_handeye import call
        sender=call
    directory=Path(config['results_dir']);directory.mkdir(parents=True,exist_ok=True)
    with ControllerLock(directory/'controller.lock'):
        path=directory/('prepare_empty_'+uuid.uuid4().hex+'.json')
        before=reader(config['arm_url']);j=before['joint_median']
        result={'type':'empty_gripper_preparation','confirmed_empty':True,'before':before,
                'commanded_joint_ids':[],'status':'starting'}
        def save():path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        save()
        try:
            if abs(j['2']-WRIST_POSITION)>WRIST_TOLERANCE:raise RuntimeError('腕轴不符；此准备操作只动夹爪，不自动转腕')
            if start_state_error(j,motion=motion):
                if j['1']<OPEN_JAW_POSITION:raise RuntimeError('当前夹爪已更张开，此操作不自动收紧到起点')
                body={'request_id':'prepare_empty_'+uuid.uuid4().hex,'targets':[{'id':1,'position':OPEN_JAW_POSITION}],'duration_ms':20}
                result.update(request=body,commanded_joint_ids=[1]);save()
                r=sender(config['arm_url'],'move',body);result['response']=r;save()
                task=r['task'];deadline=time.monotonic()+22
                while task['status']=='sent' and time.monotonic()<deadline:
                    time.sleep(.25);task=sender(config['arm_url'],'tasks/'+task['task_id'])
                result['task']=task;save()
                if task['status']!='reached':raise RuntimeError('张爪结果未确认；不重发、释放、停止或重连')
            after=reader(config['arm_url']);result['after']=after
            if any(abs(after['joint_median'][k]-j[k])>6 for k in ('2','3','4','5','6')):
                raise RuntimeError('其他关节反馈发生变化；未向它们发送动作')
            issue=start_state_error(after['joint_median'],motion=motion)
            if issue:raise RuntimeError(issue)
            result['status']='ready'
        except BaseException as error:
            result.update(status='failed',error=str(error));raise
        finally:save()
        print('空爪准备完成，夹爪实读：',after['joint_median']['1'],'记录：',path,flush=True)
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true',help='仅检查本机文件/依赖，不连接硬件')
    group.add_argument('--preview',action='store_true',help='拍照并检查当前场景路径，不发送机械臂运动')
    group.add_argument('--once',metavar='ARRIVAL_ID',help='一次到站OK，ID重复不会重发动作')
    group.add_argument('--once-auto',action='store_true',help='运行一次，自动生成新的到站请求编号')
    group.add_argument('--listen',action='store_true',help='从标准输入逐行接收到站JSON；也可直接输入OK')
    group.add_argument('--prepare-empty',action='store_true',help='明确确认已取出物体后，只张开1号夹爪到起点')
    p.add_argument('--confirm-empty',action='store_true')
    resume=p.add_mutually_exclusive_group()
    resume.add_argument('--resume-hover',type=Path,help='接续已完成的悬停，不重复先前预接近动作')
    resume.add_argument('--resume-approach',type=Path,help='接续已确认运动的视觉阶段，不重复先前动作')
    p.add_argument('--execute',action='store_true')
    add_pregrasp_options(p,default=None)
    p.add_argument('--yolo',metavar='药名',help='首图使用三类药盒检测模型')
    p.add_argument('--strength',type=int,metavar='闭合目标',help='覆盖本次闭合舵机位置')
    p.add_argument('--vla',action='store_true',help='本轮近景纠偏使用本机 SmolVLA')
    p.add_argument('--raw','--vla-raw',dest='vla_raw',action='store_true',
                   help='使用 VLA 原始近景位移，跳过限幅、方向覆盖和自动缩步')
    versions=p.add_mutually_exclusive_group()
    for version, description in VERSIONS.items():
        versions.add_argument('--vla--'+version,dest='vla_version',action='store_const',
                              const=version,help=description)
    p.add_argument('--vla-server-port',type=int,help='连接本机已预热的 VLA 服务，指定服务端口')
    p.add_argument('--instruction',help='本轮自然语言取物指令')
    p.add_argument('--vla-no-board',action='store_true',help='使用 VLA 1.1 无板试验流程')
    p.add_argument('--vla-support-z-cm',type=float,help='台面相对底座的 Z (cm)，2.4/2.41/3.0/3.1/3.2/3.3 仅用作视觉测高参考，允许相差 ±7 mm')
    a=p.parse_args()
    if a.vla_version=="2.1" and a.vla_raw:
        a.vla_version="2.1-direct"
    if a.vla_version in ("2.1","2.1-direct","2.2","2.3","2.31","2.4","2.41","3.0","3.1","3.2","3.3"):
        a.vla_no_board=True

    if a.vla_version:
        if a.vla_version in BOARD_VERSIONS and a.vla_no_board:
            p.error(f'--vla--{a.vla_version} 预接近需要现场标定板')
        if a.vla or a.yolo or a.resume_hover or a.resume_approach or a.prepare_empty or a.confirm_empty:
            p.error('版本化 VLA 使用 --instruction，且须从新场景开始')
        if not (a.check or a.preview or a.listen or a.once or a.once_auto):
            p.error('请选择版本化 VLA 运行方式')
        if a.instruction is None and not (a.check or a.listen):
            p.error('版本化 VLA 需要 --instruction')
    elif a.instruction is not None or a.vla_support_z_cm is not None or a.vla_no_board or a.vla_server_port is not None:
        p.error('--instruction、--vla-no-board、--vla-support-z-cm 和 --vla-server-port 需要选择 --vla--版本')
    if a.vla_raw and not a.vla_version:
        a.vla=True
    if a.once_auto:
        a.once=(('vla'+a.vla_version.replace('.','')+'_') if a.vla_version else 'vla_' if a.vla else 'manual_')+uuid.uuid4().hex
    if a.vla and not (a.once and a.execute):
        p.error('--vla 需要与 --once 和 --execute 一起使用')
    if a.strength is not None:
        if not (a.once and a.execute):
            p.error('--strength 需要与 --once 和 --execute 一起使用')
    c=load_config(a.config)
    c['vla']=a.vla
    c['vla_raw']=a.vla_raw
    c.pop('vla_version',None)
    if a.vla_version:
        from vla_v11_trial import ResidentWorker,VersionedWorker,check_support
        from vla_text_grounding import validate_instruction
        if a.instruction is not None:
            try:validate_instruction(a.instruction)
            except ValueError as error:p.error(str(error))
        c.update(vla_version=a.vla_version,instruction=a.instruction,vla_no_board=a.vla_no_board)
        if a.vla_server_port is not None:
            if not 1 <= a.vla_server_port <= 65535:
                p.error('--vla-server-port 需要 1 至 65535 之间的整数')
            c['vla_server_port']=a.vla_server_port
        if a.vla_support_z_cm is not None and not a.vla_no_board:
            p.error('使用现场标定板时由首图测出台面高度；手填 Z 仅用于 --vla-no-board')
        if a.vla_support_z_cm is not None:
            c['vla_support_z_cm']=check_support(a.vla_support_z_cm)
        if a.execute and a.vla_no_board and not a.check:
            try:check_support(c.get('vla_support_z_cm'))
            except ValueError as error:p.error(str(error))
        if a.check:
            if a.vla_version=='1.15':
                from vla_grounding_v115 import load_model
                load_model()
            if a.vla_server_port is None:
                VersionedWorker(c)
                readiness={'local_files_ready':True}
            else:
                ResidentWorker(a.vla_server_port,a.vla_version).start()
                readiness={'resident_worker_ready':True}
            print(json.dumps({'vla_version':a.vla_version,**readiness,
                              'vla_raw':a.vla_raw,
                              'live_board':not a.vla_no_board,'support_z_cm':c.get('vla_support_z_cm'),
                              'hardware_commands_sent':False},
                             ensure_ascii=False,indent=2))
            return
    if a.single_segment_pregrasp is not None:
        c['single_segment_pregrasp']=a.single_segment_pregrasp
    if a.strength is not None:
        c['strength']=a.strength
    if a.yolo is not None:
        c['yolo']=medicine(a.yolo)['name']
    if a.check:print(json.dumps(check_environment(c),ensure_ascii=False,indent=2));return
    if a.preview:
        if a.execute or a.resume_hover or a.resume_approach:
            p.error('--preview 不接受 --execute 或接续参数')
        coordinator=Coordinator(c)
        preview_record={'run_id':uuid.uuid4().hex}
        with ControllerLock(coordinator.directory/'controller.lock'):
            result=coordinator.run_pipeline({}, preview_record,preview=True)
        if result.get('type')=='bottle_grasp_trial':
            from run_bottle_trial import terminal_summary
            result=terminal_summary(result,coordinator.directory/(preview_record['run_id']+'_pipeline.json'))
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if a.resume_hover or a.resume_approach:
        if not a.once:raise ValueError('现场接续需要--once提供新request_id')
        path=a.resume_hover or a.resume_approach
        if not path.is_file():raise ValueError('接续记录不存在')
        c['resume_hover' if a.resume_hover else 'resume_approach']=str(path.resolve())
    if not a.execute:raise ValueError('运行到站事件需要--execute显式启用已配置动作')
    if a.prepare_empty:
        prepare_empty_gripper(c,a.confirm_empty);return
    coordinator=Coordinator(c)
    if a.once:
        r=coordinator.handle({'type':'arrival','status':'OK','request_id':a.once})
        print(json.dumps(terminal_result(r),ensure_ascii=False,indent=2))
        if r['status'] in ('vla11_held_candidate','vla21_held_candidate'):
            sys.exit(2)
        sys.exit(0 if r['status'] in ('held_verified','bottle_trial_completed','vla24_lifted') else 1)
    print('等待到站OK；每行一个JSON事件或OK。相同request_id不会重复抓取。',flush=True)
    for line in sys.stdin:
        if not line.strip():continue
        try:
            event={'type':'arrival','status':'OK','request_id':uuid.uuid4().hex} if line.strip()=='OK' else json.loads(line)
            print(json.dumps(terminal_result(coordinator.handle(event)),ensure_ascii=False),flush=True)
        except Exception as error:print(json.dumps({'status':'rejected','error':str(error)},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
