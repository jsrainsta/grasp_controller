"""ASR02 raw-byte commands -> existing grasp coordinator; no motion by default."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
import uuid

from grasp_controller import Coordinator, ControllerLock, ROOT, load_config
from grasp_medicine import medicine_by_id

COMMANDS = {1:'med_003', 2:'erythromycin', 3:'hydrocortisone_butyrate', 4:'omeprazole_bottle'}
# ASR02 platform screenshot: header AA55, message ID 01, char parameter 01, tail 55AA.
ERROR_VOICE_FRAME = bytes.fromhex('AA 55 01 01 55 AA')


def send_error_voice(port):
    written=port.write(ERROR_VOICE_FRAME)
    if written != len(ERROR_VOICE_FRAME):
        raise RuntimeError(f'错误播报帧只写入{written}/{len(ERROR_VOICE_FRAME)}字节；不自动重发')


def same_port(a,b):
    return os.path.realpath(str(a)).casefold()==os.path.realpath(str(b)).casefold()


def open_gripper(config,event,*,sender=None):
    if sender is None:
        from sample_grasp_handeye import call
        sender=call
    with ControllerLock(Path(config['results_dir'])/'controller.lock'):
        body={'request_id':event['request_id'],'targets':[{'id':1,'position':385}],'duration_ms':20}
        response=sender(config['arm_url'],'move',body)
        task=response['task'];deadline=time.monotonic()+22
        while task['status']=='sent' and time.monotonic()<deadline:
            time.sleep(.25)
            task=sender(config['arm_url'],'tasks/'+task['task_id'])
        if task['status']!='reached':
            raise RuntimeError('张开夹爪未确认到位，不重复下发：'+str(task))
        return {'status':'gripper_opened','task':task,'request':body}


def execution_config(config, voice_port, camera_port=None):
    result=dict(config)
    camera_port=camera_port or result.get('camera_port')
    if not camera_port or camera_port=='auto':
        raise ValueError('语音和相机可能都是CH340；实际抓取请用 --camera-port 明确填写K210串口，不自动猜测')
    if same_port(camera_port,voice_port):
        raise ValueError('语音串口和K210相机串口不能相同，请检查 --voice-port 与 --camera-port')
    result['camera_port']=camera_port
    return result


class Journal:
    def __init__(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.file=path.open('a',encoding='utf-8')
        self.lock=threading.Lock()

    def __call__(self,event,**values):
        row=dict(time=datetime.now(timezone.utc).isoformat(),event=event,**values)
        text=json.dumps(row,ensure_ascii=False)
        with self.lock:
            self.file.write(text+'\n');self.file.flush()
            if event=='serial_received':message='收到串口字节：'+values['hex']
            elif event=='command_mapped':message=f"语音选择：{values['medicine_name']}，任务编号：{values['request_id']}"
            elif event=='grasp_result':
                result=values['result'];message=f"本轮结束：{result.get('status')}；{result.get('error') or result.get('outcome_note') or '详细结果已记录'}"
            else:
                message=values.get('message') or values.get('error') or str(values)
                if values.get('message') and values.get('error'):
                    message+='；具体原因：'+str(values['error'])
            print(f'[{event}] {message}',flush=True)

    def close(self):self.file.close()


class VoiceRouter:
    def __init__(self,runner,log,*,execute=False,debounce_s=1.,clock=time.monotonic,discard_pending=None,notify_failure=None,release_runner=None):
        self.runner,self.log,self.execute=runner,log,execute
        self.debounce_s,self.clock=debounce_s,clock
        self.discard_pending=discard_pending or (lambda:None)
        self.notify_failure=notify_failure
        self.release_runner=release_runner
        self.pending=bytearray()
        self.lock=threading.RLock();self.worker=None;self.busy=False
        self.last_code=None;self.last_at=float('-inf')

    def feed(self,data):
        with self.lock:
            self.log('serial_received',hex=data.hex(' ').upper())
            # UART reads can split a two-byte command or combine several commands.
            self.pending.extend(data)
            while self.pending:
                if self.pending[0]==4:
                    # Temporary single-byte bottle trigger; keep 01 04 compatible.
                    self.pending.pop(0)
                    kind,number=1,4
                elif self.pending[0] not in (1,5):
                    code=self.pending.pop(0)
                    self.log('ignored_unknown_byte',hex=f'{code:02X}',message='等待两字节指令01 01～01 04或05 01；不是ASCII文本')
                    continue
                else:
                    if len(self.pending)<2:break
                    kind,number=self.pending[:2]
                    if not (kind==1 and number in COMMANDS or kind==5 and number==1):
                        self.pending.pop(0)
                        self.log('ignored_invalid_command',hex=f'{kind:02X} {number:02X}',message='无效指令，继续查找下一条')
                        continue
                    del self.pending[:2]
                code=(kind,number)
                target=medicine_by_id(COMMANDS[number]) if kind==1 else None
                name=target['name'] if target else '张开夹爪'
                if self.busy:
                    self.log('ignored_busy',code=code,medicine_name=name,message='正在执行动作，本指令已忽略，不排队')
                    continue
                now=self.clock()
                if code==self.last_code and now-self.last_at<self.debounce_s:
                    self.log('ignored_duplicate',code=code,message='同一编号短时间重复，忽略本次')
                    continue
                self.last_code,self.last_at=code,now
                event=dict(type='arrival' if target else 'open_gripper',status='OK',request_id='voice_'+uuid.uuid4().hex,
                           medicine_name=name,source='asr02_stationary_grasp')
                if target:event['target_id']=target['id']
                self.log('command_mapped',code=code,medicine_name=name,request_id=event['request_id'],execute=self.execute)
                if not self.execute:
                    self.log('dry_run',message='仅识别测试，没有连接机械臂或相机，没有发送动作',task=event)
                    continue
                self.busy=True
                self.worker=threading.Thread(target=self._run,args=(event,),name='voice-grasp',daemon=False)
                self.worker.start()

    def _run(self,event):
        failure=None
        try:
            if event['type']=='open_gripper':
                if self.release_runner is None:raise RuntimeError('未配置张开夹爪执行器')
                result=self.release_runner(event)
            else:result=self.runner(event)
            self.log('grasp_result',request_id=event['request_id'],result=result)
            if result.get('status') in ('failed','interrupted'):
                failure=result.get('error') or result['status']
        except Exception as exc:
            failure=str(exc)
            self.log('grasp_dispatch_failed',request_id=event['request_id'],error=str(exc),
                     message='本次任务结束；不会自动重发、复位或松爪')
        finally:
            with self.lock:
                if failure is not None and self.notify_failure is not None:
                    try:
                        self.notify_failure()
                        self.log('error_voice_sent',request_id=event['request_id'],hex=ERROR_VOICE_FRAME.hex(' ').upper(),
                                 original_error=failure,message='已发送错误播报帧；原始抓取错误仍保留在日志中')
                    except Exception as exc:
                        self.log('error_voice_failed',request_id=event['request_id'],original_error=failure,
                                 error=str(exc),message='错误播报消息发送失败；不重发抓取，也不覆盖原始错误')
                # Discard bytes received near completion, so an old busy command
                # cannot start a second grasp after the worker releases busy.
                self.pending.clear()
                try:self.discard_pending()
                except Exception as exc:self.log('serial_drain_failed',error=str(exc))
                self.busy=False

    def wait(self):
        worker=self.worker
        if worker is not None:worker.join()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'controller_pc_fixed_placement_trial.json')
    p.add_argument('--voice-port',help='ASR02外置TTL适配器串口，例如COM10')
    p.add_argument('--camera-port',help='K210相机串口；不能填语音模块板载USB串口')
    p.add_argument('--baudrate',type=int,default=9600)
    p.add_argument('--list-ports',action='store_true')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--execute',action='store_true',help='01 01～01 04抓取对应药品；05 01张开夹爪')
    modes.add_argument('--dry-run',action='store_true',help='只监听和打印药名，不连接机械臂或相机（默认）')
    modes.add_argument('--test-error-voice',action='store_true',help='只发送一次错误播报帧，随后退出；不连接相机或机械臂')
    a=p.parse_args(argv)
    from serial.tools import list_ports
    if a.list_ports:
        print(json.dumps([dict(port=v.device,description=v.description,serial_number=v.serial_number)
                          for v in list_ports.comports()],ensure_ascii=False,indent=2));return 0
    if not a.voice_port:p.error('请用 --voice-port 指定语音外置CH340串口')
    if a.baudrate<=0:p.error('波特率必须大于0')
    try:
        config=load_config(a.config) if a.execute else None
        if a.execute:config=execution_config(config,a.voice_port,a.camera_port)
    except (ValueError,OSError) as exc:p.error(str(exc))
    directory=Path(config['results_dir']) if config else ROOT/'controller_results'
    path=directory/('voice_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]+'.jsonl')
    log=Journal(path)
    port=None;router=None;exit_code=0
    try:
        # This extra lock prevents two listeners racing on different voice ports.
        with ControllerLock(directory/'voice_listener.lock'):
            import serial
            port=serial.Serial(port=None,baudrate=a.baudrate,bytesize=8,parity='N',stopbits=1,timeout=.1,write_timeout=1.)
            port.dtr=False;port.rts=False;port.port=a.voice_port
            try:port.open()
            except serial.SerialException as exc:
                raise RuntimeError(f'无法打开语音串口{a.voice_port}；先关闭SSCOM的串口，再核对端口。原始错误：{exc}') from exc
            port.reset_input_buffer()
            if a.test_error_voice:
                send_error_voice(port)
                log('error_voice_test_sent',hex=ERROR_VOICE_FRAME.hex(' ').upper(),message='已发送一次错误播报测试帧，没有连接机械臂或相机；请听模块是否播报')
                return 0
            coordinator=Coordinator(config) if a.execute else None
            router=VoiceRouter(coordinator.handle if coordinator else None,log,execute=a.execute,
                               discard_pending=port.reset_input_buffer,notify_failure=lambda:send_error_voice(port),
                               release_runner=(lambda event:open_gripper(config,event)) if a.execute else None)
            log('listening',voice_port=a.voice_port,baudrate=a.baudrate,serial_format='8N1',
                camera_port=config['camera_port'] if config else None,execute=a.execute,log_file=str(path),
                message='等待语音：01 01～01 04抓取药品，05 01张开夹爪。Ctrl+C退出监听；进行中的动作会等待其正常结束。')
            while True:
                # Serial reading and completion draining use the same lock.
                with router.lock:
                    data=port.read(min(max(port.in_waiting,1),256))
                    if data:router.feed(data)
                time.sleep(.001)
    except KeyboardInterrupt:
        log('listener_stopping',message='停止接收新指令，等待正在进行的任务结束；没有发送急停、复位或松爪')
    except Exception as exc:
        exit_code=1;log('listener_failed',error=str(exc),message='停止监听，没有自动重连或重发抓取')
    finally:
        if router:router.wait()
        if port is not None:port.close()
        log.close()
    return exit_code


if __name__=='__main__':raise SystemExit(main())
