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
    def __init__(self,runner,log,*,execute=False,debounce_s=1.,clock=time.monotonic,discard_pending=None,notify_failure=None):
        self.runner,self.log,self.execute=runner,log,execute
        self.debounce_s,self.clock=debounce_s,clock
        self.discard_pending=discard_pending or (lambda:None)
        self.notify_failure=notify_failure
        self.lock=threading.RLock();self.worker=None;self.busy=False
        self.last_code=None;self.last_at=float('-inf')

    def feed(self,data):
        with self.lock:
            self.log('serial_received',hex=data.hex(' ').upper())
            # A single serial read may contain several commands. Never enqueue.
            for code in data:
                if code not in COMMANDS:
                    self.log('ignored_unknown_byte',hex=f'{code:02X}',message='仅接受原始字节01～04；不是文本字符01')
                    continue
                target=medicine_by_id(COMMANDS[code])
                if self.busy:
                    self.log('ignored_busy',code=code,medicine_name=target['name'],message='正在抓取，本指令已忽略，不排队')
                    continue
                now=self.clock()
                if code==self.last_code and now-self.last_at<self.debounce_s:
                    self.log('ignored_duplicate',code=code,message='同一编号短时间重复，忽略本次')
                    continue
                self.last_code,self.last_at=code,now
                event=dict(type='arrival',status='OK',request_id='voice_'+uuid.uuid4().hex,
                           target_id=target['id'],medicine_name=target['name'],source='asr02_stationary_grasp')
                self.log('command_mapped',code=code,medicine_name=target['name'],request_id=event['request_id'],execute=self.execute)
                if not self.execute:
                    self.log('dry_run',message='仅识别测试，没有连接机械臂或相机，没有发送抓取指令',task=event)
                    continue
                self.busy=True
                self.worker=threading.Thread(target=self._run,args=(event,),name='voice-grasp',daemon=False)
                self.worker.start()

    def _run(self,event):
        failure=None
        try:
            result=self.runner(event)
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
                try:self.discard_pending()
                except Exception as exc:self.log('serial_drain_failed',error=str(exc))
                self.busy=False

    def wait(self):
        worker=self.worker
        if worker is not None:worker.join()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'controller_pc_fixed_placement_trial.json')
    p.add_argument('--voice-port',help='ASR02外置TTL适配器串口，例如COM14')
    p.add_argument('--camera-port',help='K210相机串口；不能填语音模块板载USB串口')
    p.add_argument('--baudrate',type=int,default=9600)
    p.add_argument('--list-ports',action='store_true')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--execute',action='store_true',help='收到01～04后实际启动抓取')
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
                               discard_pending=port.reset_input_buffer,notify_failure=lambda:send_error_voice(port))
            log('listening',voice_port=a.voice_port,baudrate=a.baudrate,serial_format='8N1',
                camera_port=config['camera_port'] if config else None,execute=a.execute,log_file=str(path),
                message='等待唤醒并说药名；收到编号立即触发。Ctrl+C退出监听；进行中的抓取会等待其正常结束。')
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
