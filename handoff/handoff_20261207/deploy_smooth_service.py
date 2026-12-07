"""Deploy only the smooth-move service files; never issue arm motion commands.

Run from the project root using an environment with Paramiko installed.
The SSH password is entered interactively, not stored in this file.
"""
import ast
import getpass
import json
from pathlib import Path
import shlex
import paramiko


def deploy(password):
    root=Path(__file__).resolve().parents[2]
    client=paramiko.SSHClient()
    client.load_system_host_keys()
    client.connect('192.168.1.107',username='pi',password=password,timeout=5,
                   look_for_keys=False,allow_agent=False)
    remote_root='/home/pi/competition/mechanical-arm'
    files=['smooth_motion.py','service.py','validation.py','http_api.py']
    try:
        sftp=client.open_sftp()
        for name in files:
            path=root/'mechanical-arm'/'arm_service'/name
            ast.parse(path.read_text(encoding='utf-8'))
            sftp.put(str(path),remote_root+'/arm_service/'+name+'.smooth_pending')
        remote=r'''
import ast,json,os,pathlib,signal,subprocess,time,urllib.request,shutil
root=pathlib.Path('/home/pi/competition/mechanical-arm')
def status():
    with urllib.request.urlopen('http://127.0.0.1:8000/v1/arm/status',timeout=3) as f:
        return json.load(f)['data']
state=status()
assert state['active_task_id'] is None and not state['upload_in_progress'], 'Arm is busy; deployment cancelled'
matches=[]
for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        args=(p/'cmdline').read_bytes().split(b'\0')[:-1]
        if b'arm_service' in args and (p/'cwd').resolve()==root:
            matches.append((int(p.name),[a.decode() for a in args]))
    except (OSError,ValueError):pass
assert len(matches)==1, 'Expected one arm_service process'
pid,args=matches[0]
names=['smooth_motion.py','service.py','validation.py','http_api.py']
backup=root/('backup_before_smooth_'+time.strftime('%Y%m%d_%H%M%S'))
backup.mkdir()
for name in names:
    pending=root/'arm_service'/(name+'.smooth_pending')
    ast.parse(pending.read_text())
    original=root/'arm_service'/name
    if original.exists():shutil.copy2(original,backup/name)
for name in names:
    os.replace(root/'arm_service'/(name+'.smooth_pending'),root/'arm_service'/name)
check=subprocess.run([str(root/'.venv/bin/python'),'-B','-c',
    'from arm_service.service import ArmService; from arm_service.validation import parse_command; '
    's=ArmService(); assert s.status()["capabilities"]["host_smooth_move_supported"]'],cwd=root,capture_output=True,text=True)
if check.returncode:
    for name in names:
        if (backup/name).exists():shutil.copy2(backup/name,root/'arm_service'/name)
    raise RuntimeError(check.stderr)
state=status()
assert state['active_task_id'] is None and not state['upload_in_progress'], 'Arm became busy; restart cancelled'
os.kill(pid,signal.SIGINT)
for _ in range(50):
    if not pathlib.Path('/proc',str(pid)).exists():break
    time.sleep(.1)
else:raise RuntimeError('Old process did not exit; no new process launched')
log=root/'smooth_service_20261207.log'
with log.open('ab') as stream:
    process=subprocess.Popen(args,cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(40):
    time.sleep(.5)
    try:
        state=status()
        if state['connection']=='connected' and state['capabilities'].get('host_smooth_move_supported'):
            print(json.dumps({'status':'deployed','pid':process.pid,'backup':str(backup),'log':str(log),
                              'move_feedback_delay_s':state['feedback_settings'].get('move_feedback_delay_s')},ensure_ascii=False))
            break
    except (OSError,ValueError):pass
else:raise RuntimeError('Service did not become ready; inspect '+str(log))
'''
        _,stdout,stderr=client.exec_command('python3 -c '+shlex.quote(remote),timeout=40)
        output=stdout.read().decode()
        error=stderr.read().decode()
        code=stdout.channel.recv_exit_status()
        print(output,end='')
        if code:raise RuntimeError(error)
    finally:
        client.close()


if __name__=='__main__':deploy(getpass.getpass('Pi SSH password: '))
