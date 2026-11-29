"""Apply the ID5 move tolerance change to the deployed service, without restarting."""
from pathlib import Path
from datetime import datetime
import sys


path = Path(sys.argv[1] if len(sys.argv) > 1 else 'arm_service/service.py')
source = path.read_text(encoding='utf-8')
old_check = '        within = all(abs(error) <= acceptance["position_tolerance"] for error in errors.values())'
new_check = '''        joint_tolerances = acceptance.get("joint_position_tolerances", {})
        within = all(abs(error) <= joint_tolerances.get(str(joint), acceptance["position_tolerance"])
                     for joint, error in errors.items())'''
anchor = '                self._exchange(Command.MOVE, move_payload(targets, duration_ms))'
insertion = '''                if 5 in targets and task["acceptance"]["position_tolerance"] >= 10:
                    task["acceptance"]["joint_position_tolerances"] = {"5": 15}
'''
if 'joint_tolerances = acceptance.get("joint_position_tolerances", {})' not in source:
    if source.count(old_check) != 1:
        raise SystemExit('Unexpected feedback code. No files changed.')
    source = source.replace(old_check, new_check, 1)
if 'task["acceptance"]["joint_position_tolerances"] = {"5": 15}' not in source:
    if source.count(anchor) != 1:
        raise SystemExit('Unexpected move code. No files changed.')
    source = source.replace(anchor, insertion + anchor, 1)
compile(source, str(path), 'exec')
if source != path.read_text(encoding='utf-8'):
    backup = path.with_name(path.name + '.' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak')
    backup.write_bytes(path.read_bytes())
    path.write_text(source, encoding='utf-8')
    print('Backup:', backup)
print('ID5 normal move tolerance is 15. Restart the arm service to load it.')
