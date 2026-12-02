"""Known detector classes and measured packages used by the grasp controller."""
from medicine_match import normalise_text

ACYCLOVIR_ID = 'acyclovir'
LEGACY_ACYCLOVIR_ID = 'med_003'

MEDICINES = (
    (LEGACY_ACYCLOVIR_ID, '阿昔洛韦乳膏', (10.5, 3.4, 2.5), 520),
    ('erythromycin', '红霉素软膏', (10.5, 3.4, 2.5), 520),
    ('hydrocortisone_butyrate', '丁酸氢化可的松乳膏', (12., 3.3, 2.4), 515),
)

BOTTLE = {'id':'omeprazole_bottle','name':'奥美拉唑肠溶胶囊','class_id':3,
          'shape':'upright_cylinder','close_target':500,
          'body_diameter_cm':3.8,'cap_diameter_cm':3.2,'height_cm':6.4,'body_height_cm':4.0}


def _profile(index, entry):
    target_id, label, dimensions, close_target = entry
    return {'id':target_id, 'name':label, 'class_id':index,
            'dimensions_cm':dimensions, 'close_target':close_target}


def medicine(name):
    if not isinstance(name,str):
        raise ValueError('药名必须是字符串')
    if normalise_text(name.replace('挫','唑')) == normalise_text(BOTTLE['name']):
        return dict(BOTTLE)
    for index, entry in enumerate(MEDICINES):
        if normalise_text(name) == normalise_text(entry[1]):
            return _profile(index, entry)
    raise ValueError(f'未知药名 {name!r}，缺少已验证的类别和尺寸')


def medicine_by_id(target_id):
    if target_id == BOTTLE['id']:
        return dict(BOTTLE)
    if target_id == ACYCLOVIR_ID:
        target_id = LEGACY_ACYCLOVIR_ID
    for index, entry in enumerate(MEDICINES):
        if entry[0] == target_id:
            return _profile(index, entry)
    raise ValueError(f'未知药品编号 {target_id!r}，缺少已验证的类别和尺寸')


def loaded_jaw_band(close_target):
    return close_target-40,close_target-15


def observation_target(observation):
    return observation.get('target') or (observation.get('detection') or {}).get('target')


def target_ocr_lines(ocr, target):
    name = normalise_text(target['name'])
    return [line for line in ocr.get('lines', [])
            if line.get('confidence', 0) >= .8 and normalise_text(line.get('text', '')) == name
            and len(line.get('polygon', [])) == 4]


def confirmed_target(observation):
    if 'detection' in observation:
        return observation['detection'].get('selected') is not None
    ocr = observation.get('ocr') or {}
    selection = ocr.get('target_selection') or {}
    if selection.get('status') != 'target_found':
        return False
    target = observation_target(observation)
    return target is None or (
        selection.get('recognized_id') == target['id'] and bool(target_ocr_lines(ocr, target)))


def motion_for_box(motion, observation):
    height = observation['geometry'].get('assumed_box_dimensions_cm',(10.5,3.4,2.5))[2]
    delta=height-2.5
    if not delta:
        return motion
    region=motion['grasp_region']
    floor=motion['minimum_nominal_pad_height_cm']
    return {**motion, 'box_height_cm':height, 'grasp_region':{
        **region,
        'tcp_height_target_cm':round(region['tcp_height_target_cm']+delta,4),
        'tcp_height_range_cm':[max(floor,round(value+delta,4)) for value in region['tcp_height_range_cm']],
    }}
