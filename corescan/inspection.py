"""封样检验的应用服务：读框、建原证、处置状态机、拆封回证合查。

状态纪律：
- 原证（original）建立后不可改写；任何后续动作只追加。
- 处置 disposition：sealed（原封）→ planned_break（计划拆，不能当已拆）
  → broken（实际拆过并完成回体入档）。只有 broken 才允许回证合查。
- 合查不通过或资格不齐时不签字，原证始终原样保留。
"""
import time
import uuid
from copy import deepcopy
import numpy as np

from .core import InputError
from . import sealed


def _box_spec(payload, shape):
    if not isinstance(payload, dict):
        raise InputError('小框定义必须是对象')
    bounds = sealed.validate_bounds(payload.get('bounds'), shape, '定位')
    return {'bounds': bounds, 'label': str(payload.get('label', ''))[:80]}


def _volume_brief(store, doc, vid):
    record = store.find(doc, vid)
    return {'id': record['id'], 'name': record['name'], 'shape': list(record['shape']),
            'meta': deepcopy(record['meta'])}


def create_inspection(store, doc, payload):
    """从同网格两档体数据与工卡小框建立封样原证。"""
    if not isinstance(payload, dict):
        raise InputError('参数需要JSON对象')
    eps = float(payload.get('tolerance', sealed.DEFAULT_TOLERANCE))
    if not (0 < eps < 0.1):
        raise InputError('容差须在(0,0.1)内')
    level_ids = payload.get('level_volume_ids')
    if not isinstance(level_ids, dict) or not all(k in level_ids for k in sealed.LEVELS):
        raise InputError('level_volume_ids 须含 low 与 high 两档体数据ID')
    boxes = payload.get('boxes')
    if not isinstance(boxes, dict) or not all(k in boxes for k in sealed.BOX_KINDS):
        raise InputError('boxes 须含 left、right、marker1、marker2 四个小框')
    name = str(payload.get('name', '封样工业试件检验'))[:120]

    records = {}
    briefs = {}
    for level in sealed.LEVELS:
        rec = store.find(doc, level_ids[level])
        records[level] = rec
        briefs[level] = _volume_brief(store, doc, level_ids[level])
    ok, why = sealed.grids_compatible(briefs['low'], briefs['high'])
    if not ok:
        raise InputError(why)
    shape = tuple(records['low']['shape'])

    box_specs = {kind: _box_spec(boxes[kind], shape) for kind in sealed.BOX_KINDS}
    readings = {c: {} for c in sealed.CAVITIES}
    box_results = {level: {} for level in sealed.LEVELS}
    for level in sealed.LEVELS:
        data, valid = store.arrays(records[level])
        for kind in sealed.BOX_KINDS:
            rec = sealed.read_box(data, valid, box_specs[kind]['bounds'])
            rec['kind'] = kind
            rec['label'] = box_specs[kind]['label']
            box_results[level][kind] = rec
            if kind in sealed.CAVITIES and rec['complete']:
                readings[kind][level] = rec['reading']

    analysis = sealed.analyze(readings, eps)
    inspection = {
        'id': uuid.uuid4().hex,
        'name': name,
        'created': time.time(),
        'tolerance': eps,
        'grid': {'shape': list(shape), 'meta': deepcopy(records['low']['meta'])},
        'level_volumes': briefs,
        'boxes': box_specs,
        'box_readings': box_results,
        'analysis': analysis,
        'original_snapshot_id': None,
        'disposition': {
            'state': 'sealed',
            'history': [{'state': 'sealed', 'time': time.time(), 'note': '原封原证建立'}],
        },
        'return_evidence': None,
        'return_check': None,
    }
    doc.setdefault('sealed_inspections', []).append(inspection)
    return inspection


def attach_snapshot(doc, inspection_id, snapshot_id):
    insp = _find(doc, inspection_id)
    if insp['original_snapshot_id'] is not None:
        raise InputError('原证快照已固定，不能改写')
    snap = next((s for s in doc['snapshots'] if s['id'] == snapshot_id), None)
    if snap is None:
        raise InputError('检查快照不存在')
    insp['original_snapshot_id'] = snapshot_id
    return insp


def plan_break(doc, inspection_id, note):
    """登记计划拆封：状态进入 planned_break，但试件仍按原封对待。"""
    insp = _find(doc, inspection_id)
    if insp['disposition']['state'] == 'broken':
        raise InputError('已实际拆封，不能再登记计划')
    insp['disposition']['state'] = 'planned_break'
    insp['disposition']['history'].append(
        {'state': 'planned_break', 'time': time.time(), 'note': str(note or '')[:500]})
    return insp


def _marker_match(original_box, data, valid, eps):
    rec = sealed.read_box(data, valid, original_box['bounds'])
    if not rec['complete']:
        rec['marker_verified'] = False
        rec['reason'] = '外标小框未在回体中完整见到'
        return rec
    original_raw = original_box.get('raw_code')
    if original_raw is None:
        # 原片外标本身不完整：无法按原位实值核实，只能确认框位完整。
        rec['marker_verified'] = False
        rec['reason'] = '原片外标未完整见到，无法按原标框核实同一原位置'
        return rec
    tolerance = max(eps * max(1.0, abs(original_raw)), 1e-6)
    rec['marker_verified'] = bool(abs(rec['raw_code'] - original_raw) <= tolerance)
    rec['original_raw_code'] = original_raw
    rec['reason'] = '' if rec['marker_verified'] else \
        '外标原位均值 %.6f 与原片 %.6f 不一致' % (rec['raw_code'], original_raw)
    return rec


def register_return(store, doc, inspection_id, payload):
    """实际拆封后，从原夹具同网格回体收独立新体并做资格核验与合查。"""
    insp = _find(doc, inspection_id)
    state = insp['disposition']['state']
    if state != 'broken':
        raise InputError('只有实际拆封（broken）后才能登记回体；计划拆不能当已拆')
    if not isinstance(payload, dict):
        raise InputError('参数需要JSON对象')
    return_id = payload.get('return_volume_id')
    record = store.find(doc, return_id)
    data, valid = store.arrays(record)
    grid = insp['grid']
    if list(record['shape']) != grid['shape']:
        raise InputError('回体形状与原网格不同，无法按原标框核实')
    for field in ('spacing', 'origin'):
        if not np.allclose(record['meta'][field], grid['meta'][field], atol=1e-8, rtol=0):
            raise InputError('回体' + field + '与原网格不一致，可能错位')
    if record['id'] in (insp['level_volumes']['low']['id'], insp['level_volumes']['high']['id']):
        raise InputError('回体必须是拆封后的独立新体，不能复用原档体数据')

    eps = insp['tolerance']
    marker_results = {}
    for marker in ('marker1', 'marker2'):
        original_box = insp['box_readings']['low'][marker]
        marker_results[marker] = _marker_match(original_box, data, valid, eps)
    cavity_results = {}
    return_readings = {}
    for cavity in sealed.CAVITIES:
        rec = sealed.read_box(data, valid, insp['boxes'][cavity]['bounds'])
        rec['kind'] = cavity
        cavity_results[cavity] = rec
        if rec['complete']:
            # 给定校准档：实码除100直接读装填率，粉比例不影响。
            return_readings[cavity] = rec['reading']
        else:
            return_readings[cavity] = None

    markers_ok = all(marker_results[m]['marker_verified'] for m in ('marker1', 'marker2'))
    both_cavities = all(v is not None for v in return_readings.values())
    eligible = bool(markers_ok and both_cavities)

    evidence = {
        'id': uuid.uuid4().hex,
        'created': time.time(),
        'volume': _volume_brief(store, doc, return_id),
        'marker_checks': marker_results,
        'cavity_readings': cavity_results,
        'return_readings': return_readings,
        'markers_verified': markers_ok,
        'both_cavities_read': both_cavities,
        'eligible_for_joint_check': eligible,
    }
    check = None
    if eligible:
        check = sealed.joint_return_check(insp['analysis'], return_readings, eps)
    else:
        blockers = []
        if not markers_ok:
            blockers.append('两处外标未能按原标框完整核实同一原位置（错位或外标缺失）')
        if not both_cavities:
            blockers.append('回体两腔装填率未全部实读（缺腔或小框不完整）')
        check = {'eligible': False, 'blockers': blockers, 'outcome': 'blocked',
                 'signed': False, 'shared_p': None, 'p_sets': None,
                 'reason': '资格不齐，不合查、不签字；旧原证不被回件改写'}
    evidence['joint_check'] = check
    insp['return_evidence'] = evidence
    insp['return_check'] = check
    return insp


def mark_broken(doc, inspection_id, note):
    """确认实际拆封（一次性封片已拆）。"""
    insp = _find(doc, inspection_id)
    if insp['disposition']['state'] == 'broken':
        raise InputError('处置已登记为实际拆封')
    insp['disposition']['state'] = 'broken'
    insp['disposition']['history'].append(
        {'state': 'broken', 'time': time.time(),
         'note': '实际拆掉一次性封片；原封状态不再可交 ' + str(note or '')[:300]})
    return insp


def handover_sealed(doc, inspection_id, note):
    """整件原封连同待查配方交下一班；不拆封。"""
    insp = _find(doc, inspection_id)
    if insp['disposition']['state'] == 'broken':
        raise InputError('已拆封件不能按原封交接')
    insp['disposition']['history'].append(
        {'state': insp['disposition']['state'], 'time': time.time(),
         'note': '原封交接下一班，配方待查：' + str(note or '')[:300]})
    return insp


def _find(doc, inspection_id):
    insp = next((i for i in doc.get('sealed_inspections', []) if i['id'] == inspection_id), None)
    if insp is None:
        raise InputError('封样检验记录不存在')
    return insp
