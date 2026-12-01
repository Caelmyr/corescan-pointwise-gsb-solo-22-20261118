"""探头巡检装夹卡：沿铸件孔道折线评估球头扫掠范围。

全部几何以物理毫米表达；体素网格只用于把毫米位置映射回实测数据。
实体/空腔由灰度界限在有效支持内区分；未测到的体素（无效支持或网格外）
单独计为缺证，不与实体碰壁混算。
"""
import math
import time
import uuid
import numpy as np
from scipy import ndimage
from .core import InputError, number, png_bytes, npy_bytes

MAX_CANDIDATES = 8
MAX_POINTS = 256
MAX_SAMPLES = 4000
INTERVAL_CAP = 200
AXES = ('z', 'y', 'x')
SETUPS = ('axial', 'articulated')
SETUP_LABELS = {'axial': '轴向快装夹具 · 细探头', 'articulated': '横移跟弯夹具 · 大探头'}
TOL = 1e-6


def finite_vector(value, label, size=3):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise InputError(label + '长度不正确')
    return [number(item, label) for item in value]


def window(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise InputError(label + '需要[z0,z1,y0,y1,x0,x1]六个毫米边界')
    bounds = [number(item, label + '边界') for item in value]
    for axis in range(3):
        if bounds[axis * 2] >= bounds[axis * 2 + 1]:
            raise InputError(label + '的' + AXES[axis] + '范围下界必须小于上界')
    return bounds


def inside_window(point, bounds):
    return all(bounds[a * 2] - TOL <= point[a] <= bounds[a * 2 + 1] + TOL for a in range(3))


def polyline(value, label):
    if not isinstance(value, list) or not (2 <= len(value) <= MAX_POINTS):
        raise InputError(label + '需要2至' + str(MAX_POINTS) + '个折线点')
    points = [np.asarray(finite_vector(item, label + '折线点'), dtype=float) for item in value]
    for a, b in zip(points[:-1], points[1:]):
        if np.linalg.norm(b - a) <= TOL:
            raise InputError(label + '存在重合的相邻折线点')
    return points


def axial_check(points, label):
    """轴向夹具只允许沿一个体素轴进给：另外两个坐标必须恒定，进给轴单调。"""
    spread = np.ptp(np.asarray(points), axis=0)
    travel = int(np.argmax(spread))
    fixed = [a for a in range(3) if a != travel]
    for axis in fixed:
        if spread[axis] > 1e-5:
            raise InputError(label + '不是纯轴向折线：' + AXES[axis] + '坐标发生横移')
    coord = [p[travel] for p in points]
    if any(abs(b - a) <= TOL for a, b in zip(coord[:-1], coord[1:])):
        raise InputError(label + '进给轴坐标不能停留')
    if not (all(b > a for a, b in zip(coord[:-1], coord[1:])) or
            all(b < a for a, b in zip(coord[:-1], coord[1:]))):
        raise InputError(label + '进给轴必须单调，不能往返')
    return AXES[travel]


def path_metrics(points, spacing):
    # points 已经是物理毫米坐标，spacing 仅用于兼容签名与文档。
    physical = [np.asarray(p, dtype=float) for p in points]
    segment = [float(np.linalg.norm(b - a)) for a, b in zip(physical[:-1], physical[1:])]
    length = sum(segment)
    net = physical[-1] - physical[0]
    # 主导轴按各轴实际累计进给量判定，避免弯曲折线在净位移轴上被误判。
    traveled = np.zeros(3)
    for a, b in zip(physical[:-1], physical[1:]):
        traveled += np.abs(b - a)
    principal = int(np.argmax(traveled))
    lateral = length - traveled[principal]
    return {'path_length_mm': length,
            'net_travel_mm': [float(net[a]) for a in range(3)],
            'principal_axis': AXES[principal],
            'lateral_motion_mm': max(0.0, lateral)}


def _sample_centers(points, spacing, step_mm):
    # 输入点已是物理毫米坐标；spacing 不参与长度换算。
    centers, arc = [], [0.0]
    total = 0.0
    for a, b in zip(points[:-1], points[1:]):
        seg_len = float(np.linalg.norm(b - a))
        count = max(1, int(math.ceil(seg_len / step_mm)))
        for k in range(count):
            centers.append(a + (b - a) * (k / count))
            total += seg_len / count
            arc.append(total)
    centers.append(np.asarray(points[-1], dtype=float))
    return centers, arc


def _intervals(arc, flags):
    runs, start = [], None
    for i, flagged in enumerate(flags):
        if flagged and start is None:
            start = i
        if not flagged and start is not None:
            runs.append([float(arc[start]), float(arc[i - 1])])
            start = None
    if start is not None:
        runs.append([float(arc[start]), float(arc[-1])])
    truncated = len(runs) > INTERVAL_CAP
    return runs[:INTERVAL_CAP], truncated


def evaluate_path(data, valid, meta, raw_points, radius_mm, threshold, step_mm=None, offset_mm=None):
    """对一条折线做完整球头扫掠评估，返回报告、中心线条目和三套同网格掩膜。"""
    spacing = np.asarray(meta['spacing'], dtype=float)
    origin = np.asarray(meta['origin'], dtype=float)
    shape = np.asarray(data.shape)
    radius = number(radius_mm, '探头半径mm', 1e-5, 50)
    threshold = number(threshold, '灰度界限')
    if step_mm is None:
        step_mm = float(np.min(spacing)) * 0.5
    step = number(step_mm, '采样步长mm', 1e-4, 50)
    base = [np.asarray(p, dtype=float) for p in raw_points]
    shift = np.zeros(3) if offset_mm is None else np.asarray(finite_vector(offset_mm, '复验偏移'), dtype=float)
    points = [p + shift for p in base]

    centers, arc = _sample_centers(points, spacing, step)
    if len(centers) > MAX_SAMPLES:
        raise InputError('折线采样点超过' + str(MAX_SAMPLES) + '，请减少折点或放大步长')

    solid = (np.asarray(data) >= threshold) & np.asarray(valid, bool)
    swept = np.zeros(data.shape, dtype=bool)
    solid_hit_mask = np.zeros(data.shape, dtype=bool)
    missing_mask = np.zeros(data.shape, dtype=bool)
    ext = np.ceil(radius / spacing).astype(int)
    voxel_volume = float(np.prod(spacing))

    # 补充读数：到最近实体/最近无效支持的物理距离，仅作余量参考，碰撞仍以球测为准。
    solid_distance = ndimage.distance_transform_edt(~solid, sampling=spacing)
    invalid_distance = ndimage.distance_transform_edt(np.asarray(valid, bool), sampling=spacing)

    rows, solid_flags, missing_flags, outside_flags = [], [], [], []
    for s_mm, center_mm in zip(arc, centers):
        idx = (center_mm - origin) / spacing
        lo = np.floor(idx - ext).astype(int)
        hi = np.floor(idx + ext).astype(int)
        in_grid = not (np.any(lo < 0) or np.any(hi >= shape))
        clo = np.maximum(lo, 0)
        chi = np.minimum(hi + 1, shape)
        grids = np.meshgrid(*[np.arange(clo[a], chi[a]) for a in range(3)], indexing='ij')
        local_distance = np.sqrt(sum(((grids[a] - idx[a]) * spacing[a]) ** 2 for a in range(3)))
        ball = local_distance <= radius + 1e-9
        local_solid = solid[clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]]
        local_valid = np.asarray(valid, bool)[clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]]
        ball_solid = bool(np.any(local_solid & ball))
        ball_invalid = bool(np.any(~local_valid & ball))
        ball_missing = ball_invalid or not in_grid
        if ball.any():
            region = swept[clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]]
            region |= ball
            solid_hit_mask[clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]] |= ball & local_solid
            missing_mask[clo[0]:chi[0], clo[1]:chi[1], clo[2]:chi[2]] |= ball & ~local_valid
        if not in_grid:
            missing_mask[tuple(np.clip(np.round(idx).astype(int), 0, shape - 1))] = True
        clearance = float(ndimage.map_coordinates(solid_distance, idx.reshape(3, 1), order=1, mode='constant', cval=np.inf, prefilter=False)[0]) if in_grid else None
        nearest_missing = float(ndimage.map_coordinates(invalid_distance, idx.reshape(3, 1), order=1, mode='constant', cval=np.inf, prefilter=False)[0]) if in_grid else None
        rows.append({'distance_mm': float(s_mm),
                     'z_mm': float(center_mm[0]), 'y_mm': float(center_mm[1]), 'x_mm': float(center_mm[2]),
                     'in_grid': bool(in_grid), 'solid_contact': ball_solid, 'missing_evidence': ball_missing,
                     'clearance_to_solid_mm': None if clearance is None or not math.isfinite(clearance) else clearance,
                     'nearest_missing_mm': None if nearest_missing is None or not math.isfinite(nearest_missing) else nearest_missing})
        solid_flags.append(ball_solid)
        missing_flags.append(ball_missing)
        outside_flags.append(not in_grid)

    solid_intervals, solid_truncated = _intervals(arc, solid_flags)
    missing_intervals, missing_truncated = _intervals(arc, missing_flags)
    clearances = [r['clearance_to_solid_mm'] for r in rows if r['clearance_to_solid_mm'] is not None]
    metrics = path_metrics(points, spacing)
    report = {'radius_mm': radius, 'gray_threshold': threshold, 'sample_step_mm': step,
              'sample_count': len(centers), 'offset_mm': [float(x) for x in shift],
              'path_length_mm': metrics['path_length_mm'], 'lateral_motion_mm': metrics['lateral_motion_mm'],
              'principal_axis': metrics['principal_axis'], 'net_travel_mm': metrics['net_travel_mm'],
              'solid_contact_samples': int(sum(solid_flags)),
              'missing_evidence_samples': int(sum(missing_flags)),
              'outside_grid_samples': int(sum(outside_flags)),
              'swept_voxels': int(swept.sum()),
              'solid_voxels_in_sweep': int(solid_hit_mask.sum()),
              'missing_voxels_in_sweep': int(missing_mask.sum()),
              'swept_volume_mm3': float(swept.sum()) * voxel_volume,
              'solid_volume_mm3': float(solid_hit_mask.sum()) * voxel_volume,
              'missing_volume_mm3': float(missing_mask.sum()) * voxel_volume,
              'min_clearance_mm': min(clearances) if clearances else None,
              'solid_intervals_mm': solid_intervals, 'missing_intervals_mm': missing_intervals,
              'interval_truncated': solid_truncated or missing_truncated,
              'verdict': 'blocked' if any(solid_flags) else 'clear_of_solid',
              'has_missing_evidence': bool(any(missing_flags))}
    return {'report': report, 'centerline': rows,
            'masks': {'swept': swept, 'solid_in_sweep': solid_hit_mask, 'missing_in_sweep': missing_mask}}


def parse_card(payload):
    """校验装夹卡参数并返回规范化结构（不含评估结果）。"""
    threshold = number(payload.get('gray_threshold'), '灰度界限')
    entry = window(payload.get('entry_window'), '入口允许范围')
    exit_window = window(payload.get('exit_window'), '出口允许范围')
    step = payload.get('sample_step_mm')
    configs = payload.get('setups')
    if not isinstance(configs, dict):
        raise InputError('需要两套夹具的setups配置')
    parsed = {}
    for key in SETUPS:
        conf = configs.get(key)
        if not isinstance(conf, dict):
            raise InputError(SETUP_LABELS[key] + '配置缺失')
        radius = number(conf.get('radius_mm'), SETUP_LABELS[key] + '半径mm', 1e-5, 50)
        raw_candidates = conf.get('candidates')
        if not isinstance(raw_candidates, list) or not (1 <= len(raw_candidates) <= MAX_CANDIDATES):
            raise InputError(SETUP_LABELS[key] + '需要1至' + str(MAX_CANDIDATES) + '条候选折线')
        candidates = []
        for index, raw in enumerate(raw_candidates):
            label = SETUP_LABELS[key] + '候选' + str(index + 1)
            points = polyline(raw, label)
            if key == 'axial':
                travel = axial_check(points, label)
            else:
                travel = None
            if not inside_window(points[0], entry):
                raise InputError(label + '起点不在入口允许范围内')
            if not inside_window(points[-1], exit_window):
                raise InputError(label + '终点不在出口允许范围内')
            candidates.append({'index': index, 'travel_axis': travel,
                               'points': [p.tolist() for p in points]})
        parsed[key] = {'radius_mm': radius, 'candidates': candidates}
    return {'gray_threshold': threshold, 'entry_window': entry, 'exit_window': exit_window,
            'sample_step_mm': None if step is None else number(step, '采样步长mm', 1e-4, 50),
            'setups': parsed}


def evaluate_card(spec, data, valid, meta):
    """对两套夹具的全部候选折线做评估；创建阶段不保留掩膜。"""
    result = {}
    for key in SETUPS:
        conf = spec['setups'][key]
        candidates = []
        for candidate in conf['candidates']:
            outcome = evaluate_path(data, valid, meta, candidate['points'], conf['radius_mm'],
                                    spec['gray_threshold'], spec['sample_step_mm'])
            candidates.append({'index': candidate['index'], 'travel_axis': candidate['travel_axis'],
                               'points': candidate['points'], 'report': outcome['report'],
                               'centerline': outcome['centerline']})
        feasible = any(c['report']['verdict'] == 'clear_of_solid' for c in candidates)
        result[key] = {'label': SETUP_LABELS[key], 'radius_mm': conf['radius_mm'],
                       'feasible': feasible, 'candidates': candidates}
    return result


def demo_template(volume_record):
    """合成铸件的示例装夹卡：两套夹具各含一条可行与一条碰壁候选。"""
    zs = [-11.0, -7.333333333333333, -3.6666666666666665, 0.0, 3.666666666666667, 7.333333333333333, 11.0]
    curved = [[z, 0.7 * math.cos(z / 6), 1.2 * math.sin(z / 7)] for z in zs]
    rough = [[-11.0, 0.7, 0.0], [-5.5, 0.95, 0.9], [0.0, 0.7, 1.2], [5.5, 0.4, 0.9], [11.0, 0.7, 0.0]]
    return {
        'name': '弯曲孔道探头巡检装夹卡',
        'gray_threshold': 0.6,
        'entry_window': [-12.925, -10.8, -3.0, 3.0, -4.0, 4.0],
        'exit_window': [10.8, 12.925, -3.0, 3.0, -4.0, 4.0],
        'setups': {
            'axial': {'radius_mm': 0.6, 'candidates': [
                [[-11.0, 0.0, 0.0], [11.0, 0.0, 0.0]],
                [[-11.0, 1.2, 1.2], [11.0, 1.2, 1.2]]]},
            'articulated': {'radius_mm': 1.6, 'candidates': [curved, rough]}}}


def new_card_id():
    return uuid.uuid4().hex


def stamp():
    return time.time()
