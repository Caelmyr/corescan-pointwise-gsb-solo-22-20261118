"""封样工业试件检验的纯领域逻辑。

两腔共用第一粉比例 p∈[0,1]，左/右腔装填率 t_L、t_R∈[0,1] 且 t_L+t_R=1。
台架校准读数（原强度均值除100）满足：
    低档 a = t(2-p)      高档 b = t(1+p)
本模块只做数值推理，不依赖 Flask，便于独立测试。所有解释集合按容差 eps 判定。
"""
from copy import deepcopy
import numpy as np

LEVELS = ('low', 'high')
CAVITIES = ('left', 'right')
BOX_KINDS = ('left', 'right', 'marker1', 'marker2')
DEFAULT_TOLERANCE = 1e-6


class SealedError(ValueError):
    pass


def validate_bounds(bounds, shape, label):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 6:
        raise SealedError(label + '框必须是[z0,z1,y0,y1,x0,x1]六个整数')
    out = []
    for axis in range(3):
        lo = bounds[axis * 2]
        hi = bounds[axis * 2 + 1]
        if not isinstance(lo, int) or not isinstance(hi, int) or isinstance(lo, bool):
            raise SealedError(label + '框坐标必须是整数')
        if lo < 0 or hi <= lo or hi > shape[axis]:
            raise SealedError(label + '框越界或顺序错误（右端不含）')
        out.extend([lo, hi])
    return out


def read_box(data, valid, bounds):
    """沿用局部体积统计：小框完整有效时读全部有效体素的原强度均值。"""
    slices = tuple(slice(bounds[a * 2], bounds[a * 2 + 1]) for a in range(3))
    box_data = np.asarray(data)[slices]
    box_valid = np.asarray(valid)[slices]
    total = int(box_valid.size)
    good = int(box_valid.sum())
    complete = bool(good == total)
    record = {
        'bounds': list(bounds),
        'complete': complete,
        'valid_voxels': good,
        'total_voxels': total,
        'raw_code': None,
        'reading': None,
    }
    if complete:
        raw = float(box_data.astype(np.float64).mean())
        record['raw_code'] = raw
        record['reading'] = raw / 100.0
    else:
        present = box_data[box_valid]
        if present.size:
            record['partial_raw_code'] = float(present.mean())
    return record


def grids_compatible(left_record, right_record):
    if list(left_record['shape']) != list(right_record['shape']):
        return False, '两档体数据形状不同'
    for field in ('spacing', 'origin'):
        if not np.allclose(left_record['meta'][field], right_record['meta'][field], atol=1e-8, rtol=0):
            return False, '两档体数据' + field + '不一致，未对到同一网格'
    return True, ''


# ---------------------------------------------------------------- 单腔约束

def _clip01(value, eps):
    return min(1.0, max(0.0, value))


def cavity_constraint(readings, cavity, eps):
    """由一个腔的可用读数生成 (p,t) 约束。

    返回 type: point / function / free / infeasible。
    function 给出 t(p) 形式（low: a/(2-p)，high: b/(1+p)，zero: 0）及可行 p 区间。
    """
    a = readings.get('low')
    b = readings.get('high')
    result = {'cavity': cavity, 'available': [lv for lv in LEVELS if readings.get(lv) is not None],
              'type': 'free', 'reason': ''}
    if a is None and b is None:
        result.update(type='free', p_min=0.0, p_max=1.0)
        return result

    def sane(value, tag):
        if value < -eps or value > 2.0 + eps:
            return False, tag + '读数' + ('%.6f' % value) + '超出可解释区间[0,2]'
        return True, ''

    if a is not None:
        ok, why = sane(a, '低档')
        if not ok:
            result.update(type='infeasible', reason=why)
            return result
        if a < 0:
            a = 0.0
    if b is not None:
        ok, why = sane(b, '高档')
        if not ok:
            result.update(type='infeasible', reason=why)
            return result
        if b < 0:
            b = 0.0

    if a is not None and b is not None:
        if a <= eps and b <= eps:
            # t(2-p)=0 且 t(1+p)=0，两系数恒正，故 t=0；p 自由。
            result.update(type='function', form='zero', param=0.0, p_min=0.0, p_max=1.0)
            return result
        p_star = (2.0 * b - a) / (a + b)
        if p_star < -eps or p_star > 1.0 + eps:
            result.update(type='infeasible', reason='两档联立得到 p=%.6f，超出[0,1]' % p_star)
            return result
        t_star = a / (2.0 - p_star)
        if t_star < -eps or t_star > 1.0 + eps:
            result.update(type='infeasible', reason='两档联立得到装填率 %.6f，超出[0,1]' % t_star)
            return result
        p_star = _clip01(p_star, eps)
        t_star = _clip01(t_star, eps)
        result.update(type='point', point={'p': p_star, 't': t_star})
        return result

    if a is not None:
        p_max = min(1.0, 2.0 - a)
        if p_max < -eps:
            result.update(type='infeasible', reason='低档读数 %.6f 超过理论上限2' % a)
            return result
        if a <= eps:
            result.update(type='function', form='zero', param=0.0, p_min=0.0, p_max=1.0)
            return result
        result.update(type='function', form='low', param=a, p_min=0.0, p_max=max(0.0, p_max))
        return result

    # 仅高档
    p_min = max(0.0, b - 1.0)
    if b > 2.0 + eps:
        result.update(type='infeasible', reason='高档读数 %.6f 超过理论上限2' % b)
        return result
    if b <= eps:
        result.update(type='function', form='zero', param=0.0, p_min=0.0, p_max=1.0)
        return result
    result.update(type='function', form='high', param=b, p_min=p_min, p_max=1.0)
    return result


def _eval_form(form, param, p):
    if form == 'low':
        return param / (2.0 - p)
    if form == 'high':
        return param / (1.0 + p)
    return 0.0


def _term_poly(form, param):
    """有理项 N(p)/D(p)，系数按 p 升幂返回。"""
    if form == 'low':
        return [param], [2.0, -1.0]
    if form == 'high':
        return [param], [1.0, 1.0]
    return [0.0], [1.0]


def _poly_add(c1, c2):
    n = max(len(c1), len(c2))
    return [(c1[i] if i < len(c1) else 0.0) + (c2[i] if i < len(c2) else 0.0) for i in range(n)]


def _poly_mul(c1, c2):
    out = [0.0] * (len(c1) + len(c2) - 1)
    for i, v1 in enumerate(c1):
        for j, v2 in enumerate(c2):
            out[i + j] += v1 * v2
    return out


def _poly_sub(c1, c2):
    return _poly_add(c1, [-v for v in c2])


def _real_roots(coeffs, eps):
    """升幂系数求实根；恒等式返回 None，无实根返回 []。"""
    coeffs = list(coeffs)
    while len(coeffs) > 1 and abs(coeffs[-1]) <= eps:
        coeffs.pop()
    if len(coeffs) == 1:
        return None if abs(coeffs[0]) <= eps else []
    roots = np.roots(coeffs[::-1])
    out = []
    for root in roots:
        if abs(root.imag) <= max(eps ** 0.5, 1e-12) and np.isfinite(root.real):
            out.append(float(root.real))
    return sorted(out)


def _function_view(con):
    if con['type'] == 'free':
        return {'form': 'free'}
    if con['type'] == 'function':
        return {'form': con['form'], 'param': con['param']}
    return {'form': 'point', 'point': con['point']}


def solve_joint(constraints, readings, eps):
    """求同时解释两腔全部可用读数、且 t_L+t_R=1 的全部 (p,t_L,t_R)。"""
    cl, cr = constraints['left'], constraints['right']
    if cl['type'] == 'infeasible' or cr['type'] == 'infeasible':
        bad = cl if cl['type'] == 'infeasible' else cr
        return {'kind': 'empty', 'solutions': [], 'continuous': None,
                'reason': bad['cavity'] + '腔自身无解：' + bad['reason']}

    def point_solution(p, t_l, t_r):
        p = _clip01(p, eps)
        t_l = _clip01(t_l, eps)
        t_r = _clip01(t_r, eps)
        if abs(t_l + t_r - 1.0) > eps:
            return None
        return {'p': p, 't_left': t_l, 't_right': t_r}

    # 两个点约束
    if cl['type'] == 'point' and cr['type'] == 'point':
        pl, tl = cl['point']['p'], cl['point']['t']
        pr, tr = cr['point']['p'], cr['point']['t']
        if abs(pl - pr) > eps or abs(tl + tr - 1.0) > eps:
            return {'kind': 'empty', 'solutions': [], 'continuous': None,
                    'reason': '两腔各自联立结果不能共存（p 或装填率总和冲突）'}
        return {'kind': 'unique', 'solutions': [point_solution(pl, tl, tr)], 'continuous': None,
                'reason': ''}

    # 点 + 函数/自由
    point_side = 'left' if cl['type'] == 'point' else ('right' if cr['type'] == 'point' else None)
    if point_side:
        pc = cl if point_side == 'left' else cr
        oc = cr if point_side == 'left' else cl
        p0, t0 = pc['point']['p'], pc['point']['t']
        if oc['type'] == 'free':
            t_other = 1.0 - t0
            sol = point_solution(p0, t0, t_other) if point_side == 'left' else point_solution(p0, t_other, t0)
            return {'kind': 'unique', 'solutions': [sol], 'continuous': None, 'reason': ''}
        if p0 < oc['p_min'] - eps or p0 > oc['p_max'] + eps:
            return {'kind': 'empty', 'solutions': [], 'continuous': None,
                    'reason': '点约束的 p 落在另一腔可行区间外'}
        t_other = _eval_form(oc['form'], oc['param'], p0)
        if point_side == 'left':
            sol = point_solution(p0, t0, t_other)
        else:
            sol = point_solution(p0, t_other, t0)
        if sol is None:
            return {'kind': 'empty', 'solutions': [], 'continuous': None,
                    'reason': '代入共同 p 后装填率总和不等于1'}
        return {'kind': 'unique', 'solutions': [sol], 'continuous': None, 'reason': ''}

    # 余下都是 function / free
    p_min = max(cl['p_min'], cr['p_min'])
    p_max = min(cl['p_max'], cr['p_max'])
    if p_min > p_max + eps:
        return {'kind': 'empty', 'solutions': [], 'continuous': None,
                'reason': '两腔可行 p 区间不相交'}
    p_min = max(0.0, p_min)
    p_max = min(1.0, p_max)
    interval = [p_min, p_max]

    if cl['type'] == 'free' or cr['type'] == 'free':
        # 自由腔吸收余下装填率；另一腔在区间内恒有 t∈[0,1]，故整段都是解。
        return _continuous(cl, cr, interval, eps, reason='一个腔没有可用读数，p 在区间内连续可取')

    n1, d1 = _term_poly(cl['form'], cl['param'])
    n2, d2 = _term_poly(cr['form'], cr['param'])
    # N1*D2 + N2*D1 - D1*D2 = 0
    coeffs = _poly_sub(_poly_add(_poly_mul(n1, d2), _poly_mul(n2, d1)), _poly_mul(d1, d2))
    roots = _real_roots(coeffs, eps)
    if roots is None:
        return _continuous(cl, cr, interval, eps, reason='两腔方程在区间上恒等，解连续')

    solutions = []
    root_eps = max(eps, 1e-9)
    for p in roots:
        if p < p_min - root_eps or p > p_max + root_eps:
            continue
        p = min(p_max, max(p_min, p))
        t_l = _eval_form(cl['form'], cl['param'], p)
        t_r = _eval_form(cr['form'], cr['param'], p)
        if t_l < -root_eps or t_l > 1 + root_eps or t_r < -root_eps or t_r > 1 + root_eps:
            continue
        if abs(t_l + t_r - 1.0) > root_eps:
            continue
        solutions.append({'p': _clip01(p, root_eps), 't_left': _clip01(t_l, root_eps), 't_right': _clip01(t_r, root_eps)})
    deduped = []
    for sol in solutions:
        if not any(abs(sol['p'] - old['p']) <= root_eps for old in deduped):
            deduped.append(sol)
    if not deduped:
        return {'kind': 'empty', 'solutions': [], 'continuous': None,
                'reason': '可行 p 区间内没有满足 t_L+t_R=1 的解'}
    kind = 'unique' if len(deduped) == 1 else 'multiple'
    return {'kind': kind, 'solutions': deduped, 'continuous': None, 'reason': ''}


def _continuous(cl, cr, interval, eps, reason):
    def endpoint(p):
        t_l = None if cl['type'] == 'free' else _eval_form(cl['form'], cl['param'], p)
        t_r = None if cr['type'] == 'free' else _eval_form(cr['form'], cr['param'], p)
        return {'p': p,
                't_left': None if t_l is None else _clip01(t_l, eps),
                't_right': None if t_r is None else _clip01(t_r, eps)}
    return {
        'kind': 'continuous',
        'solutions': [],
        'continuous': {
            'p_interval': interval,
            't_left': _function_view(cl),
            't_right': _function_view(cr),
            'endpoint_solutions': [endpoint(interval[0]), endpoint(interval[1])],
        },
        'reason': reason,
    }


# ---------------------------------------------------------------- 单档合理性

def level_assessment(readings, eps):
    """只看单个档位、两腔读数都在时，按 t_L+t_R=1 反推该档解释。"""
    out = {}
    for level in LEVELS:
        a_l = readings['left'].get(level)
        a_r = readings['right'].get(level)
        entry = {'level': level, 'status': 'incomplete', 'plausible': False, 'implied': None, 'reason': ''}
        if a_l is None or a_r is None:
            entry['reason'] = '存在留缺小框，无法单档完整核验'
            out[level] = entry
            continue
        s = a_l + a_r
        if level == 'low':
            p = 2.0 - s
            denom = s
        else:
            p = s - 1.0
            denom = s
        if denom <= eps:
            entry.update(status='infeasible', reason='两腔读数均为0，但称重总和 t_L+t_R=1 不可能无读数')
            out[level] = entry
            continue
        t_l = a_l / denom
        t_r = a_r / denom
        if p < -eps or p > 1 + eps or min(t_l, t_r) < -eps or max(t_l, t_r) > 1 + eps:
            entry.update(status='infeasible',
                         reason='单档反推 p=%.6f、t_L=%.6f、t_R=%.6f 超出[0,1]' % (p, t_l, t_r))
            out[level] = entry
            continue
        entry.update(status='plausible', plausible=True,
                     implied={'p': _clip01(p, eps), 't_left': _clip01(t_l, eps), 't_right': _clip01(t_r, eps)})
        out[level] = entry
    return out


def analyze(readings, eps=DEFAULT_TOLERANCE):
    """readings: {cavity: {level: reading_or_None}}；返回完整分析结构。"""
    constraints = {c: cavity_constraint(readings[c], c, eps) for c in CAVITIES}
    joint = solve_joint(constraints, readings, eps)
    levels = level_assessment(readings, eps)
    complete_levels = [lv for lv in LEVELS if levels[lv]['status'] != 'incomplete']
    contradiction = (
        joint['kind'] == 'empty'
        and bool(complete_levels)
        and all(levels[lv]['plausible'] for lv in complete_levels)
    )
    if joint['kind'] == 'unique':
        status = 'determined'
    elif joint['kind'] == 'empty':
        status = 'infeasible'
    else:
        status = 'ambiguous_continuous' if joint['kind'] == 'continuous' else 'ambiguous_discrete'
    return {
        'tolerance': eps,
        'readings': deepcopy(readings),
        'constraints': constraints,
        'per_level': levels,
        'joint': joint,
        'status': status,
        'single_level_plausible_but_joint_impossible': contradiction,
    }


# ---------------------------------------------------------------- 回证合查

def _p_set_for_cavity(original_readings, t_value, eps):
    """给定回体实读装填率 t，求与该腔原读数相容的 p 集合（点或[0,1]区间或空）。"""
    p_low, p_high = 0.0, 1.0
    point = None
    a = original_readings.get('low')
    b = original_readings.get('high')
    if a is None and b is None:
        return {'kind': 'interval', 'p_min': 0.0, 'p_max': 1.0, 'reason': '原片该腔无读数，不约束 p'}
    zero_t = abs(t_value) <= eps
    if a is not None:
        if zero_t:
            if a > eps:
                return {'kind': 'empty', 'reason': '回读 t=0 与原低档读数 %.6f 冲突' % a}
        else:
            point = 2.0 - a / t_value
    if b is not None:
        if zero_t:
            if b > eps:
                return {'kind': 'empty', 'reason': '回读 t=0 与原高档读数 %.6f 冲突' % b}
        else:
            p_from_b = b / t_value - 1.0
            if point is None:
                point = p_from_b
            elif abs(point - p_from_b) > eps:
                return {'kind': 'empty',
                        'reason': '原低/高档读数在该装填率下要求不同 p（%.6f vs %.6f）' % (point, p_from_b)}
    if point is None:
        return {'kind': 'interval', 'p_min': p_low, 'p_max': p_high, 'reason': '零装填率与原零读数相容，p 自由'}
    if point < -eps or point > 1.0 + eps:
        return {'kind': 'empty', 'reason': '相容 p=%.6f 超出[0,1]' % point}
    return {'kind': 'point', 'point': _clip01(point, eps), 'p_min': _clip01(point, eps), 'p_max': _clip01(point, eps)}


def _intersect_p_sets(left_set, right_set, eps):
    lo = max(left_set['p_min'], right_set['p_min'])
    hi = min(left_set['p_max'], right_set['p_max'])
    if lo > hi + eps:
        return {'kind': 'empty', 'reason': '两腔各自可取，但来自不同解释，没有共同粉比例'}
    if hi - lo <= eps:
        p = (lo + hi) / 2.0
        # 点集还要确认两边都接受该点
        if left_set['kind'] == 'point' and abs(left_set['point'] - p) > eps:
            return {'kind': 'empty', 'reason': '左右腔要求的 p 不一致'}
        if right_set['kind'] == 'point' and abs(right_set['point'] - p) > eps:
            return {'kind': 'empty', 'reason': '左右腔要求的 p 不一致'}
        return {'kind': 'point', 'point': _clip01(p, eps)}
    return {'kind': 'interval', 'p_min': lo, 'p_max': hi}


def joint_return_check(analysis, return_readings, eps):
    """回体两腔装填率实读后，与原解释合查。

    return_readings: {'left': t 或 None, 'right': t 或 None}
    """
    result = {'eligible': True, 'blockers': [], 'outcome': 'not_checked', 'signed': False,
              'shared_p': None, 'p_sets': None, 'reason': ''}
    for cavity in CAVITIES:
        value = return_readings.get(cavity)
        if value is None:
            result['eligible'] = False
            result['blockers'].append(cavity + '腔回体小框未完整见到，装填率留缺')
        elif value < -eps or value > 1.0 + eps:
            result['eligible'] = False
            result['blockers'].append(cavity + '腔回读装填率 %.6f 超出[0,1]' % value)
    if not result['eligible']:
        result['outcome'] = 'blocked'
        result['reason'] = '资格不齐，不合查、不签字'
        return result

    t_l = _clip01(return_readings['left'], eps)
    t_r = _clip01(return_readings['right'], eps)
    if abs(t_l + t_r - 1.0) > eps:
        result.update(outcome='rejected', reason='两腔回读装填率总和 %.6f 不等于称重约束1' % (t_l + t_r))
        return result

    original = analysis['readings']
    p_left = _p_set_for_cavity(original['left'], t_l, eps)
    p_right = _p_set_for_cavity(original['right'], t_r, eps)
    result['p_sets'] = {'left': p_left, 'right': p_right}
    if p_left['kind'] == 'empty' or p_right['kind'] == 'empty':
        why = p_left['reason'] if p_left['kind'] == 'empty' else p_right['reason']
        result.update(outcome='rejected', reason='找不到共同原解释：' + why)
        return result
    shared = _intersect_p_sets(p_left, p_right, eps)
    if shared['kind'] == 'empty':
        result.update(outcome='rejected', reason=shared['reason'] + '；旧原证不被回件改写')
        return result
    if shared['kind'] == 'interval':
        result.update(outcome='pending', shared_p=None,
                      reason='共用粉比例仍有连续/多个可能（%.6f 至 %.6f），待证不签' % (shared['p_min'], shared['p_max']))
        return result
    p = shared['point']
    # 最后一道防线：该共同解必须确实落在原联合解释集合内。
    if not _membership(analysis['joint'], p, t_l, t_r, eps):
        result.update(outcome='rejected', reason='共同 p 不在原片联合解释集合内，不签')
        return result
    result.update(outcome='confirmed', signed=True, shared_p=p,
                  reason='两份证据共用唯一粉比例 p=%.6f，确证' % p)
    return result


def _membership(joint, p, t_l, t_r, eps):
    if joint['kind'] in ('unique', 'multiple'):
        return any(abs(sol['p'] - p) <= eps and abs(sol['t_left'] - t_l) <= eps
                   and abs(sol['t_right'] - t_r) <= eps for sol in joint['solutions'])
    if joint['kind'] == 'continuous':
        cont = joint['continuous']
        lo, hi = cont['p_interval']
        if p < lo - eps or p > hi + eps:
            return False
        for side, t in (('t_left', t_l), ('t_right', t_r)):
            view = cont[side]
            if view['form'] == 'free':
                continue
            if view['form'] == 'point':
                if abs(view['point']['t'] - t) > eps:
                    return False
            else:
                if abs(_eval_form(view['form'], view['param'], p) - t) > eps:
                    return False
        return True
    return False
