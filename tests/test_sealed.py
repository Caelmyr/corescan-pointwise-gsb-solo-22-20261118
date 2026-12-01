"""封样检验领域逻辑的单元测试（python3 -m unittest discover 可运行）。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corescan import sealed as S


def both(p, t_l, t_r):
    """按校准公式构造两腔两档读数。"""
    return {
        'left': {'low': t_l * (2 - p), 'high': t_l * (1 + p)},
        'right': {'low': t_r * (2 - p), 'high': t_r * (1 + p)},
    }


class JointSolverTests(unittest.TestCase):
    def test_unique_full_readings(self):
        readings = both(0.6, 0.7, 0.3)
        out = S.analyze(readings)
        self.assertEqual(out['status'], 'determined')
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.6, places=8)
        self.assertAlmostEqual(sol['t_left'], 0.7, places=8)
        self.assertAlmostEqual(sol['t_right'], 0.3, places=8)
        for lv in S.LEVELS:
            self.assertTrue(out['per_level'][lv]['plausible'])
        self.assertFalse(out['single_level_plausible_but_joint_impossible'])

    def test_extreme_p_zero_and_one(self):
        for p in (0.0, 1.0):
            readings = both(p, 0.4, 0.6)
            out = S.analyze(readings)
            self.assertEqual(out['joint']['kind'], 'unique', out['joint'])
            self.assertAlmostEqual(out['joint']['solutions'][0]['p'], p, places=8)

    def test_low_only_two_forms_unique(self):
        # 1/(2-p)+0.5/(2-p)=1 -> p=0.5
        readings = {'left': {'low': 1.0}, 'right': {'low': 0.5}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'unique', out['joint'])
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.5, places=8)
        self.assertAlmostEqual(sol['t_left'], 1.0 / 1.5, places=8)
        self.assertAlmostEqual(sol['t_right'], 0.5 / 1.5, places=8)
        self.assertAlmostEqual(sol['t_left'] + sol['t_right'], 1.0, places=8)

    def test_low_only_first_bad_data_is_empty(self):
        # 左 a=1.4、右 a=1.0 要求 p=-0.4，区间内无解。
        readings = {'left': {'low': 1.4}, 'right': {'low': 1.0}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'empty', out['joint'])

    def test_high_only_unique(self):
        # 0.8/(1+p)+1/(1+p)=1 -> p=0.8
        readings = {'left': {'high': 0.8}, 'right': {'high': 1.0}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'unique', out['joint'])
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.8, places=8)
        self.assertAlmostEqual(sol['t_left'], 0.8 / 1.8, places=8)

    def test_mixed_levels_unique(self):
        # 左低 a=1.2、右高 b=0.3；区间内恰有一根 p=0.5。
        readings = {'left': {'low': 1.2}, 'right': {'high': 0.3}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'unique', out['joint'])
        sol = out['joint']['solutions'][0]
        p = sol['p']
        self.assertAlmostEqual(p, 0.5, places=8)
        self.assertAlmostEqual(1.2 / (2 - p) + 0.3 / (1 + p), 1.0, places=8)
        self.assertAlmostEqual(sol['t_left'] + sol['t_right'], 1.0, places=8)

    def test_point_plus_free_cavity(self):
        # 右腔全缺；左腔两档定死 p=0.5、tL=0.7。
        readings = {'left': {'low': 0.7 * 1.5, 'high': 0.7 * 1.5}, 'right': {}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'unique')
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.5, places=8)
        self.assertAlmostEqual(sol['t_left'], 0.7, places=8)
        self.assertAlmostEqual(sol['t_right'], 0.3, places=8)

    def test_continuous_interval_low_zero_with_right_binding_p(self):
        # 左腔低读数0 -> tL=0；右腔低读数2 -> p<=0，区间退化为点 p=0。
        readings = {'left': {'low': 0.0}, 'right': {'low': 2.0}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'unique', out['joint'])
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.0, places=8)
        self.assertAlmostEqual(sol['t_left'], 0.0, places=8)
        self.assertAlmostEqual(sol['t_right'], 1.0, places=8)

    def test_continuous_free_interval(self):
        # 仅右腔高档 b=1.5 -> p>=0.5；左腔自由吸收余下装填率，整段连续。
        readings = {'left': {'high': 1.5}, 'right': {}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'continuous', out['joint'])
        cont = out['joint']['continuous']
        self.assertAlmostEqual(cont['p_interval'][0], 0.5, places=8)
        self.assertAlmostEqual(cont['p_interval'][1], 1.0, places=8)
        # 左腔高档 b=1.5 是函数、右腔自由；端点 p=0.5 时 tL=1，tR 不被原片固定。
        first = cont['endpoint_solutions'][0]
        self.assertAlmostEqual(first['p'], 0.5, places=8)
        self.assertAlmostEqual(first['t_left'], 1.0, places=8)
        self.assertEqual(first['t_right'], None)
        self.assertEqual(out['status'], 'ambiguous_continuous')

    def test_single_level_plausible_but_joint_impossible(self):
        # 低和=1.8 -> p=0.2；高和=1.5 -> p=0.5。各档自洽，联合无解。
        readings = {
            'left': {'low': 0.9, 'high': 0.75},
            'right': {'low': 0.9, 'high': 0.75},
        }
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'empty')
        self.assertTrue(out['single_level_plausible_but_joint_impossible'])
        self.assertEqual(out['status'], 'infeasible')

    def test_missing_boxes_left_marked_none(self):
        readings = {'left': {}, 'right': {'low': 1.0, 'high': 1.0}}
        out = S.analyze(readings)
        self.assertIsNone(out['readings']['left'].get('low'))
        self.assertEqual(out['per_level']['low']['status'], 'incomplete')
        # 右腔点 p=0.5、tR=1/1.5；左自由吸收余下装填率。
        self.assertEqual(out['joint']['kind'], 'unique')
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.5, places=8)
        self.assertAlmostEqual(sol['t_right'], 1.0 / 1.5, places=8)
        self.assertAlmostEqual(sol['t_left'], 0.5 / 1.5, places=8)

    def test_reading_out_of_range_infeasible(self):
        readings = {'left': {'low': 2.5}, 'right': {'low': 0.5}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'empty')
        self.assertIn('超出', out['joint']['reason'])

    def test_mixed_levels_two_feasible_roots(self):
        # 左低 a=0.7、右高 b=0.7：p^2-p+0.1=0，两根 (1±sqrt(0.6))/2 均在[0,1]。
        want = sorted([(1 + 0.6 ** 0.5) / 2, (1 - 0.6 ** 0.5) / 2])
        readings = {'left': {'low': 0.7}, 'right': {'high': 0.7}}
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'multiple', out['joint'])
        self.assertEqual(out['status'], 'ambiguous_discrete')
        got = sorted(sol['p'] for sol in out['joint']['solutions'])
        self.assertEqual(len(got), 2)
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=8)
        for sol in out['joint']['solutions']:
            self.assertAlmostEqual(sol['t_left'] + sol['t_right'], 1.0, places=8)

    def test_zero_zero_readings_means_t_zero(self):
        # 左腔两档都0 -> tL=0；右腔 (1.5,1.5) 定 p=0.5、tR=1。
        readings = {
            'left': {'low': 0.0, 'high': 0.0},
            'right': {'low': 1.5, 'high': 1.5},
        }
        out = S.analyze(readings)
        self.assertEqual(out['joint']['kind'], 'unique', out['joint'])
        sol = out['joint']['solutions'][0]
        self.assertAlmostEqual(sol['t_left'], 0.0, places=8)
        self.assertAlmostEqual(sol['t_right'], 1.0, places=8)
        self.assertAlmostEqual(sol['p'], 0.5, places=8)

    def test_per_level_zero_sum_infeasible(self):
        readings = {
            'left': {'low': 0.0, 'high': 0.0},
            'right': {'low': 0.0, 'high': 0.0},
        }
        out = S.analyze(readings)
        self.assertEqual(out['per_level']['low']['status'], 'infeasible')
        self.assertEqual(out['joint']['kind'], 'empty')


class ReturnCheckTests(unittest.TestCase):
    def _case(self):
        return S.analyze(both(0.6, 0.7, 0.3))

    def test_confirmed_unique(self):
        analysis = self._case()
        out = S.joint_return_check(analysis, {'left': 0.7, 'right': 0.3}, 1e-6)
        self.assertTrue(out['signed'])
        self.assertEqual(out['outcome'], 'confirmed')
        self.assertAlmostEqual(out['shared_p'], 0.6, places=8)

    def test_pending_when_original_continuous(self):
        # 原片两腔都无可用读数 -> p 在[0,1]连续；回读后各自 p 集合仍都是区间。
        analysis = S.analyze({'left': {}, 'right': {}})
        self.assertEqual(analysis['joint']['kind'], 'continuous')
        out = S.joint_return_check(analysis, {'left': 0.4, 'right': 0.6}, 1e-6)
        self.assertEqual(out['outcome'], 'pending')
        self.assertFalse(out['signed'])

    def test_pending_zero_reading_interval(self):
        # 左腔原两档零读数且回读 tL=0 -> p 集合为区间；右腔原片无读数，仍待证。
        analysis = S.analyze({'left': {'low': 0.0, 'high': 0.0}, 'right': {}})
        out = S.joint_return_check(analysis, {'left': 0.0, 'right': 1.0}, 1e-6)
        self.assertEqual(out['outcome'], 'pending')
        self.assertFalse(out['signed'])

    def test_continuous_original_can_still_confirm_at_unique_p(self):
        # 原片右腔无读数（连续）；左腔高读数1.5，回读 tL=1 -> pL=0.5 唯一且属原集合。
        analysis = S.analyze({'left': {'high': 1.5}, 'right': {}})
        out = S.joint_return_check(analysis, {'left': 1.0, 'right': 0.0}, 1e-6)
        self.assertEqual(out['outcome'], 'confirmed', out)
        self.assertAlmostEqual(out['shared_p'], 0.5, places=8)

    def test_rejected_when_p_sets_disagree(self):
        analysis = self._case()
        out = S.joint_return_check(analysis, {'left': 0.8, 'right': 0.2}, 1e-6)
        self.assertEqual(out['outcome'], 'rejected')
        self.assertFalse(out['signed'])

    def test_blocked_when_cavity_missing(self):
        analysis = self._case()
        out = S.joint_return_check(analysis, {'left': 0.7, 'right': None}, 1e-6)
        self.assertEqual(out['outcome'], 'blocked')
        self.assertFalse(out['signed'])

    def test_rejected_when_sum_not_one(self):
        analysis = self._case()
        out = S.joint_return_check(analysis, {'left': 0.7, 'right': 0.4}, 1e-6)
        self.assertEqual(out['outcome'], 'rejected')
        self.assertFalse(out['signed'])

    def test_blocked_when_out_of_range(self):
        analysis = self._case()
        out = S.joint_return_check(analysis, {'left': 1.2, 'right': -0.2}, 1e-6)
        self.assertEqual(out['outcome'], 'blocked')

    def test_original_evidence_not_mutated_by_check(self):
        analysis = self._case()
        snapshot = str(analysis)
        S.joint_return_check(analysis, {'left': 0.8, 'right': 0.2}, 1e-6)
        self.assertEqual(str(analysis), snapshot)

    def test_return_p_set_contradiction(self):
        # 原片低-低联合唯一 p=0.5；回读 (0.5,0.5) 各自给 p 点 {0} 与 {1}，无共同解释。
        analysis = S.analyze({'left': {'low': 1.0}, 'right': {'low': 0.5}})
        out = S.joint_return_check(analysis, {'left': 0.5, 'right': 0.5}, 1e-6)
        self.assertEqual(out['p_sets']['left']['kind'], 'point')
        self.assertEqual(out['p_sets']['right']['kind'], 'point')
        self.assertEqual(out['outcome'], 'rejected')
        self.assertFalse(out['signed'])

    def test_return_zero_t_conflicts_nonzero_original(self):
        analysis = self._case()  # 原左腔读数非零
        out = S.joint_return_check(analysis, {'left': 0.0, 'right': 1.0}, 1e-6)
        self.assertEqual(out['outcome'], 'rejected')
        self.assertEqual(out['p_sets']['left']['kind'], 'empty')

    def test_return_resolves_multiple_solutions_to_unique(self):
        # 原片两个离散解；回读命中其中一个 -> 两份证据共用唯一 p，确证。
        analysis = S.analyze({'left': {'low': 0.7}, 'right': {'high': 0.7}})
        self.assertEqual(analysis['joint']['kind'], 'multiple')
        chosen = analysis['joint']['solutions'][0]
        out = S.joint_return_check(
            analysis, {'left': chosen['t_left'], 'right': chosen['t_right']}, 1e-6)
        self.assertEqual(out['outcome'], 'confirmed')
        self.assertTrue(out['signed'])
        self.assertAlmostEqual(out['shared_p'], chosen['p'], places=8)

    def test_return_on_multiple_solutions_wrong_pair_rejected(self):
        analysis = S.analyze({'left': {'low': 0.7}, 'right': {'high': 0.7}})
        # 取不属于原解释集合的装填率对。
        out = S.joint_return_check(analysis, {'left': 0.9, 'right': 0.1}, 1e-6)
        self.assertIn(out['outcome'], ('rejected', 'pending'))
        self.assertFalse(out['signed'])


class BoxReadingTests(unittest.TestCase):
    def test_full_and_partial_box(self):
        import numpy as np
        data = np.full((4, 4, 4), 120.0, dtype=np.float32)
        valid = np.ones((4, 4, 4), bool)
        rec = S.read_box(data, valid, [0, 2, 0, 2, 0, 2])
        self.assertTrue(rec['complete'])
        self.assertAlmostEqual(rec['raw_code'], 120.0)
        self.assertAlmostEqual(rec['reading'], 1.2)
        valid[0, 0, 0] = False
        rec = S.read_box(data, valid, [0, 2, 0, 2, 0, 2])
        self.assertFalse(rec['complete'])
        self.assertIsNone(rec['reading'])

    def test_bounds_validation(self):
        with self.assertRaises(S.SealedError):
            S.validate_bounds([0, 2, 0, 2, 0], (4, 4, 4), 'x')
        with self.assertRaises(S.SealedError):
            S.validate_bounds([0, 5, 0, 2, 0, 2], (4, 4, 4), 'x')

    def test_grids_compatible(self):
        r1 = {'shape': [4, 4, 4], 'meta': {'spacing': [1.0, 1, 1], 'origin': [0.0, 0, 0]}}
        r2 = {'shape': [4, 4, 4], 'meta': {'spacing': [1.0, 1, 1], 'origin': [0.0, 0, 0]}}
        ok, _ = S.grids_compatible(r1, r2)
        self.assertTrue(ok)
        r3 = {'shape': [4, 4, 5], 'meta': {'spacing': [1.0, 1, 1], 'origin': [0.0, 0, 0]}}
        ok, _ = S.grids_compatible(r1, r3)
        self.assertFalse(ok)


if __name__ == '__main__':
    unittest.main()
