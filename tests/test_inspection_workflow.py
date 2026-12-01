"""封样检验全流程集成测试：真实 Store + Flask 测试客户端。"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from flask import Flask

from corescan.server import install
from corescan.core import InputError


def make_volume(p, t_l, t_r, level, shape=(12, 14, 16)):
    """两腔各占一半 X 轴；按校准公式生成原强度（读数*100）。

    两个外标是一直可见的高对比定位标，给稳定常数强度，便于按原标框核实。
    """
    factor = (2 - p) if level == 'low' else (1 + p)
    data = np.zeros(shape, dtype=np.float32)
    data[:, :, : shape[2] // 2] = 100.0 * t_l * factor
    data[:, :, shape[2] // 2:] = 100.0 * t_r * factor
    for bounds in (BOXES['marker1']['bounds'], BOXES['marker2']['bounds']):
        z0, z1, y0, y1, x0, x1 = bounds
        data[z0:z1, y0:y1, x0:x1] = 500.0
    return data


BOXES = {
    'left': {'bounds': [2, 6, 2, 8, 1, 4], 'label': '左腔原位框'},
    'right': {'bounds': [2, 6, 2, 8, 10, 14], 'label': '右腔原位框'},
    'marker1': {'bounds': [0, 2, 0, 2, 0, 2], 'label': '外标1'},
    'marker2': {'bounds': [10, 12, 12, 14, 14, 16], 'label': '外标2'},
}


class SealedWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        app = Flask(__name__)
        app.config['TESTING'] = True
        install(app, os.path.join(self.tmp.name, 'volumes'))
        self.client = app.test_client()
        self.store = app.extensions['core_store']
        r = self.client.post('/core/projects', json={'name': '封样测试'})
        self.pid = r.get_json()['id']

    def tearDown(self):
        self.tmp.cleanup()

    def _add(self, data, name, valid=None):
        doc = self.store.load(self.pid)
        doc, rec = self.store.mutate(self.pid, doc['revision'],
                                     lambda d: self.store.add_volume(d, data, name, {}, valid))
        return rec['id']

    def _mutate(self, path, payload):
        return self.client.post('/core/projects/' + self.pid + path,
                                json={'revision': self._rev(), **payload})

    def _rev(self):
        return self.store.load(self.pid)['revision']

    def _create(self, p=0.6, t_l=0.7, t_r=0.3):
        low_id = self._add(make_volume(p, t_l, t_r, 'low'), '低档')
        high_id = self._add(make_volume(p, t_l, t_r, 'high'), '高档')
        r = self._mutate('/sealed/inspections', {
            'name': '试件A', 'level_volume_ids': {'low': low_id, 'high': high_id},
            'boxes': BOXES, 'tolerance': 1e-6})
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()['result']

    def test_full_sealed_determination_and_snapshot(self):
        insp = self._create()
        self.assertEqual(insp['analysis']['status'], 'determined')
        sol = insp['analysis']['joint']['solutions'][0]
        self.assertAlmostEqual(sol['p'], 0.6, places=5)
        # 两档实读、原框都在
        for level in ('low', 'high'):
            for kind in ('left', 'right'):
                rec = insp['box_readings'][level][kind]
                self.assertTrue(rec['complete'])
                self.assertIsNotNone(rec['raw_code'])
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/snapshot', {'name': '原证快照'})
        self.assertEqual(r.status_code, 200)
        self.assertIsNotNone(r.get_json()['result']['inspection']['original_snapshot_id'])
        # 快照不能重复绑定
        r2 = self._mutate('/sealed/inspections/' + insp['id'] + '/snapshot', {'name': '再来一次'})
        self.assertEqual(r2.status_code, 400)

    def test_plan_break_is_not_broken_and_return_blocked(self):
        insp = self._create()
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/plan-break', {'note': '待复拍'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['result']['disposition']['state'], 'planned_break')
        # 计划拆不能当已拆：登记回体应被拒
        ret_id = self._add(make_volume(0.6, 0.7, 0.3, 'high'), '回体')
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/return',
                         {'return_volume_id': ret_id})
        self.assertEqual(r.status_code, 400)

    def test_missing_box_becomes_none(self):
        low_id = self._add(make_volume(0.6, 0.7, 0.3, 'low'), '低档')
        high = make_volume(0.6, 0.7, 0.3, 'high')
        valid = np.ones(high.shape, bool)
        z0, z1, y0, y1, x0, x1 = BOXES['left']['bounds']
        valid[z0:z1, y0:y1, x0:x1] = False
        high_id = self._add(high, '高档缺框', valid)
        r = self._mutate('/sealed/inspections', {
            'level_volume_ids': {'low': low_id, 'high': high_id}, 'boxes': BOXES})
        insp = r.get_json()['result']
        self.assertFalse(insp['box_readings']['high']['left']['complete'])
        self.assertIsNone(insp['analysis']['readings']['left'].get('high'))
        self.assertIsNotNone(insp['analysis']['readings']['left'].get('low'))

    def test_grid_mismatch_rejected(self):
        low_id = self._add(make_volume(0.6, 0.7, 0.3, 'low', (12, 14, 16)), '低档')
        high_id = self._add(make_volume(0.6, 0.7, 0.3, 'high', (10, 14, 16)), '高档异网格')
        r = self._mutate('/sealed/inspections', {
            'level_volume_ids': {'low': low_id, 'high': high_id}, 'boxes': BOXES})
        self.assertEqual(r.status_code, 400)

    def test_conflicting_levels_flagged(self):
        # 低和=1.8（p=0.2 单档合理），高和=1.5（p=0.5 单档合理），联合无解。
        low = np.zeros((12, 14, 16), np.float32)
        high = np.zeros_like(low)
        low[:, :, :8] = 90.0   # 0.9
        low[:, :, 8:] = 90.0
        high[:, :, :8] = 75.0  # 0.75
        high[:, :, 8:] = 75.0
        low_id = self._add(low, '低档冲突')
        high_id = self._add(high, '高档冲突')
        r = self._mutate('/sealed/inspections', {
            'level_volume_ids': {'low': low_id, 'high': high_id}, 'boxes': BOXES})
        insp = r.get_json()['result']
        self.assertEqual(insp['analysis']['joint']['kind'], 'empty')
        self.assertTrue(insp['analysis']['single_level_plausible_but_joint_impossible'])

    def test_return_confirmed_flow(self):
        insp = self._create()
        self._mutate('/sealed/inspections/' + insp['id'] + '/plan-break', {'note': '申请复拍'})
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/mark-broken', {'note': '已拆封'})
        self.assertEqual(r.get_json()['result']['disposition']['state'], 'broken')
        # 回体：校准档直接给装填率（实码= t*100），外标位置保持可完整核实。
        ret = np.zeros((12, 14, 16), np.float32)
        ret[:, :, :8] = 70.0
        ret[:, :, 8:] = 30.0
        for bounds in (BOXES['marker1']['bounds'], BOXES['marker2']['bounds']):
            z0, z1, y0, y1, x0, x1 = bounds
            ret[z0:z1, y0:y1, x0:x1] = 500.0
        ret_id = self._add(ret, '拆封回体')
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/return',
                         {'return_volume_id': ret_id})
        self.assertEqual(r.status_code, 200, r.get_json())
        evidence = r.get_json()['result']['return_evidence']
        self.assertTrue(evidence['markers_verified'])
        self.assertTrue(evidence['eligible_for_joint_check'])
        check = evidence['joint_check']
        self.assertEqual(check['outcome'], 'confirmed')
        self.assertTrue(check['signed'])
        self.assertAlmostEqual(check['shared_p'], 0.6, places=5)

    def test_return_rejected_misaligned_marker(self):
        insp = self._create()
        self._mutate('/sealed/inspections/' + insp['id'] + '/mark-broken', {})
        ret = np.zeros((12, 14, 16), np.float32)
        ret[:, :, :8] = 70.0
        ret[:, :, 8:] = 30.0
        for bounds in (BOXES['marker1']['bounds'], BOXES['marker2']['bounds']):
            z0, z1, y0, y1, x0, x1 = bounds
            ret[z0:z1, y0:y1, x0:x1] = 500.0
        z0, z1, y0, y1, x0, x1 = BOXES['marker1']['bounds']
        ret[z0:z1, y0:y1, x0:x1] = 999.0  # 破坏 marker1 原位实值
        ret_id = self._add(ret, '错位回体')
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/return',
                         {'return_volume_id': ret_id})
        evidence = r.get_json()['result']['return_evidence']
        self.assertFalse(evidence['markers_verified'])
        self.assertFalse(evidence['eligible_for_joint_check'])
        self.assertEqual(evidence['joint_check']['outcome'], 'blocked')
        self.assertFalse(evidence['joint_check']['signed'])
        # 原证不被改写
        again = self.client.get('/core/projects/' + self.pid +
                                '/sealed/inspections/' + insp['id']).get_json()
        self.assertEqual(again['analysis']['status'], 'determined')

    def test_return_rejected_cavity_missing(self):
        insp = self._create()
        self._mutate('/sealed/inspections/' + insp['id'] + '/mark-broken', {})
        ret = np.zeros((12, 14, 16), np.float32)
        ret[:, :, :8] = 70.0
        ret[:, :, 8:] = 30.0
        for bounds in (BOXES['marker1']['bounds'], BOXES['marker2']['bounds']):
            z0, z1, y0, y1, x0, x1 = bounds
            ret[z0:z1, y0:y1, x0:x1] = 500.0
        valid = np.ones(ret.shape, bool)
        z0, z1, y0, y1, x0, x1 = BOXES['right']['bounds']
        valid[z0:z1, y0:y1, x0:x1] = False
        ret_id = self._add(ret, '缺腔回体', valid)
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/return',
                         {'return_volume_id': ret_id})
        evidence = r.get_json()['result']['return_evidence']
        self.assertFalse(evidence['both_cavities_read'])
        self.assertEqual(evidence['joint_check']['outcome'], 'blocked')

    def test_return_reused_original_volume_rejected(self):
        insp = self._create()
        self._mutate('/sealed/inspections/' + insp['id'] + '/mark-broken', {})
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/return',
                         {'return_volume_id': insp['level_volumes']['high']['id']})
        self.assertEqual(r.status_code, 400)

    def test_handover_sealed_recorded(self):
        insp = self._create()
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/handover',
                         {'note': '配方待查，原封交下班'})
        self.assertEqual(r.status_code, 200)
        states = [h['state'] for h in r.get_json()['result']['disposition']['history']]
        self.assertIn('sealed', states)

    def test_original_evidence_immutable_after_failed_return(self):
        import json
        insp = self._create()
        original_analysis = json.dumps(insp['analysis'], sort_keys=True)
        self._mutate('/sealed/inspections/' + insp['id'] + '/mark-broken', {})
        # 外标保持原位可核实，但回读装填率 (0.8,0.2) 找不到共同原解释。
        ret = np.zeros((12, 14, 16), np.float32)
        for bounds in (BOXES['marker1']['bounds'], BOXES['marker2']['bounds']):
            mz0, mz1, my0, my1, mx0, mx1 = bounds
            ret[mz0:mz1, my0:my1, mx0:mx1] = 500.0
        z0, z1, y0, y1, lx0, lx1 = BOXES['left']['bounds']
        _, _, _, _, rx0, rx1 = BOXES['right']['bounds']
        ret[z0:z1, y0:y1, lx0:lx1] = 80.0
        ret[z0:z1, y0:y1, rx0:rx1] = 20.0
        ret_id = self._add(ret, '不合理解回体')
        r = self._mutate('/sealed/inspections/' + insp['id'] + '/return',
                         {'return_volume_id': ret_id})
        evidence = r.get_json()['result']['return_evidence']
        self.assertTrue(evidence['markers_verified'])
        doc = self.store.load(self.pid)
        again = next(i for i in doc['sealed_inspections'] if i['id'] == insp['id'])
        self.assertEqual(json.dumps(again['analysis'], sort_keys=True), original_analysis)
        self.assertEqual(again['return_check']['outcome'], 'rejected')
        self.assertFalse(again['return_check']['signed'])


if __name__ == '__main__':
    unittest.main()
