import sys
import unittest
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cable_pointcloud.first_grasp import inward_grasp_points

class TestInward(unittest.TestCase):
    def test_follow_inward_and_stop_before_crossing(self):
        sk=np.zeros((5, 120), dtype=bool); sk[2,:101]=True
        xyz=np.full((5, 120, 3), np.nan); xyz[2,:101,0]=np.arange(101)*.002
        xyz[2,:101,1]=0.; xyz[2,:101,2]=.8
        crossing=np.zeros_like(sk); crossing[2,70]=True
        item={'path_xy': [[i, 2] for i in range(26)], 'grasp_arc_length_m': .05}
        out=inward_grasp_points(sk, crossing, xyz, item)
        self.assertEqual(len(out), 8)
        np.testing.assert_allclose(np.asarray(out)[:,0], np.arange(.06,.131,.01), atol=1e-8)

    def test_does_not_cross_branch(self):
        sk=np.zeros((8, 80), dtype=bool); sk[4,:60]=True; sk[3,40]=True
        xyz=np.full((8, 80, 3), np.nan); xyz[4,:60,0]=np.arange(60)*.002
        xyz[4,:60,1]=0.; xyz[4,:60,2]=.8; xyz[3,40]=[.08,.002,.8]
        item={'path_xy': [[i, 4] for i in range(26)], 'grasp_arc_length_m': .05}
        out=inward_grasp_points(sk, np.zeros_like(sk), xyz, item)
        self.assertTrue(all(p[0] < .08 for p in out))

if __name__ == '__main__': unittest.main()
