"""Raw mode preserves network displacement; no model loading or hardware."""
import unittest
from unittest.mock import patch
import numpy as np
from guarded_visual_approach import raw_vla_delta,bounded_vla_delta,near_vla_request
from tcp_pose_planner import choose_step


class RawModeTests(unittest.TestCase):
    def test_v20_raw_uses_xyz_even_when_observer_disagrees(self):
        xyz=[2.,-1.,-8.]
        for action,phase,ready in [('descend','horizontal_alignment_at_clearance',True),
                                   ('descend','horizontal_alignment_before_descent',False),
                                   ('align','raise_before_lateral_realign',True)]:
            args=(xyz,np.array([0.,0.,1.]),3.,{},dict(phase=phase),ready)
            with self.subTest(action=action,phase=phase):
                delta,horizontal=near_vla_request(*args,raw_mode=True,version='2.0',action_phase=action)
                np.testing.assert_allclose(delta*10,xyz)
                self.assertFalse(horizontal)
                with self.assertRaisesRegex(RuntimeError,'停止移动'):
                    near_vla_request(*args,raw_mode=False,version='2.0',action_phase=action)

    def test_v20_raw_does_not_turn_close_check_into_movement(self):
        with self.assertRaisesRegex(RuntimeError,'close_check'):
            near_vla_request([0,0,-5],None,3.,{}, {},True,raw_mode=True,version='2.0',
                             action_phase='close_check')

    def test_v14_descent_only_after_alignment(self):
        motion={'maximum_near_step_cm':3.2,'minimum_nominal_pad_height_cm':1.}
        up=np.array([0.,0.,1.])
        def z(h,phase='joint_position_and_pitch_adjustment',ready=True,new=True):
            return bounded_vla_delta([0,0,-11],up,h,motion,{'phase':phase},ready,distance_head=new)[0][2]
        self.assertAlmostEqual(z(5),-1.)
        self.assertAlmostEqual(z(5,new=False),-.6)
        self.assertAlmostEqual(z(5,'horizontal_alignment_at_clearance'),0.)
        self.assertAlmostEqual(z(5,ready=False),0.)
        self.assertAlmostEqual(z(2.3),-.4)

    def test_downward_proposal_at_low_clearance_requests_vertical_recovery(self):
        raw=[-1.7831499576568604,-1.3030481338500977,-1.947873830795288]
        up=np.array([0.,0.,1.])
        motion={'maximum_near_step_cm':3.2,'minimum_nominal_pad_height_cm':2.2}
        decision={'phase':'raise_before_lateral_realign','delta_board_cm':[0.,0.,-1.]}
        delta,horizontal=bounded_vla_delta(raw,up,2.5788,motion,decision,True)
        np.testing.assert_array_equal(delta,[0.,0.,1.])
        self.assertFalse(horizontal)

    def test_original_downward_action_is_not_projected_or_clipped(self):
        action=[-3.3955888748,.7007527351,-12.3967666626]
        np.testing.assert_allclose(raw_vla_delta(action)*10,action)
        np.testing.assert_array_equal(raw_vla_delta([30,40,-120]),[3,4,-12])

    def test_invalid_model_output_is_not_sent(self):
        for action in ([1,2],[1,2,float('nan')],[1,2,float('inf')]):
            with self.assertRaises(ValueError):raw_vla_delta(action)

    def test_raw_planner_does_not_fall_back_to_half_step(self):
        class Model:
            def forward(self,_):return {'pitch_deg':-70}
        calls=[]
        def reject(model,joints,delta,*args,**kwargs):
            calls.append(delta.copy());raise ValueError('unreachable')
        delta=np.array([1.,2.,-3.])
        with patch('tcp_pose_planner.plan_step',side_effect=reject):
            with self.assertRaises(ValueError):
                choose_step(Model(),{'3':500},delta,[0,0,0],{},5,np.array([0,0,1]),1,
                            allow_step_scaling=False)
        self.assertTrue(calls)
        for called in calls:np.testing.assert_array_equal(called,delta)


if __name__=='__main__':unittest.main()
