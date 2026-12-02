"""Offline tests of bottle geometry, grasp band and trial dispatch; never open hardware."""
import collections
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from bottle_geometry import fit_known_circle, rays_at_height, locate_bottle, BottleError
from bottle_grasp_policy import approach_decision, angle_candidates, plan_to, tcp_board, plan_hover
from run_bottle_trial import load_profile, select_detection, BottleTrial
from sample_grasp_handeye import nominal_model
from fit_grasp_handeye import robot_frame
from grasp_medicine import medicine, medicine_by_id


class BottleTests(unittest.TestCase):
    def setUp(self): self.profile=load_profile()

    def test_full_allowed_height_band_and_xy(self):
        for h in (1.,1.4,2.,2.6,3.):
            self.assertTrue(approach_decision([.5,-.5,-h],[0,0],self.profile)['ready'])
        self.assertFalse(approach_decision([.51,0,-2],[0,0],self.profile)['ready'])
        self.assertFalse(approach_decision([0,0,-.99],[0,0],self.profile)['ready'])

    def test_inside_height_band_does_not_force_lift_to_20mm(self):
        d=approach_decision([1.,0,-1.1],[0,0],self.profile)
        self.assertEqual(d['delta_board_cm'][2],0)
        self.assertLess(d['delta_board_cm'][0],0)

    def test_descent_is_finite_and_positive_board_z(self):
        d=approach_decision([0,0,-9],[0,0],self.profile)
        self.assertEqual(d['delta_board_cm'],[0,0,.5])
        d=approach_decision([0,0,-3.2],[0,0],self.profile)
        self.assertAlmostEqual(d['delta_board_cm'][2],.2)

    def test_partial_cap_recovers_center_with_outliers(self):
        theta=np.linspace(.2,2.2,100)
        points=np.column_stack((4+1.6*np.cos(theta),7+1.6*np.sin(theta)))
        error,center=fit_known_circle(points,1.6)
        np.testing.assert_allclose(center,[4,7],atol=1e-4)

    def test_oblique_camera_ray_plane_preserves_metric_circle(self):
        K=np.array([[500.,0,320],[0,500.,240],[0,0,1.]])
        R=cv2.Rodrigues(np.array([.3,-.2,.1]))[0]
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=[0,0,-30]
        theta=np.linspace(0,2*np.pi,120)
        xyz=np.column_stack((3+1.6*np.cos(theta),2+1.6*np.sin(theta),np.full(120,-6.4)))
        inv=np.linalg.inv(T)
        camera=np.ascontiguousarray((np.c_[xyz,np.ones(len(xyz))]@inv.T)[:,:3])
        uv=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,np.zeros(5))[0]
        recovered=rays_at_height(uv,K,np.zeros(5),T,6.4)
        np.testing.assert_allclose(recovered,xyz,atol=1e-8)
        _,center=fit_known_circle(recovered,1.6)
        np.testing.assert_allclose(center,[3,2],atol=1e-6)

    def test_blank_image_reports_fitting_stage(self):
        with self.assertRaises(BottleError) as ctx:
            from bottle_geometry import cap_candidates
            cap_candidates(np.zeros((480,640,3),np.uint8),[100,100,200,200])
        self.assertEqual(ctx.exception.stage,'瓶盖拟合')

    def test_cap_center_does_not_depend_on_white_red_blue_or_dark_interior(self):
        from bottle_geometry import cap_candidates
        for colour in [(245,245,245),(0,0,220),(220,0,0),(0,180,0),(15,15,15)]:
            with self.subTest(colour=colour):
                image=np.full((240,320,3),100,np.uint8)
                cv2.ellipse(image,(160,90),(40,26),15,0,360,colour,-1)
                chosen=cap_candidates(image,[110,55,210,200])[0]
                np.testing.assert_allclose(chosen['center_px'],[160,90],atol=2.)

    def test_target_association_does_not_jump_to_more_confident_other(self):
        a=dict(confidence=.5,xyxy=[20,20,80,120]);b=dict(confidence=.99,xyxy=[300,20,360,120])
        self.assertIs(select_detection([b,a],[50,50]),a)

    def test_profile_identity_and_old_box_unchanged(self):
        self.assertEqual(medicine('奥美拉挫肠溶胶囊')['class_id'],3)
        self.assertEqual(medicine_by_id('omeprazole_bottle')['close_target'],500)
        self.assertEqual(medicine('阿昔洛韦乳膏')['dimensions_cm'],(10.5,3.4,2.5))

    def test_angle_search_has_far_pitch_without_new_tilt_veto(self):
        angles=angle_candidates(-64)
        self.assertIn(-55,angles);self.assertIn(0,angles);self.assertIn(30,angles)
        self.assertEqual(len(angles),len(set(angles)))

    def test_ik_round_trip_and_real_joint_limits(self):
        model=nominal_model();j={'1':370,'2':496,'3':180,'4':300,'5':600,'6':500}
        board=np.eye(4);offset=np.array([-.84,-1.05,-1.92])
        current=tcp_board(j,model,offset,board)
        # Place the support plane 20 cm below the current TCP.
        board[2,3]=current[2]-20;board[:3,:3]=np.diag([1,-1,-1])
        point=tcp_board(j,model,offset,board)
        limits={k:(125,875) for k in range(1,7)}
        plan=plan_to(point,j,model,offset,limits,board,0.)
        np.testing.assert_allclose(tcp_board(plan['end_joints'],model,offset,board),point,atol=.1)
        with self.assertRaises(BottleError) as ctx:
            plan_to([1000,1000,-10],j,model,offset,limits,board,0.)
        self.assertEqual(ctx.exception.code,'no_pose_path')
        self.assertGreater(ctx.exception.details['rejected']['ik_no_solution'],0)

    def test_hover_search_continues_past_failed_height(self):
        profile={**self.profile,'hover_heights_cm':[9,12]}
        model=object();j={'3':150};calls=[]
        def fake(point,state,*args,**kwargs):
            calls.append(point)
            if point[2]==-9:raise BottleError('规划','test','无解')
            return dict(end_joints=state,segments=[],minimum_tcp_height_cm=1,cost=0.)
        def options(point,state,*args,**kwargs):
            try:return [fake(point,state)]
            except BottleError:return []
        with patch('bottle_grasp_policy.tcp_board',return_value=np.array([0.,0.,-7.])),patch('bottle_grasp_policy.plan_to',side_effect=fake),patch('bottle_grasp_policy.path_options',side_effect=options):
            plan=plan_hover([2.,3.],j,model,np.zeros(3),{},np.eye(4),profile)
        self.assertEqual(plan['hover_height_cm'],12)
        self.assertTrue(any(c[2]==-9 for c in calls))

    def test_preview_never_opens_or_moves_jaw(self):
        trial=object.__new__(BottleTrial)
        trial.profile=self.profile;trial.args=type('Args',(),{'preview':True})()
        trial.model=None;trial.offset=np.zeros(3);trial.board=np.eye(4);trial.axis=np.array([0.,0.])
        trial.report={};trial.save=lambda:None
        state={'joint_median':{},'status':{'data':{'servo_limits':[]}}}
        trial.observe=lambda camera:(np.array([0.,0.,-8.]),state)
        trial.move=lambda *args: self.fail('preview attempted a hardware write')
        with patch('run_bottle_trial.plan_hover',return_value={'preview':'test'}):trial.run(None)
        self.assertEqual(trial.report['status'],'path_preview_passed')

    def test_bottle_completed_does_not_pretend_visual_hold_or_allow_travel(self):
        from grasp_controller import Coordinator
        with tempfile.TemporaryDirectory() as folder:
            config={'results_dir':folder,'yolo':'奥美拉唑肠溶胶囊'}
            coordinator=Coordinator(config,lambda e,r:dict(status='bottle_trial_completed',closure_confirmed=True))
            event=dict(type='arrival',status='OK',request_id='bottle-once')
            result=coordinator.handle(event)
            self.assertEqual(result['status'],'bottle_trial_completed')
            self.assertFalse(result['grasp_confirmed'])
            self.assertFalse(result['travel_allowed'])
            self.assertTrue(coordinator.handle(event)['deduplicated'])

    def test_send_failure_is_not_retried(self):
        trial=object.__new__(BottleTrial)
        trial.args=type('Args',(),{'arm_url':'http://test.invalid'})()
        trial.report={'commands':[]};trial.save=lambda:None
        with patch('run_bottle_trial.call',side_effect=OSError('lost reply')) as send:
            with self.assertRaises(BottleError) as ctx:trial.move({'3':200},'近景纠偏')
        self.assertEqual(send.call_count,1)
        self.assertEqual(ctx.exception.code,'motion_result_unknown')


if __name__=='__main__': unittest.main()
