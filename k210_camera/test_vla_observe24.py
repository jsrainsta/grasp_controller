from unittest import TestCase
from unittest.mock import Mock,patch
from vla_v11_trial import Trial

class ObservationTests(TestCase):
    def test_lookup_from_1892_and_reject_forward_motion(self):
        from vla_v11_trial import ROOT
        trial=Trial(dict(arm_url="",vla_version="3.1",vla_support_z_cm=-4.38,
                         motion_profile=str(ROOT/"grasp_motion_fixed_placement_trial.json")),
                    None,"请把红霉素软膏夹起来",preview=True,worker_factory=Mock)
        trial.limits=Mock(return_value={i:(125,875) for i in range(3,7)})
        state=dict(joint_median=dict(zip("123456",[375,497,172,125,409,497])))
        decision=dict(action="LOOK_UP",motion=[8,0.,2.5])
        plan=trial.observation_path(state,decision)
        self.assertTrue(plan["clearance_recovery"])
        self.assertEqual(plan["scale"],1.)
        self.assertGreaterEqual(plan["nominal_minimum_tcp_height_cm"],plan["start_clearance_cm"])
        self.assertGreater(plan["predicted_delta_cm"][2],2.)
        with self.assertRaises(ValueError):
            trial.observation_path(state,dict(decision,motion=[8,-1.,2.5]))

    def test_clipped_target_before_ocr(self):
        self.t.version="3.1"
        self.t.preview=True
        self.t.worker.query.side_effect=[dict(action="READY",scores={"LOOK_UP":.12}),
                                         dict(boxes=[dict(profile_id="erythromycin",box=[390,35,510,290])])]
        with patch("vla_v11_trial.clipped_at_top",return_value=True):
            self.t.active_observation(None,dict(image="old"),"state","erythromycin")
        self.assertEqual(self.t.report["active_observation"][0]["action"],"LOOK_UP")
        self.t.move.assert_not_called()

    def test_low_start_retake_2f70f487(self):
        from vla_v11_trial import ROOT
        trial=Trial(dict(arm_url="",vla_version="3.1",vla_support_z_cm=-4.38,
                         motion_profile=str(ROOT/"grasp_motion_fixed_placement_trial.json")),
                    None,"请把红霉素软膏夹起来",preview=True,worker_factory=Mock)
        trial.limits=Mock(return_value={i:(125,875) for i in range(3,7)})
        state=dict(joint_median=dict(zip("123456",[375,498,171,127,411,496])))
        decision=dict(action="LOOK_DOWN",motion=[-3,1.83,.5])
        plan=trial.observation_path(state,decision)
        self.assertTrue(plan["clearance_recovery"])
        self.assertEqual(plan["scale"],1.)
        gap=plan["start_clearance_cm"]
        self.assertGreaterEqual(plan["nominal_minimum_tcp_height_cm"],gap)
        self.assertGreater(gap+plan["predicted_delta_cm"][2],1.9)
        for motion in ([-3,1.83,0],[-3,-1.83,.5]):
            with self.assertRaises(ValueError):
                trial.observation_path(state,dict(decision,motion=motion))
        trial.reference_z=-4.30
        with self.assertRaises(ValueError):
            trial.observation_path(state,decision)

    def test_tracking_requires_same_print_and_centered_sides(self):
        from vla_label21 import tracked_center
        match=dict(count=14,fraction=.58,scale=2.27,span=[120,252],
                   center=[263,445],print_x=[285,346,405])
        frame=dict(image="mock",print_match=match)
        with patch("vla_label21.near_edges",return_value=dict(center=319)):
            self.assertTrue(tracked_center([frame,frame]))
            self.assertIsNone(tracked_center([frame]))
            self.assertIsNone(tracked_center([frame,{},frame]))
            self.assertIsNone(tracked_center([frame,dict(frame,print_match=dict(match,count=3))]))
        with patch("vla_label21.near_edges",return_value=dict(center=365)):
            self.assertIsNone(tracked_center([frame,frame]))

    def setUp(self):
        self.t=Trial.__new__(Trial)
        self.t.worker=Mock()
        self.t.report={}
        self.t.preview=False
        self.t.save=Mock()
        self.t.move=Mock()
        self.t.observe=Mock(return_value=({'image':'new'},'new_state'))
        self.t.observation_path=Mock(return_value={'targets':{'3':123}})
        self.t.support=-4.38

    def run_case(self,*actions):
        self.t.worker.query.side_effect=[dict(action=a,scores={}) for a in actions]
        return self.t.active_observation(None,{'image':'old'},'initial','erythromycin')

    def test_preview(self):
        self.t.preview=True
        self.assertEqual(self.run_case('LOOK_UP'),(None,None))
        self.t.move.assert_not_called()
        self.assertEqual(self.t.report['status'],'observation_preview')

    def test_new_pose(self):
        self.assertEqual(self.run_case('LOOK_DOWN','READY'),({'image':'new'},'new_state'))
        self.t.move.assert_called_once()
        self.t.worker.query.assert_called_with('observe',image='new',target='erythromycin')

    def test_no_loop(self):
        with self.assertRaisesRegex(ValueError,'仍判断'):
            self.run_case('LOOK_UP','LOOK_DOWN')
        self.t.move.assert_called_once()

    def test_passthrough(self):
        for a in ['READY','NOT_FOUND']:
            self.assertEqual(self.run_case(a),({'image':'old'},'initial'))
        self.t.move.assert_not_called()

    def test_lookup_discards_support_after_move(self):
        self.run_case('LOOK_UP','READY')
        self.assertIsNone(self.t.support)
        self.assertEqual(self.t.report['support_before_lookup_cm'],-4.38)

    def test_close_then_lift_without_preview_or_verify(self):
        t=self.t
        t.version='2.4'
        t.config={}
        t.motion={}
        t.limits=Mock(return_value={1:(0,1000)})
        state={'joint_median':{'1':385,'2':496}}
        def feedback(value):
            return dict(pose_samples=[dict(data=dict(joint_positions=[dict(id=1,position=value)]))]*5)
        t.move.return_value=feedback(520)
        with self.assertRaisesRegex(ValueError,'稳定持物'):
            t.lift(None,dict(close_target=520),{},state)
        t.move.reset_mock()
        t.move.return_value=feedback(492)
        t.worker.query.assert_not_called()
        t.model=t.up=t.offset=None
        t.motion={"minimum_nominal_pad_height_cm":0}
        t.pose=Mock(return_value=([0,0,0],-70))
        t.move.side_effect=[dict(feedback(492),joint_median={"1":492}),{}]
        t.worker.query.return_value={"delta_mm":[0,0,20]}
        with patch("vla_v11_trial.plan_step",return_value={"targets":{"3":165}}) as plan:
            result=t.lift(None,dict(close_target=520,id="med_003"),dict(image="test",state=[]),state)
        self.assertEqual([c.args[2] for c in t.move.call_args_list],["close","lift"])
        self.assertEqual(plan.call_count,1)
        self.assertEqual(plan.call_args.args[1]["1"],492)
        t.observe.assert_not_called()
        t.worker.query.assert_called_once_with("lift",image="test",state=[],target="med_003")
        self.assertEqual(result['status'],'vla24_lifted')
        self.assertTrue(result['trial_lift_completed'])
        self.assertFalse(result['grasp_confirmed'])
        self.assertFalse(result['travel_allowed'])
