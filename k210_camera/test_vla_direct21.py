from unittest import TestCase
from unittest.mock import Mock,patch
from pathlib import Path
from vla_v11_trial import Trial, ResidentWorker
from grasp_medicine import medicine_by_id

class DirectTests(TestCase):
    def trial(self,raw):
        cfg=dict(arm_url='',vla_version='2.1-direct',vla_raw=raw,vla_support_z_cm=-4.4,
                 motion_profile=str(Path(__file__).with_name('grasp_motion_fixed_placement_trial.json')))
        t=Trial(cfg,Path('unused'),"抓取红霉素软膏",preview=False,worker_factory=lambda cfg:Mock())
        t.save=Mock()
        t.scene={'top':[200,0,-20]}
        t.observe=Mock(return_value=({'image':'test','state':[500]*6},{'joint_median':{}}))
        t.move=Mock(side_effect=InterruptedError)
        t.pose=Mock(return_value=([20,0,1],-65))
        t.limits=Mock(return_value={})
        return t

    def test_raw(self):
        t=self.trial(True)
        t.worker.query.return_value=dict(candidate='smolvla_direct21',phase='descend_small_step',delta_mm=[3,1,-9])
        with patch('vla_v11_trial.choose_step',return_value={'targets':{}}) as step:
            with self.assertRaises(InterruptedError):
                t.grasp(None,None,medicine_by_id('erythromycin'))
            self.assertNotIn('scene',t.worker.query.call_args.kwargs)
            self.assertEqual(list(step.call_args.args[2]),[.3,.1,-.9])
            self.assertFalse(step.call_args.kwargs['allow_step_scaling'])

    def test_direct22(self):
        for raw in (False,True):
            t=self.trial(raw)
            t.version="2.2"
            t.worker.query.return_value=dict(candidate="smolvla_direct22",phase="descend_small_step",delta_mm=[0,0,-9])
            with patch("vla_v11_trial.choose_step",return_value={"targets":{}}) as step:
                with self.assertRaises(InterruptedError):
                    t.grasp(None,None,medicine_by_id("erythromycin"))
                self.assertNotIn("scene",t.worker.query.call_args.kwargs)
                self.assertEqual(t.worker.query.call_args.kwargs["instruction"],t.instruction)
                self.assertEqual(step.call_args.args[2][2],-.9 if raw else -.5)

    def test_direct23_height(self):
        for version in ("2.3","2.31"):
            with self.subTest(version=version):
                self.check_height(version)

    def check_height(self,version):
        t=self.trial(True)
        t.version=version
        t.observe.return_value[0]["tcp_estimate"]={"height_mm":32.}
        t.worker.query.return_value=dict(candidate="smolvla_direct23",phase="descend_small_step",
                                         delta_mm=[0,0,-4],close_score=.05)
        with patch("vla_v11_trial.choose_step",return_value={"targets":{}}):
            with self.assertRaises(InterruptedError):
                t.grasp(None,None,medicine_by_id("hydrocortisone_butyrate"))
        self.assertEqual(t.worker.query.call_args.kwargs["height_mm"],32.)
        self.assertEqual(t.worker.query.call_args.kwargs["target_height_mm"],19.)

    def test_print_match_keeps_center_and_legacy_checks(self):
        from vla_label21 import consistent
        m=dict(count=30,fraction=.65,scale=1.7,
               span=[40,120],center=[320,300])
        self.assertFalse(consistent(dict(m,color_agreement=0)))
        self.assertTrue(consistent(m,allow_print=True))
        self.assertFalse(consistent(dict(m,center=[370,300]),allow_print=True))

    def test_fallback(self):
        t=self.trial(False)
        t.worker.query.return_value=dict(candidate='vision_without_edges21',phase='descend_small_step',
                                         remaining_local_mm=[0,1,-12],delta_mm=[0,0,-8])
        with patch('vla_v11_trial.choose_step',return_value={'targets':{}}) as step:
            with self.assertRaises(InterruptedError):
                t.grasp(None,None,medicine_by_id('erythromycin'))
            self.assertEqual(list(step.call_args.args[2]),[0.,0.,-.5])

    def test_version(self):
        w=ResidentWorker(18761,'2.1-direct')
        w.request=Mock(return_value={'ready':'2.1'})
        with self.assertRaisesRegex(RuntimeError,'2.1-direct'):
            w.start()
