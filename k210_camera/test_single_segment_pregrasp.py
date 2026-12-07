"""Offline checks for the optional formal-pregrasp segment merge."""
import unittest
import argparse
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from pregrasp_options import add_pregrasp_options,pregrasp_mode_argument
from run_bottle_trial import BottleTrial
from bottle_geometry import BottleError

from approach_grasp_candidate import execution_waypoints


class SingleSegmentPregraspTests(unittest.TestCase):
    def test_cli_defaults_to_single_and_multi_is_explicit(self):
        parser=argparse.ArgumentParser()
        add_pregrasp_options(parser)
        self.assertTrue(parser.parse_args([]).single_segment_pregrasp)
        self.assertTrue(parser.parse_args(['--single-segment-pregrasp']).single_segment_pregrasp)
        self.assertFalse(parser.parse_args(['--multi-segment-pregrasp']).single_segment_pregrasp)
        self.assertEqual(pregrasp_mode_argument({}),'--single-segment-pregrasp')
        self.assertEqual(pregrasp_mode_argument({'single_segment_pregrasp':False}),'--multi-segment-pregrasp')

    def test_default_keeps_intermediate_targets(self):
        waypoints=[{'3':400}, {'3':450}, {'3':500}]
        self.assertEqual(execution_waypoints(waypoints),waypoints)

    def test_single_segment_keeps_exact_final_target_without_mutating_plan(self):
        waypoints=[{'3':400,'4':300}, {'3':450,'4':350}, {'3':500,'4':400}]
        self.assertEqual(execution_waypoints(waypoints,True),[{'3':500,'4':400}])
        self.assertEqual(len(waypoints),3)

    def test_empty_or_already_single_plan_needs_no_extra_motion(self):
        self.assertEqual(execution_waypoints([],True),[])
        self.assertEqual(execution_waypoints([{'3':500}],True),[{'3':500}])


class BottlePreapproachTests(unittest.TestCase):
    def setUp(self):
        self.trial=object.__new__(BottleTrial)
        self.trial.args=SimpleNamespace(single_segment_pregrasp=True)
        self.trial.report={};self.trial.save=Mock()
        self.trial.profile={'height_cm':6.4}
        self.trial.model=None;self.trial.board=None;self.trial.offset=None
        self.trial.axis=np.array([10.,5.])
        self.state={'joint_median':{'3':200,'4':300,'5':400,'6':500},
                    'status':{'data':{'capabilities':{'host_smooth_move_supported':True}}}}
        self.trial.read_state=Mock(return_value=self.state)
        self.trial.limits=Mock(return_value={})
        self.trial.move=Mock()
        self.hover={'hover_height_cm':8.,'approach_paths':[{'pitch_deg':-60.},{'pitch_deg':-55.}]}
        self.path={'end_joints':{'1':385,'2':497,'3':250,'4':350,'5':450,'6':550},
                   'segments':[{'3':225,'4':325,'5':425,'6':525},
                               {'3':250,'4':350,'5':450,'6':550}]}

    def test_single_direct_preapproach_is_one_smooth_move(self):
        with patch('run_bottle_trial.tcp_board',return_value=np.array([2.,3.,-4.])), \
             patch('run_bottle_trial.plan_to',return_value=self.path) as planner:
            self.trial.execute_preapproach(np.array([2.,3.,-4.]),self.hover)
        self.assertEqual(planner.call_count,1)
        self.trial.move.assert_called_once_with({'3':250,'4':350,'5':450,'6':550},'预接近',smooth_duration_ms=3000)

    def test_multi_mode_keeps_elevation_and_all_original_segments(self):
        self.trial.args.single_segment_pregrasp=False
        with patch('run_bottle_trial.tcp_board',return_value=np.array([2.,3.,-4.])), \
             patch('run_bottle_trial.plan_to',return_value=self.path) as planner:
            self.trial.execute_preapproach(np.array([2.,3.,-4.]),self.hover)
        self.assertEqual(planner.call_count,2)
        self.assertEqual(self.trial.move.call_count,4)
        self.assertTrue(all(not c.kwargs for c in self.trial.move.call_args_list))

    def test_unreachable_direct_path_keeps_original_elevation_fallback(self):
        error=BottleError('路径规划','no_pose_path','no direct path')
        with patch('run_bottle_trial.tcp_board',return_value=np.array([2.,3.,-4.])), \
             patch('run_bottle_trial.plan_to',side_effect=[error,self.path,self.path]):
            self.trial.execute_preapproach(np.array([2.,3.,-4.]),self.hover)
        self.assertIn('direct_preapproach_fallback',self.trial.report)
        self.assertEqual(self.trial.move.call_count,2)
        self.assertTrue(all(c.kwargs=={'smooth_duration_ms':3000} for c in self.trial.move.call_args_list))

    def test_smoothing_does_not_spread_to_fine_approach_or_lift(self):
        for purpose in ('近景纠偏','提取'):
            self.trial.move.reset_mock()
            self.trial.execute_path(self.path,purpose)
            self.assertEqual(self.trial.move.call_count,2)
            self.assertTrue(all(not c.kwargs for c in self.trial.move.call_args_list))


if __name__=='__main__':
    unittest.main()
