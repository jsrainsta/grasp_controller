"""Offline tests of the real HTTP service's host-paced move; no hardware."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mechanical-arm'))
from arm_service.service import ArmService
from arm_service.smooth_motion import smooth_targets
from arm_service.validation import parse_command
from arm_service.errors import ArmError


class SmoothMoveTests(unittest.TestCase):
    def setUp(self):
        self.service=ArmService()
        self.service.start(monitor=False)

    def tearDown(self):
        self.service._smooth_thread=None
        self.service.close()

    def begin(self):
        with patch('arm_service.service.threading.Thread'):
            return self.service.move('smooth-test',{3:350,4:300},smooth_duration_ms=3000)

    def finish(self):
        task=self.service._active()
        with patch.object(self.service._shutdown,'wait',return_value=False):
            self.service._stream_smooth_move(task,task['smoothing']['start_positions'],task['targets'],3000)
        return task

    def test_easing_is_monotonic_exact_and_slow_at_both_ends(self):
        frames=list(smooth_targets({3:150,4:500},{3:350,4:300},3000))
        self.assertEqual(len(frames),25)
        self.assertEqual(frames[-1],{3:350,4:300})
        values=[150]+[f[3] for f in frames]
        increments=[b-a for a,b in zip(values,values[1:])]
        self.assertTrue(all(v>=0 for v in increments))
        self.assertLess(increments[0],max(increments))
        self.assertLess(increments[-1],max(increments))

    def test_one_task_no_premature_acceptance_then_final_feedback(self):
        result=self.begin()
        task=self.service._active()
        self.assertEqual(result['task']['status'],'sent')
        self.service._record_position_feedback(task,{**self.service._positions,3:350,4:300})
        self.assertFalse(task['feedback_confirmed'])
        with self.assertRaises(ArmError):self.service.pose(refresh=True)
        self.service._monitor_once()
        task=self.finish()
        self.assertEqual(task['smoothing']['frames_sent'],25)
        self.assertEqual(task['status'],'sent')
        self.service._query_not_before=0
        for _ in range(2):self.service._monitor_once()
        self.assertEqual(task['status'],'reached')
        self.assertEqual(len(self.service._tasks),1)

    def test_duplicate_request_does_not_start_another_move(self):
        self.begin()
        response=self.service.move('smooth-test',{3:350,4:300},smooth_duration_ms=3000)
        self.assertTrue(response['deduplicated'])
        self.assertEqual(len(self.service._tasks),1)

    def test_interrupted_stream_never_reports_reached(self):
        self.begin()
        with patch.object(self.service,'_exchange',side_effect=RuntimeError('write failed')):
            with self.assertLogs('arm_service.service',level='ERROR'):
                task=self.finish()
        self.assertEqual(task['status'],'outcome_unknown')
        self.assertFalse(task['feedback_confirmed'])
        self.assertFalse(task['_smoothing'])

    def test_legacy_move_is_unchanged_and_http_option_is_parsed(self):
        parsed=parse_command('move',{'request_id':'legacy','targets':[{'id':3,'position':200}]})
        self.assertEqual(parsed['smooth_duration_ms'],0)
        response=self.service.move('legacy',{3:200})
        self.assertNotIn('smoothing',response['task'])
        self.assertEqual(self.service.transport.positions[3],200)
        parsed=parse_command('move',{'request_id':'new','targets':[{'id':3,'position':200}],
                                    'smooth_duration_ms':3000})
        self.assertEqual(parsed['smooth_duration_ms'],3000)


if __name__=='__main__':unittest.main()
