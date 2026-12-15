from unittest import TestCase
from unittest.mock import Mock
from vla_v11_trial import Trial

class ObservationTests(TestCase):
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
