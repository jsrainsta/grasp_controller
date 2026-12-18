"""Regression checks for selecting one detected package and applying its height."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from grasp_medicine import confirmed_target, loaded_jaw_band, medicine, motion_for_box
from verify_same_box_grasp import stable_loaded
import numpy as np
from observe_grasp_target import choose_rim_by_text, detection_face_filter, select_detection
import observe_grasp_target as observation


class MedicineDetectionTests(unittest.TestCase):
    def test_custom_target_outside_defaults_can_compute_feedback_band(self):
        self.assertEqual(loaded_jaw_band(530),(490,520))
        self.assertEqual(loaded_jaw_band(490),(450,480))
        self.assertTrue(stable_loaded([475]*4,loaded_jaw_band(490)))

    def test_close_feedback_bounds(self):
        self.assertTrue(stable_loaded([501]*5,loaded_jaw_band(515)))
        self.assertFalse(stable_loaded([501,505,505,505,505],loaded_jaw_band(515)))
        settings=(('阿昔洛韦乳膏',520,480,510),('红霉素软膏',520,480,510),
                  ('丁酸氢化可的松乳膏',515,475,505))
        for name,target,lower,upper in settings:
            with self.subTest(name=name):
                self.assertEqual(medicine(name)['close_target'],target)
                band=loaded_jaw_band(target)
                self.assertEqual(band,(lower,upper))
                self.assertTrue(stable_loaded([lower]*4,band))
                self.assertFalse(stable_loaded([lower-1]*4,band))
                self.assertTrue(stable_loaded([upper-1,upper,upper,upper],band))
                self.assertFalse(stable_loaded([target]*4,band))
                self.assertFalse(stable_loaded([upper+1]*4,band))

    def test_ocr_resolves_only_unique_full_name_location(self):
        left=(None,{'corners_pixel':np.array([[0,0],[80,0],[80,60],[0,60]],np.float32)})
        right=(None,{'corners_pixel':np.array([[30,0],[110,0],[110,60],[30,60]],np.float32)})
        name='阿昔洛韦乳膏'
        line={'text':name,'confidence':.9,'polygon':[[75,20],[90,20],[90,30],[75,30]]}
        self.assertIs(choose_rim_by_text([left,right],[line],name)[0],right)
        line['polygon']=[[40,20],[60,20],[60,30],[40,30]]
        self.assertEqual(choose_rim_by_text([left,right],[line],name),(None,1,2))

    @patch('observe_grasp_target.image_detections')
    def test_requested_class_is_selected_and_duplicate_is_rejected(self, infer):
        requested=medicine('红霉素软膏')
        red={'class_id':1,'confidence':.8,'xyxy':[10,10,110,50]}
        other={'class_id':0,'confidence':.95,'xyxy':[110,10,210,50]}
        infer.return_value=[other,red]
        detection=select_detection('photo.jpg',requested)
        accepts=detection_face_filter(detection)
        self.assertTrue(accepts([[12,15],[115,15],[115,43],[12,43]]))
        self.assertFalse(accepts([[120,15],[190,15],[190,43],[120,43]]))
        infer.return_value=[other,red,{**red,'xyxy':[20,70,120,110]}]
        self.assertEqual(select_detection('photo.jpg',requested)['status'],'ambiguous')

    def test_shorter_box_shifts_contact_while_respecting_floor(self):
        target=medicine('丁酸氢化可的松乳膏')
        self.assertEqual(target['dimensions_cm'],(12.,3.3,2.4))
        motion={'minimum_nominal_pad_height_cm':1.,
                'grasp_region':{'tcp_height_target_cm':2.,'tcp_height_range_cm':[1.,2.25]}}
        obs={'geometry':{'assumed_box_dimensions_cm':target['dimensions_cm']}}
        tuned=motion_for_box(motion,obs)
        self.assertEqual(tuned['grasp_region']['tcp_height_target_cm'],1.9)
        self.assertEqual(tuned['grasp_region']['tcp_height_range_cm'],[1.,2.15])
        self.assertEqual(motion['grasp_region']['tcp_height_target_cm'],2.)

    def test_yolo_miss_runs_ocr_for_requested_medicine_on_same_image(self):
        for name in ('红霉素软膏', '丁酸氢化可的松乳膏'):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = medicine(name)
                photo = root / 'fresh.jpg'
                self.assertTrue(cv2.imwrite(str(photo), np.zeros((480,640,3), dtype=np.uint8)))
                calibration = root / 'calibration.json'
                calibration.write_text(json.dumps({'candidates':[{'mount_hypothesis':'pitch_tool',
                    'max_validation_position_cm':0, 'max_validation_orientation_deg':0}]}), encoding='utf-8')
                ocr = {'target_selection':{'status':'target_found','recognized_id':target['id']},
                       'lines':[{'text':name,'confidence':.9,'polygon':[[10,10],[20,10],[20,20],[10,20]]}]}
                feedback = {'joint_median':{'2':496}, 'joint_span':{'2':0}, 'joint_mad':{'2':0}}
                camera = SimpleNamespace(capture=lambda *_: {'status':'captured','image_path':str(photo)})
                with patch.object(observation,'ROOT',root), \
                     patch.object(observation,'read_arm',return_value=feedback), \
                     patch.object(observation,'check_jpeg',return_value={'valid':True}), \
                     patch.object(observation,'image_detections',return_value=[]), \
                     patch.object(observation,'tie_ocr_runner') as ocr_runner, \
                     patch.object(observation,'locate',return_value={'metric_candidates':[]}) as locate:
                    ocr_runner.return_value.run.return_value = ocr
                    observation.main(['--calibration',str(calibration),'--yolo',name],camera=camera)
                ocr_runner.assert_called_once_with(target['id'])
                ocr_runner.return_value.run.assert_called_once_with(photo,root/'ocr_results')
                self.assertEqual(locate.call_args.kwargs['ocr_target'],target)
                report = json.loads(next((root/'vision_grasp_results').glob('*.json')).read_text(encoding='utf-8'))
                self.assertEqual(report['yolo_attempt']['status'],'target_missing')
                self.assertTrue(confirmed_target(report))
                report['ocr']['target_selection']['recognized_id'] = 'med_003'
                self.assertFalse(confirmed_target(report))

    def test_ocr_box_edges_use_requested_dimensions_and_reject_two_label_locations(self):
        target = medicine('丁酸氢化可的松乳膏')
        length,width,height = target['dimensions_cm']
        intrinsic = json.loads((observation.ROOT/'camera_calibration_results'/
                                 'diagnostic_20261026_58dc9618/intrinsics_candidate.json').read_text(encoding='utf-8'))
        z = 32. - height
        corners = np.array([[-length/2,-width/2,z],[length/2,-width/2,z],
                            [length/2,width/2,z],[-length/2,width/2,z]])
        pixels,_ = cv2.projectPoints(corners,np.zeros(3),np.zeros(3),
            np.array(intrinsic['camera_matrix_px']),np.array(intrinsic['distortion_coefficients']))
        pixels = pixels.reshape(4,2)
        polygon = (pixels.mean(axis=0) + .25 * (pixels - pixels.mean(axis=0))).tolist()
        label = {'text':target['name'],'confidence':.9,'polygon':polygon}
        board = np.eye(4)
        board[2,3] = 32.
        handeye = {'T_mount_camera_cm':np.eye(4),'T_base_board_cm':board}
        image = np.zeros((480,640,3), dtype=np.uint8)
        outline = {'candidates':[{'corners_pixel':pixels.tolist()}]}
        with patch.object(observation,'robot_frame',return_value=np.eye(4)), \
             patch.object(observation,'detect',side_effect=lambda *_args,**_kw:dict(outline)) as detect:
            result = observation.locate(image,{'lines':[label]}, {}, handeye,ocr_target=target)
            self.assertIsNotNone(result['selected'])
            self.assertEqual(result['assumed_box_dimensions_cm'],[12.,3.3,2.4])
            self.assertEqual(detect.call_args.args[2],target['name'])
            second_label = {**label,'polygon':(np.asarray(polygon) + [300,0]).tolist()}
            ambiguous = observation.locate(image,{'lines':[label,second_label]}, {}, handeye,ocr_target=target)
            self.assertIsNone(ambiguous['selected'])
