from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from grasp_controller import Coordinator
from vla_text_grounding import pick_box, validate_instruction
from vla_v11_trial import ResidentWorker, Trial, supported_profile, v12_fragment_profile


class VersionedGraspTests(TestCase):
    def test_v20_preserves_instruction_geometry_and_action(self):
        worker=ResidentWorker(18761,"2.0")
        worker.near_context=dict(instruction="帮我拿红霉素软膏",top_mm=[200,0,-20],
                                 length_axis=[1,0,0],up=[0,0,1])
        reply=dict(candidate="smolvla_expert_v20",delta_mm=[1,2,0],phase="align",remaining_mm=[3,4,-20])
        with patch.object(worker,"request",return_value=reply) as req:
            self.assertEqual(worker.predict("image.jpg",{str(i):400+i for i in range(1,7)},"erythromycin"),[1,2,0])
            body=req.call_args.args[2]
            for key,value in worker.near_context.items():
                self.assertEqual(body[key],value)
            self.assertEqual(body["state"],list(range(401,407)))
            self.assertEqual(worker.action_phase,"align")

    def test_v12_resolves_truncated_ocr_only_with_matching_model_box(self):
        box = [281., 94., 413., 408.]
        selection = {"box": box, "text": "洛韦乳膏", "text_confidence": .9967,
                     "text_polygon": [[350, 178], [384, 176], [390, 278], [357, 280]]}
        instruction = "请把阿昔洛韦乳膏夹起来"
        self.assertIsNone(supported_profile(selection, instruction))
        candidate = {"box": box, "profile_id": "med_003"}
        self.assertEqual(v12_fragment_profile(selection, [candidate], instruction)["id"], "med_003")
        self.assertIsNone(v12_fragment_profile(selection, [], instruction))
        self.assertIsNone(v12_fragment_profile(selection, [{**candidate, "profile_id": "erythromycin"}], instruction))
        self.assertIsNone(v12_fragment_profile({**selection, "text": "乳膏"}, [candidate], instruction))

    def test_natural_grasp_phrasing_checks_unregistered_text(self):
        ocr = {"text": "示例新药药盒", "confidence": .98,
               "polygon": [[30, 30], [50, 30], [50, 55], [30, 55]]}
        for instruction in ("请把示例新药药盒夹起来", "帮我抓取示例新药药盒", "麻烦拿起示例新药药盒"):
            chosen, evidence = pick_box(validate_instruction(instruction), [ocr], [], [[10, 10, 80, 90]])
            self.assertEqual(chosen, [10, 10, 80, 90])
            self.assertIsNone(supported_profile(evidence, instruction))

    def test_unsafe_or_ambiguous_instruction_stops(self):
        for request in ("不要抓红霉素软膏", "先把红霉素夹起来再拿阿昔洛韦",
                        "把左边和右侧的药盒抓起来", "这药能不能抓"):
            with self.assertRaises(ValueError):
                validate_instruction(request)

    def test_unprofiled_package_preview_stops_before_motion_planning(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        with TemporaryDirectory() as temp:
            worker = Mock()
            worker.query.return_value = {"boxes": []}
            proposed = {"text": "示例新药药盒", "box": [10, 10, 90, 110]}
            with patch("vla_v11_trial.Grounding") as grounding:
                grounding.return_value.select.return_value = proposed
                sender = Mock()
                trial = Trial({"arm_url": "local"}, Path(temp) / "preview.json",
                              "请夹取示例新药药盒", preview=True,
                              worker_factory=lambda _: worker, sender=sender)
                trial.observe = Mock(return_value=({"image": "frame.jpg"},
                    {"joint_median": {"1": 385, "2": 496}}))
                result = trial.run(SimpleNamespace())
            self.assertEqual(result["status"], "identified_without_grasp_profile")
            sender.assert_not_called()

    def test_versioned_preview_dispatches_without_old_hardware_pipeline(self):
        with TemporaryDirectory() as temp:
            for version in ("1.1", "1.15", "1.16", "1.2", "1.3", "1.4", "2.0","2.1"):
                with self.subTest(version=version):
                    config = {"results_dir": temp, "vla_version": version, "instruction": "把红霉素软膏夹起来"}
                    coordinator = Coordinator(config)
                    with patch("vla_v11_trial.run_pipeline", return_value={"status": "proposal_preview"}) as run:
                        result = coordinator.run_pipeline({}, {"run_id": "abc"}, preview=True)
                    self.assertEqual(result["status"], "proposal_preview")
                    run.assert_called_once_with(config, Path(temp)/"abc_pipeline.json", config["instruction"], preview=True)

    def test_resident_worker_checks_model_version(self):
        for version in ("1.16", "1.2", "1.3", "1.4", "2.0","2.1"):
            worker = ResidentWorker(18761, version)
            with patch.object(worker, "request", return_value={"ready": "1.1"}):
                with self.assertRaisesRegex(RuntimeError, "版本不匹配"):
                    worker.start()
            with patch.object(worker, "request", return_value={"ready": "1.1", "versions": ["1.1", version]}) as request:
                worker.start()
                worker.query("propose", image="frame.jpg")
                self.assertEqual(request.call_args.args[2]["version"], version)

    def test_trial_runs_from_instruction_to_hold_report_with_simulated_io(self):
        from unittest.mock import Mock
        import numpy as np

        with TemporaryDirectory() as temp:
            worker = Mock()
            worker.query.side_effect = [
                {"boxes": [{"box": [100, 80, 500, 420]}]},
                {"goal": [200, 12, 10, -65]},
                {"phase": "descend_small_step", "delta_mm": [0, 0, -4]},
                {"phase": "ready_for_closure_check", "delta_mm": None},
                {"delta_mm": [0, 0, 20]},
                {"confirmed": True},
            ]
            joints = {"1": 385, "2": 496, "3": 156, "4": 140, "5": 425, "6": 505}
            state = {"joint_median": joints, "status": {"data": {
                "capabilities": {"host_smooth_move_supported": True}, "servo_limits": [
                {"id": i, "min": 100, "max": 900} for i in range(1, 7)]}}}
            closed = {**state, "joint_median": {**joints, "1": 490}, "pose_samples": [
                {"data": {"joint_positions": [{"id": 1, "position": 490}]}} for _ in range(5)]}
            packet = {"image": "frame.jpg", "state": list(joints.values())}
            goal = {"targets": {"3": 159}}
            selection = {"text": "红霉素软膏", "box": [200, 80, 440, 420]}
            motion = Path(__file__).with_name("grasp_motion_fixed_placement_trial.json")
            config = {"arm_url": "local", "vla_no_board": True, "vla_support_z_cm": -5, "motion_profile": motion}
            with patch("vla_v11_trial.Grounding") as grounding, \
                 patch("vla_v11_trial.plan_step", return_value=goal), \
                 patch("vla_v11_trial.stable_hold_feedback", return_value=True), \
                 patch("vla_v11_trial.time.sleep"):
                grounding.return_value.select.return_value = selection
                trial = Trial(config, Path(temp) / "pipeline.json", "夹取红霉素软膏",
                              preview=False, worker_factory=lambda _: worker)
                trial.observe = Mock(side_effect=[(dict(packet), state) for _ in range(4)])
                trial.pose = Mock(side_effect=[(np.array([20, 0, 1]), -65)] * 1
                                  + [(np.array([20, 0, -3.2]), -65)] * 4)
                trial.hover_paths = Mock(return_value=[{"3": 158}, {"3": 159}])
                trial.near_motion = Mock(return_value=goal)
                trial.move = Mock(side_effect=[state, state, closed, closed])
                trial.read = Mock(return_value=closed)
                result = trial.run(None)
            self.assertEqual(result["status"], "vla11_held_candidate")
            self.assertEqual([call.args[2] for call in trial.move.call_args_list],
                             ["pre_approach", "near_correction", "close", "lift"])
            self.assertEqual(trial.move.call_args_list[0].args[0], {"3": 159})
            self.assertEqual(trial.move.call_args_list[0].kwargs, {"smooth_duration_ms": 3000})
            self.assertFalse(result["travel_allowed"])

    def test_live_board_handoff_reuses_guarded_near_and_verifier(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            registered = directory / "registered.json"
            approach = directory / "approach.json"
            verification = directory / "verify.json"
            verification.write_text(json.dumps({"grasp_confirmed": True, "jaw_target": 520}))
            camera = SimpleNamespace(port="mock")
            trial = Trial({"arm_url": "local"}, directory / "pipeline.json",
                          "抓取红霉素软膏", preview=False, worker_factory=lambda _: Mock())
            self.assertTrue(trial.use_board)
            trial.observe = Mock(return_value=({"image": "hover.jpg"}, None))
            with patch("guarded_visual_approach.main", return_value=approach) as near, \
                 patch("verify_same_box_grasp.main", return_value=verification) as verify:
                result = trial.grasp_with_board(camera, registered)
            self.assertIn("--vla", near.call_args.args[0])
            self.assertIs(near.call_args.kwargs["vla_policy"], trial.worker)
            self.assertEqual(verify.call_args.args[0][0], str(approach))
            self.assertEqual(result["status"], "held_verified")
            trial.raw = True
            with patch("guarded_visual_approach.main", return_value=approach) as near, \
                 patch("verify_same_box_grasp.main", return_value=verification):
                trial.grasp_with_board(camera, registered)
            self.assertIn("--vla-raw", near.call_args.args[0])

    def test_no_board_raw_motion_preserves_model_delta(self):
        import numpy as np
        from unittest.mock import Mock
        with TemporaryDirectory() as temp:
            trial = Trial({"arm_url": "local", "vla_raw": True, "vla_no_board": True,
                           "vla_support_z_cm": 0}, Path(temp) / "report.json",
                          "夹取红霉素软膏", preview=True, worker_factory=lambda _: Mock())
            trial.pose = Mock(return_value=(np.array([20., 0., 5.]), -65))
            trial.limits = Mock(return_value={})
            with patch("vla_v11_trial.choose_step") as choose:
                trial.near_motion({"joint_median": {}},
                                  {"phase": "align_horizontally", "delta_mm": [20., 30., -12.]}, {})
            np.testing.assert_allclose(choose.call_args.args[2], [2., 3., -1.2])
            self.assertEqual(choose.call_args.kwargs, {"horizontal_only": False, "allow_step_scaling": False})

    def test_versioned_hold_result_records_evidence_and_deduplicates(self):
        with TemporaryDirectory() as temp:
            config = {"results_dir": temp, "vla_version": "1.1"}
            result = {"status": "vla11_held_candidate", "target": {"id": "erythromycin", "name": "红霉素软膏"}}
            event = {"type": "arrival", "status": "OK", "request_id": "r1", "instruction": "夹起红霉素软膏"}
            coordinator = Coordinator(config, runner=lambda *_: result)
            self.assertFalse(coordinator.handle(event)["travel_allowed"])
            self.assertTrue(coordinator.handle(event)["deduplicated"])
            with self.assertRaises(ValueError):
                coordinator.handle({**event, "instruction": "抓取阿昔洛韦乳膏"})
