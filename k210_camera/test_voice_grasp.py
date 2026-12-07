"""ASR02 integration tests; synthetic bytes and fake coordinator only."""
import threading
import unittest
from voice_grasp import VoiceRouter, execution_config, send_error_voice, ERROR_VOICE_FRAME


class VoiceTests(unittest.TestCase):
    def test_temporary_single_byte_bottle_trigger(self):
        calls=[]
        router=VoiceRouter(lambda event:(calls.append(event) or {'status':'ok'}),lambda *a,**k:None,execute=True)
        router.feed(b'\x04');router.wait()
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]['target_id'],'omeprazole_bottle')

    def setUp(self):
        self.logs=[];self.calls=[]
        self.log=lambda kind,**data:self.logs.append((kind,data))

    def test_raw_bytes_map_to_four_existing_targets(self):
        router=VoiceRouter(None,self.log)
        router.feed(bytes([1,1,1,2,1,3,1,4]))
        rows=[r[1] for r in self.logs if r[0]=='command_mapped']
        self.assertEqual([r['medicine_name'] for r in rows],
                         ['阿昔洛韦乳膏','红霉素软膏','丁酸氢化可的松乳膏','奥美拉唑肠溶胶囊'])
        self.assertEqual(len({r['request_id'] for r in rows}),4)

    def test_ascii_digits_and_noise_cannot_trigger_grasp(self):
        router=VoiceRouter(self.calls.append,self.log,execute=True)
        router.feed(b'01 02\r\n\x00\xff')
        self.assertEqual(self.calls,[])

    def test_fragmented_and_combined_commands(self):
        router=VoiceRouter(None,self.log)
        router.feed(b'\x01')
        self.assertFalse(any(k=='command_mapped' for k,_ in self.logs))
        router.feed(b'\x04\x05')
        router.feed(b'\x01\x01\x02')
        rows=[v['medicine_name'] for k,v in self.logs if k=='command_mapped']
        self.assertEqual(rows,['奥美拉唑肠溶胶囊','张开夹爪','红霉素软膏'])

    def test_release_uses_separate_runner_and_failure_notification(self):
        sent=[]
        def release(event):
            self.calls.append(event)
            raise RuntimeError('张爪通信失败')
        router=VoiceRouter(lambda e:self.fail('不能触发抓取'),self.log,execute=True,
                           release_runner=release,notify_failure=lambda:sent.append(True))
        router.feed(b'\x05\x01');router.wait()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0]['type'],'open_gripper')
        self.assertEqual(sent,[True])
        self.assertFalse(router.busy)

    def test_release_http_payload_and_unconfirmed_task(self):
        from tempfile import TemporaryDirectory
        from voice_grasp import open_gripper
        calls=[]
        def sender(base,path,body=None):
            calls.append((base,path,body))
            return {'task':{'status':'reached','task_id':'fake'}}
        with TemporaryDirectory() as folder:
            config={'results_dir':folder,'arm_url':'http://fake/v1/arm'}
            result=open_gripper(config,{'request_id':'voice_test'},sender=sender)
            self.assertEqual(result['status'],'gripper_opened')
            self.assertEqual(calls,[('http://fake/v1/arm','move',{
                'request_id':'voice_test','targets':[{'id':1,'position':385}],'duration_ms':20})])
            with self.assertRaisesRegex(RuntimeError,'未确认到位'):
                open_gripper(config,{'request_id':'voice_test2'},
                             sender=lambda *a:{'task':{'status':'outcome_unknown'}})

    def test_busy_partial_command_is_cleared_at_completion(self):
        done=threading.Event()
        def runner(event):
            done.wait(3)
            return {'status':'ok'}
        router=VoiceRouter(runner,self.log,execute=True)
        try:
            router.feed(b'\x01\x01\x05')
            self.assertEqual(router.pending,b'\x05')
        finally:done.set();router.wait()
        self.assertEqual(router.pending,b'')

    def test_dry_run_does_not_call_runner(self):
        router=VoiceRouter(self.calls.append,self.log)
        router.feed(b'\x01\x01');self.assertEqual(self.calls,[])

    def test_busy_commands_in_same_chunk_and_later_are_not_queued(self):
        done=threading.Event();started=threading.Event();drains=[]
        def run(event):
            self.calls.append(event);started.set();done.wait(3);return {'status':'failed','error':'test only'}
        router=VoiceRouter(run,self.log,execute=True,discard_pending=lambda:drains.append(True))
        try:
            router.feed(b'\x01\x01\x01\x02\x01\x03');self.assertTrue(started.wait(1))
            router.feed(b'\x01\x04');self.assertEqual(len(self.calls),1)
            self.assertEqual(sum(k=='ignored_busy' for k,_ in self.logs),3)
        finally:done.set();router.wait()
        self.assertEqual(len(drains),1)
        self.assertFalse(router.busy)
        self.assertEqual(self.calls[0]['target_id'],'med_003')

    def test_duplicate_byte_has_bounded_debounce(self):
        now=[100.]
        router=VoiceRouter(None,self.log,clock=lambda:now[0])
        router.feed(b'\x01\x01\x01\x01');now[0]+=2;router.feed(b'\x01\x01')
        self.assertEqual(sum(k=='command_mapped' for k,_ in self.logs),2)

    def test_runner_error_is_logged_without_retry(self):
        def broken(event):self.calls.append(event);raise RuntimeError('serial result unknown')
        router=VoiceRouter(broken,self.log,execute=True)
        router.feed(b'\x01\x01');router.wait()
        self.assertEqual(len(self.calls),1)
        self.assertTrue(any(k=='grasp_dispatch_failed' for k,_ in self.logs))

    def test_camera_is_explicit_and_cannot_share_voice_port(self):
        with self.assertRaisesRegex(ValueError,'明确'):execution_config({'camera_port':'auto'},'COM14')
        with self.assertRaisesRegex(ValueError,'不能相同'):execution_config({'camera_port':'com14'},'COM14')
        self.assertEqual(execution_config({'camera_port':'auto'},'COM14','COM10')['camera_port'],'COM10')

    def test_failed_task_sends_error_voice_once(self):
        sent=[]
        router=VoiceRouter(lambda event:{'status':'failed','error':'camera failed'},self.log,execute=True,
                           notify_failure=lambda:sent.append(ERROR_VOICE_FRAME))
        router.feed(b'\x01\x01');router.wait()
        self.assertEqual(sent,[bytes.fromhex('AA 55 01 01 55 AA')])

    def test_runner_exception_also_sends_error_voice_once(self):
        sent=[]
        def broken(event):raise RuntimeError('HTTP refused')
        router=VoiceRouter(broken,self.log,execute=True,notify_failure=lambda:sent.append(True))
        router.feed(b'\x01\x01');router.wait()
        self.assertEqual(sent,[True])

    def test_success_or_waiting_for_confirmation_does_not_send_error_voice(self):
        for status in ('held_verified','bottle_trial_completed','awaiting_stow_confirmation','stowed_verified'):
            with self.subTest(status=status):
                sent=[]
                router=VoiceRouter(lambda event:{'status':status},self.log,execute=True,
                                   notify_failure=lambda:sent.append(True))
                router.feed(b'\x01\x01');router.wait();self.assertEqual(sent,[])

    def test_notification_failure_preserves_task_error_and_releases_busy(self):
        def broken():raise OSError('voice cable removed')
        router=VoiceRouter(lambda event:{'status':'failed','error':'arm timeout'},self.log,
                           execute=True,notify_failure=broken)
        router.feed(b'\x01\x01');router.wait()
        self.assertFalse(router.busy)
        errors=[row for kind,row in self.logs if kind=='error_voice_failed']
        self.assertEqual(len(errors),1);self.assertEqual(errors[0]['original_error'],'arm timeout')

    def test_binary_frame_and_partial_write_are_not_retried(self):
        from unittest.mock import Mock
        port=Mock();port.write.return_value=6
        send_error_voice(port);port.write.assert_called_once_with(b'\xaa\x55\x01\x01\x55\xaa')
        port.write.reset_mock();port.write.return_value=3
        with self.assertRaisesRegex(RuntimeError,'3/6'):send_error_voice(port)
        self.assertEqual(port.write.call_count,1)

    def test_console_does_not_hide_serial_failure_reason(self):
        import io
        from pathlib import Path
        import tempfile
        from contextlib import redirect_stdout
        from voice_grasp import Journal
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder)/'voice.jsonl')
            stream=io.StringIO()
            try:
                with redirect_stdout(stream):
                    journal('listener_failed',message='停止监听',error='GetOverlappedResult failed: access denied')
            finally:journal.close()
            self.assertIn('停止监听',stream.getvalue())
            self.assertIn('GetOverlappedResult failed',stream.getvalue())


if __name__=='__main__':unittest.main()
