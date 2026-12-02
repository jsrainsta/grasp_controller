"""Bounded recapture, readiness and task isolation checks without hardware."""
import unittest
from unittest.mock import Mock, patch

import receive_photo as rp


class RecaptureTests(unittest.TestCase):
    def test_corrupt_base64_is_retryable_and_other_requests_are_ignored(self):
        session = rp.CaptureSession('new')
        self.assertIsNone(session.accept({'type': 'photo_end', 'request_id': 'old'}))
        session.accept(dict(type='capture_accepted', request_id='new', seq=1, version=1))
        session.accept(dict(type='photo_begin', request_id='new', seq=1, version=1,
                            image_width=640, image_height=480, size=4, chunks=1, chunk_size=384))
        with self.assertRaises(rp.PhotoDataError):
            session.accept(dict(type='photo_chunk', request_id='new', seq=1, index=0, data='broken'))

    def test_invalid_jpeg_is_not_submitted_to_callback(self):
        connection = Mock()
        connection.write.side_effect = lambda data: len(data)
        connection.read_until.return_value = b'{"type":"photo_end"}\n'
        session = Mock(seq=1, begun=True)
        session.accept.return_value = {'data': b'bad', 'size': 3}
        callback = Mock()
        import jpeg_integrity
        with patch.object(rp, 'exchange_ping', return_value={'busy': False, 'capabilities': ['capture']}), \
                patch.object(rp, 'CaptureSession', return_value=session), \
                patch.object(rp, 'save_photo', return_value='bad.jpg'), \
                patch.object(jpeg_integrity, 'check_jpeg', return_value={'valid': False}):
            with self.assertRaises(rp.PhotoDataError):
                rp._receive_requested_photo_once(connection, '.', boot_wait=0,
                                                  on_requested_photo=callback)
        callback.assert_not_called()

    def test_data_error_recaptures_once_with_same_exposure_and_callbacks(self):
        callback = Mock()
        with patch.object(rp, '_receive_requested_photo_once',
                          side_effect=[rp.PhotoDataError('Base64'), 'fresh.jpg']) as once, \
                patch.object(rp, '_wait_capture_idle') as ready:
            result = rp._receive_requested_photo(object(), '.', boot_wait=5,
                                                 on_requested_photo=callback, exposure_scale=.5)
        self.assertEqual(result, 'fresh.jpg')
        ready.assert_called_once()
        self.assertEqual(len(once.call_args_list), 2)
        self.assertEqual(once.call_args_list[0].args[4], 5)
        self.assertEqual(once.call_args_list[1].args[4], 0)
        self.assertIs(once.call_args_list[1].args[6], callback)
        self.assertEqual(once.call_args_list[1].args[7], .5)

    def test_second_corrupt_photo_stops(self):
        with patch.object(rp, '_receive_requested_photo_once',
                          side_effect=rp.PhotoDataError('JPEG')) as once, \
                patch.object(rp, '_wait_capture_idle'):
            with self.assertRaisesRegex(rp.CaptureError, '补拍一次'):
                rp._receive_requested_photo(object(), '.')
        self.assertEqual(once.call_count, 2)

    def test_normal_capture_error_never_retries(self):
        with patch.object(rp, '_receive_requested_photo_once',
                          side_effect=rp.CaptureError('ACK timeout')) as once, \
                patch.object(rp, '_wait_capture_idle') as ready:
            with self.assertRaises(rp.CaptureError):
                rp._receive_requested_photo(object(), '.')
        once.assert_called_once()
        ready.assert_not_called()

    def test_cannot_retry_without_ready(self):
        with patch.object(rp, '_receive_requested_photo_once',
                          side_effect=rp.PhotoDataError('bad chunk')) as once, \
                patch.object(rp, '_wait_capture_idle', side_effect=rp.CaptureError('busy')):
            with self.assertRaises(rp.CaptureError):
                rp._receive_requested_photo(object(), '.')
        once.assert_called_once()

    def test_waits_through_busy_and_consumes_matching_pong(self):
        with patch.object(rp, 'exchange_ping', side_effect=[
                {'busy': True}, {'busy': False, 'capabilities': ['capture']}]) as ping, \
                patch.object(rp.time, 'sleep'):
            rp._wait_capture_idle(object())
        self.assertEqual(ping.call_count, 2)
        self.assertNotEqual(ping.call_args_list[0].args[1], ping.call_args_list[1].args[1])

    def test_success_never_waits_for_recovery(self):
        with patch.object(rp, '_receive_requested_photo_once', return_value='ok.jpg'), \
                patch.object(rp, '_wait_capture_idle') as ready:
            self.assertEqual(rp._receive_requested_photo(object(), '.'), 'ok.jpg')
        ready.assert_not_called()


if __name__ == '__main__':
    unittest.main()
