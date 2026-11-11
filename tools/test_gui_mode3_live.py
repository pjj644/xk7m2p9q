"""Mode 3 physical targets/compensation and state-v2 compatibility; no motor use."""
import binascii
import math
import struct
import time
import unittest
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch
import gui_tuner
from board_state_protocol import STATE_FIELDS_V2, decode_state
from test_gui_mode2 import SerialSink, state_line


def state_v2(sequence=1, **updates):
    state = decode_state(state_line())
    state.update(mode=3, mode3_live_target_q16=0, mode3_offset_q16=0,
                 mode3_control_flags=0, mode3_applied_reference_q16=0)
    state.update(updates)
    words = [0x20035, sequence] + [state[k] & 0xffffffff for k in STATE_FIELDS_V2]
    payload = struct.pack('>' + 'I'*len(words), *words)
    return f'[STATE] {payload.hex().upper()}*{binascii.crc_hqx(payload, 0xffff):04X}'


class Mode3LiveTests(unittest.TestCase):
    def setUp(self):
        self.hub = gui_tuner.SerialWorkbenchHub()
        self.sink = SerialSink()
        self.hub.ser = self.sink
        self.hub.running = True
        self.hub._parse_and_dispatch(state_v2())

    def test_decoder_accepts_old_and_new_signed_fields_and_rejects_corruption(self):
        self.assertEqual(decode_state(state_line())['version'], 1)
        state = decode_state(state_v2(mode3_live_target_q16=-12345, mode3_offset_q16=-4575))
        self.assertEqual((state['version'], state['mode3_live_target_q16'], state['mode3_offset_q16']), (2,-12345,-4575))
        with self.assertRaises(ValueError): decode_state(state_v2()[:-4] + '0000')
        payload = bytearray.fromhex(state_line().split()[1].split('*')[0]); payload[1] = 2
        with self.assertRaises(ValueError): decode_state(f'[STATE] {payload.hex()}*{binascii.crc_hqx(payload,0xffff):04X}')

    def test_target_and_offset_wire_units_and_no_optimistic_application(self):
        before = self.hub.traj_state.copy()
        for command, degrees in ((7,-360),(7,12),(7,360),(8,-30),(8,4),(8,30)):
            self.assertTrue(self.hub.send_mode3_value(command, degrees)[0])
            packet = self.sink.packets[-2]
            self.assertEqual(packet[:3], bytes((0xaa,0x55,command)))
            self.assertEqual(len(packet), 8)
            self.assertEqual(packet[-1],sum(packet[2:-1])&255)
            self.assertAlmostEqual(struct.unpack('>i',packet[3:7])[0]/65536, math.radians(degrees),delta=1/65536)
            self.assertEqual(self.sink.packets[-1],b'V')
            self.assertEqual(self.hub.traj_state,before)

    def test_manual_ideal_remains_12_when_compensated_control_is_16(self):
        q = lambda d: round(math.radians(d)*65536)
        self.hub._parse_and_dispatch(state_v2(2, fsm=2, flags=1, trim_applied=37,
            target_q16=q(25), mode3_control_flags=1, mode3_live_target_q16=q(12),
            mode3_offset_q16=q(4), mode3_applied_reference_q16=round(q(16)*.26)))
        trajectory = self.hub.traj_state
        self.assertEqual(trajectory['source_mode'],'manual')
        self.assertEqual(trajectory['phase'],'manual')
        self.assertAlmostEqual(trajectory['amplitude_deg'],25,delta=.002)
        self.assertAlmostEqual(trajectory['reference']['position_deg'],12,delta=.002)
        self.assertAlmostEqual(trajectory['reference']['control_position_deg'],16,delta=.005)
        self.assertEqual(trajectory['reference']['center_deg'],0)
        self.assertAlmostEqual(trajectory['offset_deg'],4,delta=.002)

    def test_manual_target_reports_return_pending_until_capture_sequence_finishes(self):
        self.hub._parse_and_dispatch(state_v2(2, fsm=2, flags=1,
            mode3_control_flags=3, mode3_live_target_q16=13726))
        self.assertEqual(self.hub.traj_state['source_mode'], 'manual')
        self.assertEqual(self.hub.traj_state['phase'], 'returning')
        self.assertTrue(self.hub.traj_state['return_pending'])
        self.hub._parse_and_dispatch(state_v2(3, fsm=2, flags=1,
            mode3_control_flags=1, mode3_live_target_q16=13726))
        self.assertEqual(self.hub.traj_state['phase'], 'manual')
        self.assertFalse(self.hub.traj_state['return_pending'])

    def test_sine_blue_center_ignores_compensation_and_old_mode1_trim(self):
        state = decode_state(state_v2(fsm=2, flags=1|(1<<11)|(1<<12), trim_applied=20,
            target_q16=28595,effective_target_q16=7435,alpha_ref_q16=7435,
            dalpha_ref_q16=0,mode3_offset_q16=4575,mode3_applied_reference_q16=8625))
        reference = gui_tuner.mode3_reference(state)
        self.assertEqual(reference['center_deg'],0)
        self.assertAlmostEqual(reference['position_deg'],25*math.cos(math.pi/16),delta=.01)
        self.assertGreater(reference['control_position_deg'],reference['position_deg'])

    def test_invalid_unsupported_stale_or_other_modes_write_nothing(self):
        for command, value in ((7,361),(8,31),(7,float('nan')),(8,float('inf')),(9,0)):
            self.assertFalse(self.hub.send_mode3_value(command,value)[0])
        for frame in (state_line(sequence=2,mode=3), state_v2(3,mode=0), state_v2(4,mode=1),state_v2(5,mode=2)):
            self.hub._parse_and_dispatch(frame)
            self.assertFalse(self.hub.send_mode3_value(7,4)[0])
        self.hub._parse_and_dispatch(state_v2(6)); self.hub.board_received_at = time.time()-2
        self.assertFalse(self.hub.send_mode3_value(8,4)[0])
        self.assertEqual(self.sink.packets,[])

    def test_restore_sine_uses_existing_mode_command_and_waits_for_readback(self):
        self.hub._parse_and_dispatch(state_v2(2,mode3_control_flags=1,mode3_live_target_q16=13726))
        self.assertTrue(self.hub.send_traj_0x04(25,5000,2)[0])
        self.assertEqual(self.hub.traj_state['source_mode'],'manual')
        self.hub._parse_and_dispatch(state_v2(3,mode3_control_flags=0,mode3_offset_q16=4575))
        self.assertEqual(self.hub.traj_state['source_mode'],'sine')
        self.assertAlmostEqual(self.hub.traj_state['offset_deg'],4,delta=.002)

    def test_http_routes_validate_and_write_correct_commands(self):
        with patch.object(gui_tuner,'HUB',self.hub):
            server = ThreadingHTTPServer(('127.0.0.1',0),gui_tuner.WorkbenchRequestHandler)
            thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            try:
                def post(path, body):
                    request=urllib.request.Request(f'http://127.0.0.1:{server.server_port}'+path,
                        json.dumps(body).encode(),{'Content-Type':'application/json'})
                    return json.load(urllib.request.urlopen(request))
                self.assertTrue(post('/api/mode3/live',{'target_deg':12})['ok'])
                self.assertTrue(post('/api/mode3/offset',{'offset_deg':4})['ok'])
                self.assertEqual([p[2] for p in self.sink.packets if len(p)==8],[7,8])
                before=len(self.sink.packets)
                for body in ({},{'offset_deg':'bad'},{'offset_deg':None},{'offset_deg':100}):
                    self.assertFalse(post('/api/mode3/offset',body)['ok'])
                self.assertEqual(before,len(self.sink.packets))
            finally:
                server.shutdown(); server.server_close(); thread.join()

if __name__ == '__main__': unittest.main()
