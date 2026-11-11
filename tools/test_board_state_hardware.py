"""Stopped-board snapshot checks (COM8). Sends targets/queries; never starts the motor.
Requires the default zero/gain configuration. Restores default registers and Mode 0.
"""
import sys,time,json,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gui_tuner import SerialWorkbenchHub
def main():
    hub=SerialWorkbenchHub(); cases=[]
    def wait(name,predicate,timeout=1.5):
     start=time.time()
     while time.time()-start<timeout:
      st=hub.board_state
      if st and predicate(st) and hub.command_sent_at==0:
       assert st['fsm']==0 and st['flags']&1==0, 'Unexpected enabled motor'
       cases.append(dict(name=name,latency_s=round(time.time()-start,4),state=dict(st)))
       print(name,'PASS',round(time.time()-start,3),'mode',st['mode'],'target',st['mode2_target_q16'],'query',st['query_seq'],flush=True);return st
      time.sleep(.005)
     raise RuntimeError((name,hub.board_state,hub.pending_query_seq))
    def external(data):
     with hub.lock:
      hub.ser.write(data);hub.ser.flush()
     time.sleep(.005)
    try:
     assert hub.connect('COM8')[0]
     st=wait('initial_full_readback',lambda x:True)
     assert st['zero_config']==3196 and st['k1']==-16500
     hub.send_traj_0x04(0,1024,3,False)
     st=wait('mode2_zero',lambda x:x['mode']==2 and x['mode2_target_q16']==0)
     epoch=st['zero_epoch']
     external(b'Z')
     st=wait('external_sw2_path_auto_sync',lambda x:x['mode2_target_q16']==5719)
     assert st['zero_epoch']==epoch
     external(b'M')
     wait('external_sw4_path_auto_sync',lambda x:x['mode']==3)
     hub.send_traj_0x04(45,1024,3,False)
     wait('mode2_plus45_stays_mode2',lambda x:x['mode']==2 and x['mode2_target_q16']==51472)
     hub.send_m1_trim_0x06(6)
     wait('trim_set_and_applied',lambda x:x['trim_set']==6 and x['trim_applied']==6)
     hub.send_m1_trim_0x06(11)
     wait('trim_restore',lambda x:x['trim_set']==11 and x['trim_applied']==11)
     hub.send_cal_bias_0x05(False,-7)
     wait('disabled_calibration_bias_readback',lambda x:x['cal_bias']==-7 and x['flags']&16==0)
     hub.send_char_cmd('R')
     wait('parameter_reset_keeps_actual_mode2',lambda x:x['mode']==2 and x['uart_mode']==0 and x['cal_bias']==0 and x['zero_config']==3196)
     hub.send_traj_0x04(90,1024,3,False)
     wait('mode2_90',lambda x:x['mode2_target_q16']==102944)
     hub.disconnect();assert hub.connect('COM8')[0]
     wait('reconnect_restores_actual_target',lambda x:x['mode']==2 and x['mode2_target_q16']==102944)
     hub.send_traj_0x04(45,1024,1,True)
     st=wait('mode1_trimmed_target_readback',lambda x:x['mode']==1 and x['effective_target_q16']==52604)
     epoch=st['zero_epoch'];external(b'Z')
     wait('encoder_zero_epoch_readback',lambda x:x['zero_epoch']==epoch+1 and x['target_q16']==51472)
     hub.send_traj_0x04(0,1024,0,True)
     wait('mode0_unchanged_defaults',lambda x:x['mode']==0 and x['active_k1']==-16500 and x['active_k2']==-1020 and x['active_k3']==-600)
     bad=bytearray.fromhex('aa5504000000000400010009');bad[-1]^=1
     previous_query=hub.board_state['query_seq']
     external(bytes(bad)+b'V')
     wait('bad_packet_does_not_change_mode',lambda x:x['mode']==0 and x['query_seq']==previous_query+1)
    finally:
     if hub.is_connected(): hub.send_char_cmd('0');time.sleep(.25)
     final=dict(hub.board_state or {});hub.disconnect()
     (Path(__file__).resolve().parents[1]/'logs/board_state_hardware_checks_20261101.json').write_text(json.dumps({'cases':cases,'final':final},indent=2))
    print('TOTAL',len(cases),'STATE_CRC_ERRORS',hub.state_errors,flush=True)


if __name__ == "__main__":
    main()
