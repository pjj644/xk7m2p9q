"""Mode 3 diagnostic: explicit port, zero trim, pre-start origin, CRC snapshots."""
import argparse, csv, json, math, re, sys, time
from pathlib import Path
import serial
from board_state_protocol import decode_state

p = argparse.ArgumentParser()
p.add_argument('--port', required=True)
p.add_argument('--amp', type=float, default=0)
p.add_argument('--seconds', type=float, default=30)
p.add_argument('--tag', required=True)
p.add_argument('--expect-drive', type=int)
p.add_argument('--expect-k3', type=int)
a = p.parse_args()
if not 0 <= a.amp <= 120 or a.seconds < 10:
    p.error('amplitude 0..120; duration >=10 seconds')
out = Path(__file__).resolve().parents[1] / 'scratch/mode3_config_1040'
out.mkdir(parents=True, exist_ok=True)
rows = []
fast_rows = []
fast_pattern = re.compile(r'^S=(\d) EN=(\d).*?ADC=(\d+) ZR=(\d+).*?PLS=([+-]?\d+) PWM=([+-]?\d+)')
steady = None
stage = 'prepare'
error = None
invalid_states = []
s = serial.Serial(a.port, 115200, timeout=.15)

def frame(cmd, payload):
    s.write(bytes([0xaa, 0x55, cmd]) + payload + bytes([(cmd + sum(payload)) & 255]))
    s.flush()

def traj(amp, mode):
    import struct
    frame(4, struct.pack('>iHBB', round(math.radians(amp)*65536), 5000, mode, 0))

def read():
    line = s.readline().decode('ascii', errors='replace').strip()
    if not line.startswith('[STATE]'):
        m=fast_pattern.search(line)
        if m:
            fsm,en,adc,zero,pls,pwm=map(int,m.groups())
            if fsm<=3 and en<=1 and 0<=adc<4096 and 0<=zero<4096 and abs(pwm)<=1000:
                now=time.monotonic()
                delta=(adc-zero+2048)%4096-2048
                fast_rows.append(dict(host_time=now,stage=stage,fsm=fsm,enabled=en,
                                      adc=adc,zero=zero,pulse_count=pls,pwm=pwm,
                                      theta_deg=delta*360/4096,
                                      eval_time=now-steady if steady is not None else -1))
                if stage=='mode3' and fsm==2 and abs(delta*360/4096)>14:
                    raise RuntimeError('fast telemetry angle bound exceeded')
        return None
    try:
        r = decode_state(line)
    except ValueError as exc:
        invalid_states.append(str(exc))
        return None
    r['host_time'] = time.monotonic()
    r['stage'] = stage
    if steady is not None:
        r['eval_time'] = r['host_time'] - steady
    rows.append(r)
    return r

try:
    s.write(b'0'); traj(0, 0); frame(6, b'\x00\x00')
    end = time.monotonic()+3
    while time.monotonic() < end:
        r = read()
        if r and r['mode']==0 and r['fsm']==0 and r['trim_applied']==0 and r['pwm']==0:
            before_epoch=r['zero_epoch']; break
    else:
        raise RuntimeError('stopped/trim confirmation failed')
    s.write(b'ZV'); end=time.monotonic()+3
    while time.monotonic()<end:
        r=read()
        if r and r['zero_epoch']!=before_epoch and r['mode']==0 and r['trim_applied']==0 and abs(r['pulse_count'])<=2 and r['pwm']==0:
            break
    else:
        raise RuntimeError('encoder zero epoch did not advance')
    origin_epoch=r['zero_epoch']
    print('PRESTART_CONFIRMED', origin_epoch, r['trim_applied'], flush=True)
    stage = 'swingup'; s.write(b'1'); end=time.monotonic()+30; balanced=None
    while time.monotonic()<end:
        r=read()
        if not r: continue
        if r['fsm']==2:
            if balanced is None: balanced=r['host_time']
            if r['host_time']-balanced>=6: break
        else: balanced=None
    else: raise RuntimeError('balance acquisition failed')
    return_limit=min(500,max(200,abs(r['pulse_count']*360/1040)+60))
    stage='mode3'; traj(a.amp, 2); start=time.monotonic(); lastprint=0
    while time.monotonic()-start<90+a.seconds:
        r=read()
        if not r: continue
        if r['mode'] != 3: continue
        if r['trim_applied']!=0: raise RuntimeError('trim contamination')
        if r['zero_epoch']!=origin_epoch: raise RuntimeError('origin changed after swing-up')
        if a.expect_drive is not None and r['effective_target_q16']!=a.expect_drive: raise RuntimeError('firmware drive mismatch')
        if a.expect_k3 is not None and r['flags'] & (1<<12) and r['active_k3']!=a.expect_k3: raise RuntimeError('firmware gain mismatch')
        theta=abs(r['theta_q16'])*180/(math.pi*65536)
        deg=r['pulse_count']*360/1040
        if r['fsm']!=2 or theta>14 or abs(deg)>(max(200,a.amp+60) if steady else return_limit):
            raise RuntimeError('balance/angle bound exceeded')
        if r['flags'] & (1<<12) and steady is None:
            steady=r['host_time']; print('RAMP_DONE', round(steady-start,3), 'drive',r['effective_target_q16'], flush=True)
        if r['host_time']-lastprint>=2:
            print('SAMPLE', round(r.get('eval_time',-1),2),round(deg,2),round(theta,2),r['pwm'],flush=True)
            lastprint=r['host_time']
        if steady and r['host_time']-steady>=a.seconds: break
    else: raise RuntimeError('mode3 startup timeout')
except Exception as e:
    error=str(e); print('TEST_ERROR',error,flush=True)
finally:
    stage='stop'
    for _ in range(3): s.write(b'0'); time.sleep(.03)
    end=time.monotonic()+2
    stopped=False
    while time.monotonic()<end:
        r=read()
        if r and r['fsm']==0 and r['pwm']==0:
            stopped=True; break
    s.close()
    (out/(a.tag+'.json')).write_text(json.dumps(rows),encoding='utf-8')
    (out/(a.tag+'_fast.json')).write_text(json.dumps(fast_rows),encoding='utf-8')
    fields=['uptime_ms','eval_time','pulse_count','theta_q16','alpha_ref_q16','dalpha_ref_q16','target_q16','effective_target_q16','trim_applied','pwm','active_k3','active_k4','stage']
    with (out/(a.tag+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    test=[r for r in rows if r['stage']=='mode3' and r.get('eval_time',-1)>=5]
    if test:
        ys=[r['pulse_count']*360/1040 for r in test]
        rms=[]
        for r,y in zip(test,ys):
            drive=r['effective_target_q16']
            phase=math.atan2(r['alpha_ref_q16'],r['dalpha_ref_q16']/(2*math.pi*.2)) if drive else 0
            ref=a.amp*math.sin(phase-2*math.pi*4/128) if drive else 0
            rms.append((y-ref)**2)
        print('RESULT',json.dumps(dict(n=len(test),min=min(ys),max=max(ys),half_pp=(max(ys)-min(ys))/2,mean=sum(ys)/len(ys),rms_phase_reconstructed=math.sqrt(sum(rms)/len(rms)),max_theta=max(abs(r['theta_q16'])*180/(math.pi*65536) for r in test),stopped=stopped,error=error)),flush=True)
    fast_test=[r for r in fast_rows if r['stage']=='mode3' and r['eval_time']>=5]
    print('FAST_RESULT',json.dumps(dict(n=len(fast_test),max_theta=max((abs(r['theta_deg']) for r in fast_test),default=None))),flush=True)
    meta=dict(port=a.port,amplitude_deg=a.amp,duration_s=a.seconds,error=error,stopped=stopped,valid_states=len(rows),invalid_states=len(invalid_states),decode_errors=sorted(set(invalid_states)))
    (out/(a.tag+'_meta.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('LOG',out/(a.tag+'.json'),flush=True)
    print('STATUS',json.dumps(meta),flush=True)
if error or not stopped: sys.exit(1)
