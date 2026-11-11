import sys
import os
import time
import csv
import struct
import serial
import re

TELEMETRY_REGEX = re.compile(
    r"S=(?P<S>\d+)\s+EN=(?P<EN>\d+)\s+CA=(?P<CA>\d+)\s+LM=(?P<LM>\d+)\s+K=(?P<K>[01]{4})\s*\|\s*"
    r"ADC=(?P<ADC>\d+)\s+ZR=(?P<ZR>\d+)\s*\|\s*"
    r"TH=(?P<TH>[+-]?\d+)\s+AL=(?P<AL>[+-]?\d+)\s*\|\s*"
    r"PLS=(?P<PLS>[+-]?\d+)\s+PWM=(?P<PWM>[+-]?\d+)"
    r"(?:\s*\|\s*PK1=(?P<PK1>[+-]?\d+)\s+PK2=(?P<PK2>[+-]?\d+)\s+PK3=(?P<PK3>[+-]?\d+)\s+PK4=(?P<PK4>[+-]?\d+))?"
)

def read_frame(ser):
    line = ser.readline().decode("ascii", errors="ignore").strip()
    if not line:
        return None
    m = TELEMETRY_REGEX.search(line)
    if not m:
        return None
    pls = int(m.group("PLS"))
    return {
        "timestamp": time.time(),
        "state": int(m.group("S")),
        "motor_en": int(m.group("EN")),
        "calib_done": int(m.group("CA")),
        "soft_limit": int(m.group("LM")),
        "key_mask": m.group("K"),
        "raw_adc": int(m.group("ADC")),
        "zero_offset": int(m.group("ZR")),
        "theta_deg": float(m.group("TH")),
        "alpha_deg": float(pls) * (360.0 / 1040.0),
        "pulse_cnt": pls,
        "pwm_duty": int(m.group("PWM")),
        "pk1": int(m.group("PK1")) if m.group("PK1") else 0,
        "pk2": int(m.group("PK2")) if m.group("PK2") else 0,
        "pk3": int(m.group("PK3")) if m.group("PK3") else 0,
        "pk4": int(m.group("PK4")) if m.group("PK4") else 0,
    }

def send_params(ser, k1, k2, k3, k4_min, k4_max, kick):
    payload = struct.pack(">iiiiii", int(k1), int(k2), int(k3), int(k4_min), int(k4_max), int(kick))
    chk_sum = (0x01 + sum(payload)) & 0xFF
    pkt = struct.pack(">BBB", 0xAA, 0x55, 0x01) + payload + struct.pack(">B", chk_sum)
    ser.write(pkt)
    ser.flush()
    time.sleep(0.1)

def send_zero_offset(ser, zero_val):
    val = int(zero_val) & 0x0FFF
    payload = struct.pack(">H", val)
    chk_sum = (0x02 + sum(payload)) & 0xFF
    pkt = struct.pack(">BBB", 0xAA, 0x55, 0x02) + payload + struct.pack(">B", chk_sum)
    ser.write(pkt)
    ser.flush()
    time.sleep(0.1)

def run_test(k3_val=-1600, zero_val=3198, k4_min_val=-4100, k4_max_val=-2800, k2_val=-980, duration=25.0):
    print("="*65)
    print(f"  Testing Online K2={k2_val}, K3={k3_val}, K4_min={k4_min_val}, K4_max={k4_max_val}, ZERO={zero_val} for {duration}s")
    print("="*65)

    import serial.tools.list_ports
    ports = [p.device for p in serial.tools.list_ports.comports() if "CH340" in p.description or p.device in ("COM4", "COM8")]
    port_name = ports[0] if ports else "COM8"
    ser = serial.Serial(port_name, 115200, timeout=0.05)
    ser.reset_input_buffer()
    ser.reset_output_buffer()

    frames = []
    t_start_balance = None
    try:
        # Ensure motor is stopped and pendulum has fallen to hanging position (raw_adc < 1800)
        ser.write(b"E")
        ser.write(b"X")
        ser.flush()
        time.sleep(0.1)
        t_wait_hang = time.time()
        nudged = False
        calm_cnt = 0
        while time.time() - t_wait_hang < 18.0:
            f_chk = read_frame(ser)
            if f_chk:
                if 880 <= f_chk["raw_adc"] <= 965 and abs(f_chk["theta_deg"]) > 158.0:
                    calm_cnt += 1
                    if calm_cnt >= 15: # ~0.75s continuously calm near bottom 916
                        time.sleep(1.5)
                        break
                else:
                    calm_cnt = 0
                if not nudged and (time.time() - t_wait_hang > 1.5) and f_chk["raw_adc"] > 3000:
                    # Gently nudge out of upright stiction lock so it falls to hanging
                    send_zero_offset(ser, 2950)
                    ser.write(b"S")
                    ser.flush()
                    time.sleep(0.15)
                    ser.write(b"E")
                    ser.write(b"X")
                    ser.flush()
                    send_zero_offset(ser, zero_val)
                    nudged = True
            time.sleep(0.05)

        # Send params
        send_params(ser, k1=-16500, k2=k2_val, k3=k3_val, k4_min=k4_min_val, k4_max=k4_max_val, kick=857222)
        print(f"[1] Injected K2 = {k2_val}, K3 = {k3_val}, K4_min = {k4_min_val}, K4_max = {k4_max_val}")
        time.sleep(0.05)
        send_zero_offset(ser, zero_val)
        print(f"[1b] Injected ZERO = {zero_val}")
        time.sleep(0.1)

        print("[2] Clearing arm angle with 'Z'...")
        ser.write(b"Z")
        ser.flush()
        time.sleep(0.2)

        print("[3] Starting motor with 'S' into automatic swing-up...")
        ser.reset_input_buffer()
        ser.write(b"S")
        ser.flush()

        t_launch = time.time()
        captured = False
        last_print = 0.0

        while time.time() - t_launch < 8.0:
            f = read_frame(ser)
            if f:
                if time.time() - last_print >= 1.0:
                    print(f"    [swing] t={time.time()-t_launch:.2f}s S={f['state']} EN={f['motor_en']} ADC={f['raw_adc']} TH={f['theta_deg']} PWM={f['pwm_duty']}")
                    last_print = time.time()
                if f["state"] == 2 and not captured:
                    captured = True
                    t_start_balance = time.time()
                    print(f"[4] Balance captured at t={t_start_balance - t_launch:.2f}s! Running {duration}s evaluation...")
                    f["rel_time"] = 0.0
                    frames.append(f)
                    break
            time.sleep(0.005)

        if not captured:
            print("[FAIL] Pendulum failed to enter balance within 8 seconds!")
            return None

        while True:
            now = time.time()
            elapsed = now - t_start_balance
            if elapsed >= duration:
                break
            f = read_frame(ser)
            if f:
                f["rel_time"] = elapsed
                frames.append(f)
            time.sleep(0.005)

        print(f"[5] Evaluation completed! Collected {len(frames)} frames.")
        print("[6] Executing safety brake stop ('E' / 'X')...")

    finally:
        for _ in range(3):
            ser.write(b"E")
            ser.write(b"X")
            ser.flush()
            time.sleep(0.05)
        ser.close()
        print("[7] Motor safely stopped.")

    # Save CSV
    os.makedirs("logs/tuning/runs", exist_ok=True)
    csv_file = f"logs/tuning/runs/mode0_k3_{k3_val}_15s.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "rel_time", "timestamp", "state", "motor_en", "calib_done", "soft_limit",
            "key_mask", "raw_adc", "zero_offset", "theta_deg", "alpha_deg", "pulse_cnt",
            "pwm_duty", "pk1", "pk2", "pk3", "pk4"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in frames:
            writer.writerow({
                "rel_time": f"{r['rel_time']:.4f}",
                "timestamp": f"{r['timestamp']:.4f}",
                "state": r["state"],
                "motor_en": r["motor_en"],
                "calib_done": r["calib_done"],
                "soft_limit": r["soft_limit"],
                "key_mask": r["key_mask"],
                "raw_adc": r["raw_adc"],
                "zero_offset": r["zero_offset"],
                "theta_deg": r["theta_deg"],
                "alpha_deg": f"{r['alpha_deg']:.2f}",
                "pulse_cnt": r["pulse_cnt"],
                "pwm_duty": r["pwm_duty"],
                "pk1": r["pk1"],
                "pk2": r["pk2"],
                "pk3": r["pk3"],
                "pk4": r["pk4"],
            })
    print(f"[8] Saved telemetry to {csv_file}")

    # Analyze
    steady = [f for f in frames if f["rel_time"] >= 1.0]
    if not steady:
        return None

    als = [f["alpha_deg"] for f in steady]
    ths = [f["theta_deg"] for f in steady]
    pwms = [f["pwm_duty"] for f in steady]
    pk1s = [f["pk1"] for f in steady]
    al_pp = max(als) - min(als)
    th_rms = (sum(t**2 for t in ths) / len(ths))**0.5
    pwm_chatter = [abs(pwms[i] - pwms[i-1]) for i in range(1, len(pwms))]
    mean_chatter = sum(pwm_chatter) / len(pwm_chatter) if pwm_chatter else 0
    stiction_dwell = sum(1 for p in pwms if abs(p) <= 14) / len(pwms) * 100
    pk1_zero = sum(1 for p in pk1s if p == 0) / len(pk1s) * 100

    tail = [f for f in frames if f["rel_time"] >= (duration - 5.0)]
    tail_als = [f["alpha_deg"] for f in tail] if tail else als
    tail_al_pp = max(tail_als) - min(tail_als) if tail_als else al_pp

    print(f"Results for K3={k3_val}:")
    print(f"  AL_pp (full): {al_pp:.2f} deg | AL_pp (tail 5s): {tail_al_pp:.2f} deg")
    print(f"  TH_rms: {th_rms:.2f} deg | Chatter: {mean_chatter:.2f} PWM/step")
    print(f"  Stiction trap dwell (|PWM|<=14): {stiction_dwell:.1f}%")
    print(f"  PK1==0 dwell: {pk1_zero:.1f}%")
    print(f"  AL range: [{min(als):.2f}, {max(als):.2f}], Mean: {sum(als)/len(als):.2f}")

    return {
        "k3": k3_val,
        "al_pp": al_pp,
        "tail_al_pp": tail_al_pp,
        "th_rms": th_rms,
        "chatter": mean_chatter,
        "stiction_dwell": stiction_dwell,
        "pk1_zero": pk1_zero
    }

if __name__ == "__main__":
    k3 = int(sys.argv[1]) if len(sys.argv) > 1 else -1600
    k4min = int(sys.argv[2]) if len(sys.argv) > 2 else -3500
    zero = int(sys.argv[3]) if len(sys.argv) > 3 else 3198
    dur = float(sys.argv[4]) if len(sys.argv) > 4 else 25.0
    k4max = int(sys.argv[5]) if len(sys.argv) > 5 else -2400
    k2 = int(sys.argv[6]) if len(sys.argv) > 6 else -980
    run_test(k3, zero_val=zero, k4_min_val=k4min, k4_max_val=k4max, k2_val=k2, duration=dur)
