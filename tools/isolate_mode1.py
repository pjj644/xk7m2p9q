#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys

top_file = 'furuta_lqr_ctrl/src/j280_hw_top.v'
with open(top_file, 'r', encoding='utf-8') as f:
    content = f.read()

c = content.replace('\r\n', '\n')

# 1. Temporarily map all servo commands to Mode 1 (ignore negative target for Mode 2)
t1 = """                    2'b01:   traj_mode <= (param_target_alpha_q16 < 32'sd0) ? 2'd2 : 2'd1; // Mode 1/2 (S 曲线定点伺服: +45° 或 -45°)"""
r1 = """                    2'b01:   traj_mode <= 2'd1; // 仅聚焦 Mode 1 (+45° 定点伺服)，暂时屏蔽 Mode 2"""
assert t1 in c, "Target 1 not found"
c = c.replace(t1, r1)

# 2. is_servo_zero strictly Mode 1
t2 = """    wire is_servo_zero = (traj_mode == 2'd1) || (traj_mode == 2'd2);"""
r2 = """    wire is_servo_zero = (traj_mode == 2'd1);"""
assert t2 in c, "Target 2 not found"
c = c.replace(t2, r2)

# 3. is_servo_sel strictly Mode 1
t3 = """    wire is_servo_sel = (traj_mode == 2'd1) || (traj_mode == 2'd2);"""
r3 = """    wire is_servo_sel = (traj_mode == 2'd1);"""
assert t3 in c, "Target 3 not found"
c = c.replace(t3, r3)

# 4. is_servo_mode strictly Mode 1
t4 = """    wire is_servo_mode = (traj_mode == 2'd1 || traj_mode == 2'd2);"""
r4 = """    wire is_servo_mode = (traj_mode == 2'd1);"""
assert t4 in c, "Target 4 not found"
c = c.replace(t4, r4)

# 5. srv_tgt_pulse strictly SRV_TGT_P_POS (500 pulses = +45.00°)
t5 = """    wire signed [31:0] srv_tgt_pulse = (traj_mode == 2'd2) ? SRV_TGT_P_NEG : SRV_TGT_P_POS;"""
r5 = """    wire signed [31:0] srv_tgt_pulse = SRV_TGT_P_POS; // Mode 1 严格对准 500 脉冲 (+45.00°)"""
assert t5 in c, "Target 5 not found"
c = c.replace(t5, r5)

# 6. Disable srv_climb_rev
t6 = """    wire srv_climb_rev = (traj_mode == 2'd2) && (srv_pe_p1 > 32'sd80);  // 仅 Mode 2 逆时针冲向 -37.80°"""
r6 = """    wire srv_climb_rev = 1'b0; // 暂时屏蔽 Mode 2"""
assert t6 in c, "Target 6 not found"
c = c.replace(t6, r6)

# 7. Motor pwm output mux strictly Mode 1
t7 = """        (fsm_state == 2'd2 && (traj_mode == 2'd1 || traj_mode == 2'd2)) ? pwm_servo_final :"""
r7 = """        (fsm_state == 2'd2 && (traj_mode == 2'd1)) ? pwm_servo_final :"""
assert t7 in c, "Target 7 not found"
c = c.replace(t7, r7)

with open(top_file, 'w', encoding='utf-8', newline='\r\n') as f:
    f.write(c)

print("[SUCCESS] Mode 2 temporarily disabled; Mode 1 strictly isolated and focused.")
