with open('furuta_lqr_ctrl/src/j280_hw_top.v', 'rb') as f:
    raw = f.read()

content = raw.decode('utf-8').replace('\r\n', '\n')

old_block = """    wire signed [12:0] srv_dz_clamped = (srv_dz_pp_raw > srv_pos_dz_lim_32) ? srv_pos_dz_lim_32[12:0] :
                                        ((srv_dz_pp_raw < srv_neg_dz_lim_32) ? srv_neg_dz_lim_32[12:0] : srv_dz_pp_raw[12:0]);

    // 2) 步骤 A 过冲动能拦截门控:
    // 当转臂越过 45° (pulse > 500) 且仍有前向残余速度 (v > 0) 时，
    // 强制令 Δz = 0，切断一切前向电磁推力，利用减速箱 50 PWM 静摩擦与 K4 阻尼吸干动能，单调减速至顶点静止 (v <= 0)！
    // 顶点静止后 (v <= 0)，门控自动放开，允许释放 -6~-10 码温和负偏置产生前踢甩杆，进入步骤 B/C 掉头回追！
    wire srv_overshoot_braking = (pulse_count > 32'sd500) && (srv_arm_vel > 32'sd0);

    // 3) 步骤 D 靶心邻域距离线性锥化 (|e| <= 8 脉冲):
    // 随接近 500 脉冲将偏置连续平滑降至 0，消除 45° 临门一脚虚假救杆推力
    wire signed [12:0] srv_dz_tapered = (abs_srv_pulse_err <= 32'd8) ?
        $signed(($signed({{19{srv_dz_clamped[12]}}, srv_dz_clamped}) * $signed({1'b0, abs_srv_pulse_err[11:0]})) >>> 3) :
        srv_dz_clamped;

    // 4) 靶心合闸死区 (|e| <= 5 脉冲 且 |v| < 2.0°/s) 与总偏置宏输出:
    wire srv_in_deadzone = (abs_srv_pulse_err <= 32'd5) && (abs_arm_vel < 32'd2288);
    wire signed [12:0] srv_dz_macro =
        (!is_servo_mode || srv_locked || srv_in_deadzone || srv_overshoot_braking) ? 13'sd0 : srv_dz_tapered;"""

new_block = """    wire signed [12:0] srv_dz_clamped = (srv_dz_pp_raw > srv_pos_dz_lim_32) ? srv_pos_dz_lim_32[12:0] :
                                        ((srv_dz_pp_raw < srv_neg_dz_lim_32) ? srv_neg_dz_lim_32[12:0] : srv_dz_pp_raw[12:0]);

    // 1 拍流水打拍寄存器: 切断 "pulse_count -> 相平面计算 -> 限幅 -> 距离锥化 -> 宏输出" 22.4ns 长组合路径
    // 确保 50MHz 时钟约束下零 Setup 违例 (Fmax >= 50.0 MHz, Slack > 0)
    reg signed [12:0] srv_dz_clamped_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_dz_clamped_r <= 13'sd0;
        else
            srv_dz_clamped_r <= srv_dz_clamped;
    end

    // 2) 步骤 A 过冲动能拦截门控:
    // 当转臂越过 45° (pulse > 500) 且仍有前向残余速度 (v > 0) 时，
    // 强制令 Δz = 0，切断一切前向电磁推力，利用减速箱 50 PWM 静摩擦与 K4 阻尼吸干动能，单调减速至顶点静止 (v <= 0)！
    // 顶点静止后 (v <= 0)，门控自动放开，允许释放 -6~-10 码温和负偏置产生前踢甩杆，进入步骤 B/C 掉头回追！
    wire srv_overshoot_braking = (pulse_count > 32'sd500) && (srv_arm_vel > 32'sd0);

    // 3) 步骤 D 靶心邻域距离线性锥化 (|e| <= 8 脉冲):
    // 采用 13 位 × 4 位规整有符号运算与位切片，彻底消除 EX3791 位宽截断警告
    wire [3:0]         srv_taper_scale = abs_srv_pulse_err[3:0];
    wire signed [16:0] srv_taper_prod  = srv_dz_clamped_r * $signed({1'b0, srv_taper_scale});
    wire signed [12:0] srv_dz_tapered  = (abs_srv_pulse_err <= 32'd8) ?
                                         srv_taper_prod[15:3] : srv_dz_clamped_r;

    // 4) 靶心合闸死区 (|e| <= 5 脉冲 且 |v| < 2.0°/s) 与总偏置宏输出:
    wire srv_in_deadzone = (abs_srv_pulse_err <= 32'd5) && (abs_arm_vel < 32'd2288);
    wire signed [12:0] srv_dz_macro =
        (!is_servo_mode || srv_locked || srv_in_deadzone || srv_overshoot_braking) ? 13'sd0 : srv_dz_tapered;"""

# Let's find srv_dz_clamped to srv_dz_macro
pos_start = content.find("wire signed [12:0] srv_dz_clamped = (srv_dz_pp_raw > srv_pos_dz_lim_32)")
pos_end = content.find("(!is_servo_mode || srv_locked || srv_in_deadzone || srv_overshoot_braking) ? 13'sd0 : srv_dz_tapered;")
pos_end = content.find("\n", pos_end)

assert pos_start != -1 and pos_end != -1, "Target block not found"

new_content = content[:pos_start] + new_block + content[pos_end:]
crlf_content = new_content.replace('\n', '\r\n')

with open('furuta_lqr_ctrl/src/j280_hw_top.v', 'wb') as f:
    f.write(crlf_content.encode('utf-8'))

print("Pipelined srv_dz_clamped and optimized taper math successfully!")
