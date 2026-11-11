import os

path = 'furuta_lqr_ctrl/src/j280_hw_top.v'
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Braking curve
old_brake = """    wire [31:0] srv_ae   = srv_pulse_abs;
    wire [31:0] srv_v_s1 = (srv_ae <<< 9) + (srv_ae <<< 8) + (srv_ae <<< 7); // ae*896
    wire [31:0] srv_a16  = (srv_ae > 32'sd16) ? (srv_ae - 32'sd16) : 32'sd0;
    wire [31:0] srv_a64  = (srv_ae > 32'sd64) ? (srv_ae - 32'sd64) : 32'sd0;
    wire [31:0] srv_v_mag_full =
        (srv_ae <= 32'sd16)  ? srv_v_s1 :
        ((srv_ae <= 32'sd64) ? (32'sd14336 + (srv_a16 <<< 8) + (srv_a16 <<< 6)) :
        ((srv_ae <= 32'sd144)? (32'sd29696 + (srv_a64 <<< 7) + (srv_a64 <<< 6)) :
                                SRV_VMAX_Q16[31:0]));
    // 2026-10-28 g4/g5 实测 (减半曲线): 顶速砍到 20°/s 后转臂巡航轻松超速,
    // 每 0.5s 触发一次满幅反刹, Δz 换向 43 次, 制造 ±43°/s / ±8° TH 的极限环。
    // 已回退为完整曲线 (顶速 40°/s): run5 在该曲线下 Δz 长时间钉在 +30, 单调爬升。
    wire [31:0] srv_v_mag = srv_v_mag_full;"""

new_brake = """    // 2026-10-28 决策指令: 修复虚高 v_des, 近端 (|e|<=120 脉冲 = 10.8°) 低斜率线性提前刹车 (1°对应 1°/s = 103 Q16/脉冲)
    wire [31:0] srv_ae       = srv_pulse_abs;
    wire [31:0] srv_v_linear = (srv_ae <<< 6) + (srv_ae <<< 5) + (srv_ae <<< 3) - srv_ae; // ae * 103
    wire [31:0] srv_a120     = (srv_ae > 32'd120) ? (srv_ae - 32'd120) : 32'd0;
    wire [31:0] srv_v_far    = 32'd12360 + (srv_a120 <<< 7) + (srv_a120 <<< 5); // 12360 + a120 * 160
    wire [31:0] srv_v_mag    = (srv_ae <= 32'd120) ? srv_v_linear :
                               ((srv_v_far > SRV_VMAX_Q16[31:0]) ? SRV_VMAX_Q16[31:0] : srv_v_far);"""

# 2. Desaturation & floor
old_prop = """    localparam signed [31:0] SRV_TERM_MAX = 32'sd14;       // 末端区动态限幅
    localparam signed [12:0] SRV_TERM_MIN = 13'sd7;        // 末端区破摩地板
    // 2026-10-28 g9: Δz 接入遥测后实测, 末端区 98.3% 的时间钉在 +14 上限 (几乎不换向),
    // 而 Δz=+14 在闭环里只产生 +1.1 °/s²、Δz=-14 产生 -4.7 °/s²。即"继电器抖动"假设不成立,
    // 真实情况是执行器推力不足且正负严重不对称。本开关用于 A/B: 关掉末端收紧 = 回到全程 ±30。
    localparam SRV_TERM_EN = 1'b1;                          // 1 = g8 末端 taper; 0 = 全程 ±30
    wire signed [31:0] srv_ev_a    = srv_ev_p4[31] ? (-srv_ev_p4) : srv_ev_p4;
    wire signed [31:0] srv_ev_prop = srv_ev_a >>> 8;
    wire [31:0] srv_ae_c  = (srv_ae_p1 > 32'd160) ? 32'd160 : srv_ae_p1;
    wire [31:0] srv_ae_x  = (srv_ae_c > 32'd80) ? (srv_ae_c - 32'd80) : 32'd0;
    wire [31:0] srv_lim_u = SRV_TERM_EN ? ((srv_ae_x >> 2) + 32'd14) : 32'd34;
    wire signed [31:0] srv_dz_lim = ($signed({1'b0, srv_lim_u[30:0]}) > SRV_DZ_MAX_P) ?
                                    SRV_DZ_MAX_P : $signed({1'b0, srv_lim_u[30:0]});
    wire signed [31:0] srv_floor   = (SRV_TERM_EN && (srv_ae_p1 <= 32'd80)) ?
                                     $signed({19'd0, SRV_TERM_MIN}) :
                                     ((srv_ev_a > SRV_D_BIG_Q16) ? $signed({19'd0, SRV_DZ_BOOST}) :
                                                                   $signed({19'd0, SRV_DZ_MIN}));
    wire signed [31:0] srv_dz_mag32 = srv_floor + srv_ev_prop;
    wire signed [31:0] srv_dz_mag   = (srv_dz_mag32 > srv_dz_lim) ? srv_dz_lim : srv_dz_mag32;
    wire signed [12:0] srv_dz_body  = (srv_ev_a < SRV_D_LO_Q16) ? 13'sd0 :
                                      (srv_ev_p4[31] ? -srv_dz_mag[12:0] : srv_dz_mag[12:0]);"""

new_prop = """    // 2026-10-28 优化 (对齐 15:19 决策指令):
    // 1. 末端限幅收窄至 8 码, 地板降为 4 码 (摆杆死区解除后 4 码已足够驱动内环)
    // 2. 比例项先减去速度死区 (|ev| - SRV_D_LO_Q16), 增益降为 /512 (2.2 码/(°/s))
    // 3. 消除一跨过死区就直接顶死限幅的二值跳变, 恢复连续平滑比例区
    localparam signed [31:0] SRV_TERM_MAX = 32'sd8;        // 末端区动态限幅 (原 14 降为 8 码)
    localparam signed [12:0] SRV_TERM_MIN = 13'sd4;        // 末端区破摩地板 (原 7 降为 4 码)
    localparam SRV_TERM_EN = 1'b1;                          // 1 = 末端 taper; 0 = 全程 ±30
    wire signed [31:0] srv_ev_a    = srv_ev_p4[31] ? (-srv_ev_p4) : srv_ev_p4;
    wire signed [31:0] srv_ev_sub  = (srv_ev_a > SRV_D_LO_Q16) ? (srv_ev_a - SRV_D_LO_Q16) : 32'sd0;
    wire signed [31:0] srv_ev_prop = srv_ev_sub >>> 9;     // /512 (Q16 rad/s -> ADC 码, 2.2 码/(°/s))
    wire [31:0] srv_ae_c  = (srv_ae_p1 > 32'd160) ? 32'd160 : srv_ae_p1;
    wire [31:0] srv_ae_x  = (srv_ae_c > 32'd80) ? (srv_ae_c - 32'd80) : 32'd0;
    wire [31:0] srv_lim_u = SRV_TERM_EN ? ((srv_ae_x >> 2) + 32'd8) : 32'd30;
    wire signed [31:0] srv_dz_lim = ($signed({1'b0, srv_lim_u[30:0]}) > SRV_DZ_MAX_P) ?
                                    SRV_DZ_MAX_P : $signed({1'b0, srv_lim_u[30:0]});
    wire signed [31:0] srv_floor   = (SRV_TERM_EN && (srv_ae_p1 <= 32'd80)) ?
                                     $signed({19'd0, SRV_TERM_MIN}) :
                                     ((srv_ev_a > SRV_D_BIG_Q16) ? $signed({19'd0, SRV_DZ_BOOST}) :
                                                                   $signed({19'd0, SRV_DZ_MIN}));
    wire signed [31:0] srv_dz_mag32 = srv_floor + srv_ev_prop;
    wire signed [31:0] srv_dz_mag   = (srv_dz_mag32 > srv_dz_lim) ? srv_dz_lim : srv_dz_mag32;
    wire signed [12:0] srv_dz_body  = (srv_ev_a < SRV_D_LO_Q16) ? 13'sd0 :
                                      (srv_ev_p4[31] ? -srv_dz_mag[12:0] : srv_dz_mag[12:0]);"""

# 3. srv_z_trim and srv_zb_lim
old_trim = """    wire signed [12:0] srv_zb_lim = srv_dz_p5;"""
new_trim = """    // 方案 B: 伺服静态偏置与自适应慢速偏置调节 (srv_z_trim)
    // 预设非对称初始偏置: Mode 1 为 +6 码, Mode 2 为 -6 码 (补偿实测正向推力仅为负向刹车 1/3)
    // 仅在转臂进入近端 (|e| <= 40 脉冲 = 3.6°) 且近稳态 (|ev| <= 10°/s) 时, 每 256ms 步进 ±1 码自适应消除残余静差
    reg signed [12:0] srv_z_trim;
    reg [7:0]         srv_trim_div;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_z_trim   <= 13'sd0;
            srv_trim_div <= 8'd0;
        end else if (!is_servo_mode || fsm_state != 2'd2) begin
            srv_z_trim   <= (traj_mode == 2'd2) ? -13'sd6 : (traj_mode == 2'd1 ? 13'sd6 : 13'sd0);
            srv_trim_div <= 8'd0;
        end else if (sample_done) begin
            if (srv_ae_p1 <= 32'd40 && srv_ev_a <= SRV_D_BIG_Q16) begin
                if (srv_trim_div >= 8'd255) begin
                    srv_trim_div <= 8'd0;
                    if (srv_pe_p1 < -32'sd3) begin
                        if (srv_z_trim < 13'sd12)
                            srv_z_trim <= srv_z_trim + 13'sd1;
                    end else if (srv_pe_p1 > 32'sd3) begin
                        if (srv_z_trim > -13'sd12)
                            srv_z_trim <= srv_z_trim - 13'sd1;
                    end
                end else begin
                    srv_trim_div <= srv_trim_div + 8'd1;
                end
            end else begin
                srv_trim_div <= 8'd0;
            end
        end
    end

    wire signed [13:0] srv_zb_sum = $signed({{1{srv_dz_p5[12]}}, srv_dz_p5}) +
                                    $signed({{1{srv_z_trim[12]}}, srv_z_trim});
    wire signed [12:0] srv_zb_lim = (srv_zb_sum > 14'sd30)  ? 13'sd30 :
                                    ((srv_zb_sum < -14'sd30) ? -13'sd30 : srv_zb_sum[12:0]);"""

# Normalize CRLF
content_norm = content.replace('\r\n', '\n')
old_brake_norm = old_brake.replace('\r\n', '\n')
new_brake_norm = new_brake.replace('\r\n', '\n')
old_prop_norm = old_prop.replace('\r\n', '\n')
new_prop_norm = new_prop.replace('\r\n', '\n')
old_trim_norm = old_trim.replace('\r\n', '\n')
new_trim_norm = new_trim.replace('\r\n', '\n')

assert old_brake_norm in content_norm, 'old_brake not found'
assert old_prop_norm in content_norm, 'old_prop not found'
assert old_trim_norm in content_norm, 'old_trim not found'

content_norm = content_norm.replace(old_brake_norm, new_brake_norm, 1)
content_norm = content_norm.replace(old_prop_norm, new_prop_norm, 1)
content_norm = content_norm.replace(old_trim_norm, new_trim_norm, 1)

# Write back preserving original line endings
content_final = content_norm.replace('\n', '\r\n')
with open(path, 'wb') as f:
    f.write(content_final.encode('utf-8'))
print('Successfully patched j280_hw_top.v')
