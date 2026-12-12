// =============================================================================
// 模块名称: nn_state_preproc
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 神经网络控制器 12 维多尺度噪声抑制与偏置观测定点特征预处理器 (Q12.16 -> Q8.8)
//
// 架构特性:
//   1. 严格 0 DSP 占用: 全程纯移位 (>>>) 与有符号饱和截断，不消耗任何 MULT18X18。
//   2. 12 维定点状态特征 (与 simulation/nn_v2_ctrl.py::MultiScalePreprocQ88 100% 逐位一致):
//      - x0_q88:  摆杆倾角误差瞬态 (theta_in_q16 >>> 5, 8x, 1 rad = 2048 LSB)
//      - x1_q88:  摆杆角速度瞬态   (dtheta_in_q16 >>> 8, 1x, 1 rad/s = 256 LSB)
//      - x2_q88:  转臂粗位置误差   (钳位 ±30° 物理角后 >>> 4)
//      - x3_q88:  转臂角速度       (dalpha_in_q16 >>> 6)
//      - x4_q88:  转臂精细误差     (alpha_err_q16 >>> 2, 钳位 ±1024)
//      - x5_q88:  上一拍控制量     (u_prev_q88, 钳位 ±2560)
//      - x6_q88:  16ms 低通摆角    (theta_lp16, 消除高频抖动)
//      - x7_q88:  64ms 慢低通摆角  (theta_lp64, 慢漂移/真实物理垂直中轴估计)
//      - x8_q88:  带通角速度特征   ((th_lp16 - th_lp64) >>> 3, 屏蔽 ±3 LSB ADC 跳变)
//      - x9_q88:  锁态冻结外环积分 (acc_al_int >>> 9, 消除真机 ±2.2° 零偏漂移)
//      - x10_q88: 静音死区驻留计数 (dwell_ms << 1, 动态指示当前锁定置信度)
//      - x11_q88: 死区微驱动力放大 (clamp(u_prev_q88 <<< 3, -512, 512), 放大静音死区微控力)
// =============================================================================

`timescale 1ns / 1ps

module nn_state_preproc #(
    parameter integer ENC_SCALE_SHIFT = 0 // 0: 1040-CPR 硬件标度; 2: 4000-CPR 仿真标度
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               calc_en,          // 1ms 控制采样节拍脉冲 (sample_done)
    input  wire               state_clear,      // 非 NN 激活态清零脉冲 (防止挂起/起摆积分饱和)

    // 来自顶层已滤波的定点状态信号 (Q12.16)
    input  wire signed [31:0] theta_in_q16,
    input  wire signed [31:0] dtheta_in_q16,
    input  wire signed [31:0] alpha_err_q16,
    input  wire signed [31:0] dalpha_in_q16,
    input  wire signed [15:0] u_prev_q88,

    // 输出至 mlp_controller 的 12 维有符号 16-bit Q8.8 状态特征
    output reg  signed [15:0] x0_q88,
    output reg  signed [15:0] x1_q88,
    output reg  signed [15:0] x2_q88,
    output reg  signed [15:0] x3_q88,
    output reg  signed [15:0] x4_q88,
    output reg  signed [15:0] x5_q88,
    output reg  signed [15:0] x6_q88,
    output reg  signed [15:0] x7_q88,
    output reg  signed [15:0] x8_q88,
    output reg  signed [15:0] x9_q88,
    output reg  signed [15:0] x10_q88,
    output reg  signed [15:0] x11_q88,
    output reg                preproc_done      // 单拍完成脉冲
);

    // 16-bit 有符号整数饱和截断函数 [-32768, +32767]
    function signed [15:0] sat16;
        input signed [31:0] val;
        begin
            if (val > 32'sd32767)
                sat16 = 16'sd32767;
            else if (val < -32'sd32768)
                sat16 = -16'sd32768;
            else
                sat16 = val[15:0];
        end
    endfunction

    // 内部状态累加器 (与 Python MultiScalePreprocQ88 逐位对齐)
    reg signed [31:0] acc_th16_int;
    reg signed [31:0] acc_th64_int;
    reg signed [31:0] acc_al_int;
    reg [9:0]         dwell_ms;

    // 中间计算变量
    wire signed [15:0] u_sat_i =
        (u_prev_q88 > 16'sd2560)  ? 16'sd2560 :
        ((u_prev_q88 < -16'sd2560) ? -16'sd2560 : u_prev_q88);

    // 特征计算中间线网与组合逻辑
    wire signed [31:0] th16_shifted  = (acc_th16_int >>> 4) >>> 3;
    wire signed [31:0] th64_shifted  = (acc_th64_int >>> 6) >>> 3;
    wire signed [31:0] diff_shifted  = ((acc_th16_int >>> 4) - (acc_th64_int >>> 6)) >>> 3;
    wire signed [31:0] al_int_shifted= acc_al_int >>> 9;
    wire signed [15:0] u_zoom        = u_sat_i <<< 3;

    wire signed [31:0] th_clip_i =
        (theta_in_q16 > 32'sd32767)  ? 32'sd32767 :
        ((theta_in_q16 < -32'sd32768) ? -32'sd32768 : theta_in_q16);

    // 0-DSP 计算 pwm_prev = (u_sat_i * 25) >>> 6
    wire signed [21:0] u_ext = {{6{u_sat_i[15]}}, u_sat_i};
    wire signed [21:0] u_x25 = (u_ext <<< 4) + (u_ext <<< 3) + u_ext;
    wire signed [15:0] pwm_prev_raw = u_x25[21:6];
    wire signed [15:0] pwm_prev_i =
        (pwm_prev_raw > 16'sd1000)  ? 16'sd1000 :
        ((pwm_prev_raw < -16'sd1000) ? -16'sd1000 : pwm_prev_raw);

    wire signed [31:0] x3_raw = dalpha_in_q16 >>> (6 + ENC_SCALE_SHIFT);
    wire signed [15:0] x3_i   = sat16(x3_raw);

    wire signed [31:0] x4_raw = alpha_err_q16 >>> (2 + ENC_SCALE_SHIFT);
    wire signed [15:0] x4_i   =
        (x4_raw > 32'sd1024)  ? 16'sd1024 :
        ((x4_raw < -32'sd1024) ? -16'sd1024 : x4_raw[15:0]);

    // 静音死区驻留判定条件: |pwm_prev|<=14 && |x3|<=2 && |x4|<=256
    wire locked_i = ((pwm_prev_i >= -16'sd14) && (pwm_prev_i <= 16'sd14)) &&
                    ((x3_i >= -16'sd2) && (x3_i <= 16'sd2)) &&
                    ((x4_i >= -16'sd256) && (x4_i <= 16'sd256));

    // 外环转臂积分偏置步进: 锁态下冻结
    wire signed [31:0] al_lim = (32'sd8192 <<< ENC_SCALE_SHIFT);
    wire signed [31:0] al_clip_i =
        (alpha_err_q16 > al_lim)  ? al_lim :
        ((alpha_err_q16 < -al_lim) ? -al_lim : alpha_err_q16);

    wire signed [31:0] al_step_i =
        locked_i ? 32'sd0 : (al_clip_i >>> (5 + ENC_SCALE_SHIFT));

    // ±30° 粗位置饱和
    wire signed [31:0] arm_coarse_sat = (32'sd8922 <<< ENC_SCALE_SHIFT);
    wire signed [31:0] al_c_i =
        (alpha_err_q16 > arm_coarse_sat)  ? arm_coarse_sat :
        ((alpha_err_q16 < -arm_coarse_sat) ? -arm_coarse_sat : alpha_err_q16);

    // 流水线控制
    reg pipe_vld;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_th16_int <= 32'sd0;
            acc_th64_int <= 32'sd0;
            acc_al_int   <= 32'sd0;
            dwell_ms     <= 10'd0;
            pipe_vld     <= 1'b0;
            preproc_done <= 1'b0;

            x0_q88  <= 16'sd0;
            x1_q88  <= 16'sd0;
            x2_q88  <= 16'sd0;
            x3_q88  <= 16'sd0;
            x4_q88  <= 16'sd0;
            x5_q88  <= 16'sd0;
            x6_q88  <= 16'sd0;
            x7_q88  <= 16'sd0;
            x8_q88  <= 16'sd0;
            x9_q88  <= 16'sd0;
            x10_q88 <= 16'sd0;
            x11_q88 <= 16'sd0;
        end else begin
            pipe_vld     <= calc_en;
            preproc_done <= pipe_vld;

            if (state_clear) begin
                acc_th16_int <= 32'sd0;
                acc_th64_int <= 32'sd0;
                acc_al_int   <= 32'sd0;
                dwell_ms     <= 10'd0;
                x0_q88       <= 16'sd0;
                x1_q88       <= 16'sd0;
                x2_q88       <= 16'sd0;
                x3_q88       <= 16'sd0;
                x4_q88       <= 16'sd0;
                x5_q88       <= 16'sd0;
                x6_q88       <= 16'sd0;
                x7_q88       <= 16'sd0;
                x8_q88       <= 16'sd0;
                x9_q88       <= 16'sd0;
                x10_q88      <= 16'sd0;
                x11_q88      <= 16'sd0;
            end else begin
                if (calc_en) begin
                    // Stage 1: 更新内部状态累加器
                    acc_th16_int <= acc_th16_int + (((th_clip_i <<< 4) - acc_th16_int) >>> 4);
                    acc_th64_int <= acc_th64_int + (((th_clip_i <<< 6) - acc_th64_int) >>> 6);

                    if (locked_i)
                        dwell_ms <= (dwell_ms < 10'd511) ? (dwell_ms + 10'd1) : 10'd511;
                    else
                        dwell_ms <= 10'd0;

                    // 累加外环积分偏置并钳位 [-262144, 262144]
                    if (acc_al_int + al_step_i > 32'sd262144)
                        acc_al_int <= 32'sd262144;
                    else if (acc_al_int + al_step_i < -32'sd262144)
                        acc_al_int <= -32'sd262144;
                    else
                        acc_al_int <= acc_al_int + al_step_i;
                end

                if (pipe_vld) begin
                    // Stage 2: 输出 12 维定点特征 (基于刚更新的内部累加器)
                    x0_q88 <= sat16(theta_in_q16 >>> 5);
                    x1_q88 <= sat16(dtheta_in_q16 >>> 8);
                    x2_q88 <= sat16(al_c_i >>> (4 + ENC_SCALE_SHIFT));
                    x3_q88 <= x3_i;
                    x4_q88 <= x4_i;
                    x5_q88 <= u_sat_i;

                    // x6: th_lp16 (钳位 [-4096, 4096])
                    if (th16_shifted > 32'sd4096)
                        x6_q88 <= 16'sd4096;
                    else if (th16_shifted < -32'sd4096)
                        x6_q88 <= -16'sd4096;
                    else
                        x6_q88 <= th16_shifted[15:0];

                    // x7: th_lp64 (钳位 [-4096, 4096])
                    if (th64_shifted > 32'sd4096)
                        x7_q88 <= 16'sd4096;
                    else if (th64_shifted < -32'sd4096)
                        x7_q88 <= -16'sd4096;
                    else
                        x7_q88 <= th64_shifted[15:0];

                    // x8: (th_lp16 - th_lp64) >>> 3 (钳位 [-4096, 4096])
                    if (diff_shifted > 32'sd4096)
                        x8_q88 <= 16'sd4096;
                    else if (diff_shifted < -32'sd4096)
                        x8_q88 <= -16'sd4096;
                    else
                        x8_q88 <= diff_shifted[15:0];

                    // x9: acc_al_int >>> 9 (钳位 [-2048, 2048])
                    if (al_int_shifted > 32'sd2048)
                        x9_q88 <= 16'sd2048;
                    else if (al_int_shifted < -32'sd2048)
                        x9_q88 <= -16'sd2048;
                    else
                        x9_q88 <= al_int_shifted[15:0];

                    // x10: dwell_ms << 1
                    x10_q88 <= {5'd0, dwell_ms, 1'b0};

                    // x11: u_sat_i << 3 (钳位 [-512, 512])
                    if (u_zoom > 16'sd512)
                        x11_q88 <= 16'sd512;
                    else if (u_zoom < -16'sd512)
                        x11_q88 <= -16'sd512;
                    else
                        x11_q88 <= u_zoom;
                end
            end
        end
    end

endmodule
