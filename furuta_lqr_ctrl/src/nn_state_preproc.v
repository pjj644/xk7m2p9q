// =============================================================================
// 模块名称: nn_state_preproc
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 神经网络控制器 6 维状态特征零 DSP 定点预处理流水线 (Q12.16 -> Q8.8)
//
// 架构特性:
//   1. 0 DSP 占用: 全程采用算术右移 (>>>) 与有符号饱和截断，不消耗任何 MULT18X18。
//   2. 双尺度无死区特征编码:
//      - x0_q88: 摆杆倾角误差 (theta_in_q16 >>> 5, 放大 8x, 1 rad = 2048 LSB)
//      - x1_q88: 摆杆角速度   (dtheta_in_q16 >>> 8, 1x, 1 rad/s = 256 LSB)
//      - x2_q88: 转臂粗位置误差 (先钳位 ±30° 物理角，再 >>> 4, 限制巡航最大倾角)
//      - x3_q88: 转臂角速度   (dalpha_in_q16 >>> 6, 1 phys_rad/s ≈ 266 LSB)
//      - x4_q88: 转臂精细漏斗误差 (alpha_err_q16 >>> 2, 钳位 ±1024, 1脉冲 = 25 LSB)
//      - x5_q88: 上一拍控制输出记忆 u_{k-1} (钳位 ±2560, 抑制 10-bit ADC 微分毛刺)
//   3. 与 Python `simulation/nn_env.py::build_nn_inputs_q88` 100% 逐位精确对齐。
// =============================================================================

`timescale 1ns / 1ps

module nn_state_preproc #(
    parameter integer ENC_SCALE_SHIFT = 0 // 0: 1040-CPR 真实硬件标度; 2: 4000-CPR HIL 仿真标度
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               calc_en,          // 1ms 采样完成触发脉冲 (sample_done)

    // 来自顶层已滤波的定点状态信号 (Q12.16 / control_q16)
    input  wire signed [31:0] theta_in_q16,
    input  wire signed [31:0] dtheta_in_q16,
    input  wire signed [31:0] alpha_err_q16,
    input  wire signed [31:0] dalpha_in_q16,
    input  wire signed [15:0] u_prev_q88,

    // 输出至 mlp_controller 的 6 维有符号 16-bit Q8.8 状态特征
    output reg  signed [15:0] x0_q88,
    output reg  signed [15:0] x1_q88,
    output reg  signed [15:0] x2_q88,
    output reg  signed [15:0] x3_q88,
    output reg  signed [15:0] x4_q88,
    output reg  signed [15:0] x5_q88,
    output reg                preproc_done      // 单拍完成脉冲 (直接驱动 mlp_controller.start)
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

    // ±30° 物理角度粗误差饱和门限 (1040-CPR 下为 8922, 4000-CPR 下为 35688)
    localparam signed [31:0] ARM_COARSE_SAT_Q16 = (32'sd8922 <<< ENC_SCALE_SHIFT);

    wire signed [31:0] theta_shifted  = theta_in_q16 >>> 5;
    wire signed [31:0] dtheta_shifted = dtheta_in_q16 >>> 8;

    wire signed [31:0] alpha_err_clamped =
        (alpha_err_q16 > ARM_COARSE_SAT_Q16)  ? ARM_COARSE_SAT_Q16 :
        ((alpha_err_q16 < -ARM_COARSE_SAT_Q16) ? -ARM_COARSE_SAT_Q16 : alpha_err_q16);

    wire signed [31:0] alpha_coarse_shifted = alpha_err_clamped >>> (4 + ENC_SCALE_SHIFT);
    wire signed [31:0] dalpha_shifted       = dalpha_in_q16 >>> (6 + ENC_SCALE_SHIFT);
    wire signed [31:0] alpha_fine_shifted   = alpha_err_q16 >>> (2 + ENC_SCALE_SHIFT);

    wire signed [15:0] x4_bounded =
        (alpha_fine_shifted > 32'sd1024)  ? 16'sd1024 :
        ((alpha_fine_shifted < -32'sd1024) ? -16'sd1024 : alpha_fine_shifted[15:0]);

    wire signed [15:0] x5_bounded =
        (u_prev_q88 > 16'sd2560)  ? 16'sd2560 :
        ((u_prev_q88 < -16'sd2560) ? -16'sd2560 : u_prev_q88);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x0_q88       <= 16'sd0;
            x1_q88       <= 16'sd0;
            x2_q88       <= 16'sd0;
            x3_q88       <= 16'sd0;
            x4_q88       <= 16'sd0;
            x5_q88       <= 16'sd0;
            preproc_done <= 1'b0;
        end else begin
            preproc_done <= 1'b0;
            if (calc_en) begin
                x0_q88       <= sat16(theta_shifted);
                x1_q88       <= sat16(dtheta_shifted);
                x2_q88       <= sat16(alpha_coarse_shifted);
                x3_q88       <= sat16(dalpha_shifted);
                x4_q88       <= x4_bounded;
                x5_q88       <= x5_bounded;
                preproc_done <= 1'b1;
            end
        end
    end

endmodule
