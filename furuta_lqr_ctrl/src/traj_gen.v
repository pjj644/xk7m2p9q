// =============================================================================
// 模块名称: traj_gen (精简 Mode 2 目标位置平滑斜坡发生器)
// 功能描述:
//   专为神经网络 + 对比 LQR 定点姿态控制保留的单模式 (Mode 2) 轨迹平滑器：
//   - 平衡态内 (balancing=1) 按 ±SLEW_STEP_Q16 (±6 Q16/ms ≈ ±0.352 rad/s @1040CPR)
//     对上位机下发的目标位置 target_alpha_q16 进行平滑限速斜坡逼近，避免阶跃扰动倒杆；
//   - 非平衡态或清零脉冲 (clear_pos) 时立即对齐目标/归零；
//   - 0 DSP、0 BSRAM，完全消除旧 Mode 0 / Mode 1 / Mode 3 逻辑。
// =============================================================================

module traj_gen #(
    parameter integer        CLK_FREQ_HZ   = 50_000_000,
    parameter integer        UPDATE_HZ     = 1000,
    parameter signed [31:0]  SLEW_STEP_Q16 = 32'sd6
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               calc_en,           // 1ms 采样同步更新脉冲 (sample_done)
    input  wire               clear_pos,         // 编码器/目标清零脉冲 ('Z' / SW2)
    input  wire               balancing,         // 平衡控制激活且电机使能
    input  wire signed [31:0] target_alpha_q16,  // 设定目标角度 (控制尺度 Q16)
    output reg  signed [31:0] applied_target_q16,// 当前生效参考角度 (控制尺度 Q16)
    output wire               reference_moving   // 1: 斜坡追踪中, 0: 已到站
);

    wire signed [32:0] target_delta =
        $signed({target_alpha_q16[31], target_alpha_q16}) -
        $signed({applied_target_q16[31], applied_target_q16});

    wire signed [32:0] slew_step_ext = {{1{SLEW_STEP_Q16[31]}}, SLEW_STEP_Q16};

    assign reference_moving = (target_alpha_q16 != applied_target_q16);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            applied_target_q16 <= 32'sd0;
        end else if (clear_pos) begin
            applied_target_q16 <= 32'sd0;
        end else if (calc_en) begin
            if (!balancing) begin
                applied_target_q16 <= target_alpha_q16;
            end else if (target_delta > slew_step_ext) begin
                applied_target_q16 <= applied_target_q16 + SLEW_STEP_Q16;
            end else if (target_delta < -slew_step_ext) begin
                applied_target_q16 <= applied_target_q16 - SLEW_STEP_Q16;
            end else begin
                applied_target_q16 <= target_alpha_q16;
            end
        end
    end

endmodule
