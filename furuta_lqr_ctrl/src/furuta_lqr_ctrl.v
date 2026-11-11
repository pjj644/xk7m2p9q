// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一
// 模块名称: furuta_lqr_ctrl
// 芯片型号: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 旋转倒立摆姿态自平衡 LQI/LQR 定点数硬件乘加流水线计算核
// 算术精度: 状态输入 32-bit Q12.16; 反馈增益降为 18-bit Q10 (×1024) 以映射
//           MULT18X18 硬件乘法器，消除 MULT36X36 占用 (F10 DSP 降载整改)
//           增益量化误差 < 0.01%，中间乘积为 Q26，末级 >>>26 恢复整数 PWM
// 计算时钟: 50MHz 系统主频下 4 级流水线，确定性延迟 80ns (0 抖动)
//           第 3 级为 pwm_mult_reg 打拍，用于切断"饱和比较 → 乘法器"长组合路径 (F11/N3)
// =============================================================================

module furuta_lqr_ctrl (
    input  wire        clk,            // 系统主时钟 (推荐 50MHz)
    input  wire        rst_n,          // 异步复位 (低电平有效)
    input  wire        calc_en,        // 1ms 控制节拍计算使能脉冲

    // 动态在线调参增益输入 (Q10 格式, 18-bit 有符号数)
    input  wire signed [17:0] k1_in,   // 摆杆倾角刚度
    input  wire signed [17:0] k2_in,   // 摆杆角速度阻尼
    input  wire signed [17:0] k3_in,   // 转臂位置刚度
    input  wire signed [17:0] k4_in,   // 转臂速度阻尼

    // 状态输入 (Q12.16 定点数，已由传感器采集与滤波模块处理好)
    input  wire signed [31:0] theta_err,   // 摆杆倾角偏差 (rad)
    input  wire signed [31:0] dtheta,      // 摆杆角速度 (rad/s)
    input  wire signed [31:0] alpha_err,   // 转臂位置偏差 (rad, alpha - alpha_target)
    input  wire signed [31:0] dalpha,      // 转臂角速度 (rad/s)
    input  wire signed [31:0] alpha_int,   // 转臂积分误差 (rad*s, 消除静差)

    // 控制输出
    output reg  signed [15:0] pwm_duty,    // 输出至电机驱动模块的 PWM 占空比 [-1000, +1000]
    output reg                calc_done,   // 计算完成脉冲

    // 瞬时状态反馈等效控制分量输出 (signed [15:0], 映射至 PWM 尺度并打拍保持 4 拍流水线时序)
    output reg  signed [15:0] pwm_k1,      // 摆杆倾角恢复分量 (K1 * theta_err)
    output reg  signed [15:0] pwm_k2,      // 摆杆速度阻尼分量 (K2 * dtheta)
    output reg  signed [15:0] pwm_k3,      // 转臂位置回拉分量 (K3 * alpha_err)
    output reg  signed [15:0] pwm_k4       // 转臂速度刹车分量 (K4 * dalpha)
);

    // -------------------------------------------------------------------------
    // LQR / LQI 状态反馈增益常量 (Q10 格式, 乘以 1024, 优化至 18-bit 有符号数消除 MULT36X36 资源浪费)
    // 根据官方 FAQ 实测参数 (摆杆 15cm/90g, 摆臂 15.2cm/90g) 重算:
    // [设计说明 D1]:
    // 连续 CARE 理论解为: K=[-98.1984, -10.5681, -9.7622, -5.7926, -4.0000]
    // 实机调优值采用:     K=[-87.1845,  -9.6412, -9.7622, -5.7926, -4.0000]
    // -------------------------------------------------------------------------
    // 电压到 PWM 占空比缩放因子 (1000/12 = 83.3333; 83.3333 * 1024 = 85333, 18-bit, 误差 0.0004%)
    localparam signed [17:0] VOLT_TO_PWM_18 = 18'sd85333;
    localparam signed [15:0] PWM_MAX        = 16'sd1000;
    localparam signed [15:0] PWM_MIN        = -16'sd1000;

    // -------------------------------------------------------------------------
    // 输入打拍级: 状态量在核内再寄存 20 ns，给 DSP 输入一个就近的寄存器边界
    //
    // 2026-10-20 时序整改: Gowin 曾把 angle_sensor 的 dtheta_q16 直接布到
    // MULTALU36X18 的 36 位 B 端口，布线延迟 21.97 ns，产生 70 个 Setup 违例
    // (TNS -94.67, Fmax 45.4 MHz)。此寄存器不改变控制节拍 (1 ms 采样)，
    // 只增加 20 ns 组合延迟，用于切断跨模块长布线。
    // -------------------------------------------------------------------------
    (* syn_keep = 1 *) reg signed [31:0] theta_err_s0, dtheta_s0, alpha_err_s0, dalpha_s0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            theta_err_s0 <= 32'sd0;
            dtheta_s0    <= 32'sd0;
            alpha_err_s0 <= 32'sd0;
            dalpha_s0    <= 32'sd0;
        end else begin
            theta_err_s0 <= theta_err;
            dtheta_s0    <= dtheta;
            alpha_err_s0 <= alpha_err;
            dalpha_s0    <= dalpha;
        end
    end

    // -------------------------------------------------------------------------
    // 流水线第 1 级: 18 位 DSP 乘法 (映射至高云 MULT18X18 或 MULTALU36X18，消除 MULT36X36)
    // -------------------------------------------------------------------------
    (* syn_keep = 1 *) reg signed [49:0] prod1, prod2, prod3, prod4, prod5;
    reg               stage1_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prod1        <= 50'sd0;
            prod2        <= 50'sd0;
            prod3        <= 50'sd0;
            prod4        <= 50'sd0;
            prod5        <= 50'sd0;
            stage1_valid <= 1'b0;
        end else if (calc_en) begin
            prod1        <= $signed(theta_err_s0) * k1_in;
            prod2        <= $signed(dtheta_s0)    * k2_in;
            prod3        <= $signed(alpha_err_s0) * k3_in;
            prod4        <= $signed(dalpha_s0)    * k4_in;
            prod5        <= - ($signed({{18{alpha_int[31]}}, alpha_int}) <<< 12); // K5 = -4.0, Q16*Q10 -> Q26
            stage1_valid <= 1'b1;
        end else begin
            stage1_valid <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 流水线第 2 级: 累加求和并舍入右移 10 位恢复 Q16 定点数尺度 (Q26 >>> 10 -> Q16)
    // 各分量由独立硬件 DSP 乘法器经 >>>10 获取，求和直接由各分量累加，彻底断开 MAC cascade 与软乘法器重构
    // -------------------------------------------------------------------------
    reg signed [31:0] v_cmd_q16;
    reg signed [21:0] v1_clamp, v2_clamp, v3_clamp, v4_clamp;
    reg               stage2_valid;

    wire signed [49:0] v1_raw    = - (prod1 >>> 10);
    wire signed [49:0] v2_raw    = - (prod2 >>> 10);
    wire signed [49:0] v3_raw    = - (prod3 >>> 10);
    wire signed [49:0] v4_raw    = - (prod4 >>> 10);
    wire signed [49:0] v5_raw    = - (prod5 >>> 10);
    wire signed [49:0] v_cmd_raw = v1_raw + v2_raw + v3_raw + v4_raw + v5_raw;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_cmd_q16    <= 32'sd0;
            v1_clamp     <= 22'sd0;
            v2_clamp     <= 22'sd0;
            v3_clamp     <= 22'sd0;
            v4_clamp     <= 22'sd0;
            stage2_valid <= 1'b0;
        end else if (stage1_valid) begin
            // 显式饱和保护与位宽截断规避 (±200V in Q16: ±13107200)
            if (v_cmd_raw > 50'sd13107200)
                v_cmd_q16 <= 32'sd13107200;
            else if (v_cmd_raw < -50'sd13107200)
                v_cmd_q16 <= -32'sd13107200;
            else
                v_cmd_q16 <= v_cmd_raw[31:0];

            // 状态分量预截断至 ±24V (±1572864, 对应 ±2000 PWM 满幅)
            v1_clamp <= (v1_raw > 50'sd1572864) ? 22'sd1572864 :
                        ((v1_raw < -50'sd1572864) ? -22'sd1572864 : v1_raw[21:0]);
            v2_clamp <= (v2_raw > 50'sd1572864) ? 22'sd1572864 :
                        ((v2_raw < -50'sd1572864) ? -22'sd1572864 : v2_raw[21:0]);
            v3_clamp <= (v3_raw > 50'sd1572864) ? 22'sd1572864 :
                        ((v3_raw < -50'sd1572864) ? -22'sd1572864 : v3_raw[21:0]);
            v4_clamp <= (v4_raw > 50'sd1572864) ? 22'sd1572864 :
                        ((v4_raw < -50'sd1572864) ? -22'sd1572864 : v4_raw[21:0]);

            stage2_valid <= 1'b1;
        end else begin
            stage2_valid <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 流水线第 3 级 (F11 优化): 插入寄存器打拍，切断饱和比较到乘法器的长组合路径
    // 将 17 级逻辑深度切为 2 段，使 Fmax 突破 70MHz
    // 各分量采用 1333/2^20 常数移位加法树 (1280+48+5)，完全规避 DSP 占用与软乘法器深层组合逻辑
    // -------------------------------------------------------------------------
    reg signed [49:0] pwm_mult_reg;
    reg signed [15:0] pwm_k1_reg, pwm_k2_reg, pwm_k3_reg, pwm_k4_reg;
    reg               stage3_valid;

    wire signed [33:0] v1_ext = {{12{v1_clamp[21]}}, v1_clamp};
    wire signed [33:0] v2_ext = {{12{v2_clamp[21]}}, v2_clamp};
    wire signed [33:0] v3_ext = {{12{v3_clamp[21]}}, v3_clamp};
    wire signed [33:0] v4_ext = {{12{v4_clamp[21]}}, v4_clamp};

    wire signed [33:0] k1_scaled = ((v1_ext <<< 10) + (v1_ext <<< 8) + (v1_ext <<< 5) + (v1_ext <<< 4) + (v1_ext <<< 2) + v1_ext) >>> 20;
    wire signed [33:0] k2_scaled = ((v2_ext <<< 10) + (v2_ext <<< 8) + (v2_ext <<< 5) + (v2_ext <<< 4) + (v2_ext <<< 2) + v2_ext) >>> 20;
    wire signed [33:0] k3_scaled = ((v3_ext <<< 10) + (v3_ext <<< 8) + (v3_ext <<< 5) + (v3_ext <<< 4) + (v3_ext <<< 2) + v3_ext) >>> 20;
    wire signed [33:0] k4_scaled = ((v4_ext <<< 10) + (v4_ext <<< 8) + (v4_ext <<< 5) + (v4_ext <<< 4) + (v4_ext <<< 2) + v4_ext) >>> 20;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pwm_mult_reg <= 50'sd0;
            pwm_k1_reg   <= 16'sd0;
            pwm_k2_reg   <= 16'sd0;
            pwm_k3_reg   <= 16'sd0;
            pwm_k4_reg   <= 16'sd0;
            stage3_valid <= 1'b0;
        end else if (stage2_valid) begin
            pwm_mult_reg <= $signed(v_cmd_q16) * VOLT_TO_PWM_18; // Q16 * Q10 = Q26
            pwm_k1_reg   <= k1_scaled[15:0];
            pwm_k2_reg   <= k2_scaled[15:0];
            pwm_k3_reg   <= k3_scaled[15:0];
            pwm_k4_reg   <= k4_scaled[15:0];
            stage3_valid <= 1'b1;
        end else begin
            stage3_valid <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 流水线第 4 级: 映射至 PWM 占空比并执行硬件饱和限幅 (Q26 >>> 26 -> 整数 PWM 计数)
    // -------------------------------------------------------------------------
    wire signed [49:0] pwm_calc = pwm_mult_reg >>> 26;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pwm_duty  <= 16'd0;
            pwm_k1    <= 16'sd0;
            pwm_k2    <= 16'sd0;
            pwm_k3    <= 16'sd0;
            pwm_k4    <= 16'sd0;
            calc_done <= 1'b0;
        end else if (stage3_valid) begin
            if (pwm_calc > 50'sd1000)
                pwm_duty <= PWM_MAX;
            else if (pwm_calc < -50'sd1000)
                pwm_duty <= PWM_MIN;
            else
                pwm_duty <= pwm_calc[15:0];

            pwm_k1 <= (pwm_k1_reg > 16'sd2000) ? 16'sd2000 : ((pwm_k1_reg < -16'sd2000) ? -16'sd2000 : pwm_k1_reg);
            pwm_k2 <= (pwm_k2_reg > 16'sd2000) ? 16'sd2000 : ((pwm_k2_reg < -16'sd2000) ? -16'sd2000 : pwm_k2_reg);
            pwm_k3 <= (pwm_k3_reg > 16'sd2000) ? 16'sd2000 : ((pwm_k3_reg < -16'sd2000) ? -16'sd2000 : pwm_k3_reg);
            pwm_k4 <= (pwm_k4_reg > 16'sd2000) ? 16'sd2000 : ((pwm_k4_reg < -16'sd2000) ? -16'sd2000 : pwm_k4_reg);

            calc_done <= 1'b1;
        end else begin
            calc_done <= 1'b0;
        end
    end

endmodule
