// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一 (J280 姿态控制系统竞赛套件)
// 模块名称: angle_sensor_reader
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 倒立摆摆杆角度传感器 (12 位 SPI ADC / 磁编码器 / 电位器) 采集与解算模块
//           1. 内嵌高精度硬件 SPI 主机状态机 (驱动 CS_N, SCLK, 接收 MISO 串行数据)
//           2. 支持外部直接输入原始数据旁路模式 (兼容板载并行 ADC / 仿真注入)
//           3. 绝对垂直平衡零点校准寄存器 (零点偏置 offset 扣减)
//           4. 360° 全圆周角度越界解卷绕逻辑 (消除 0° 与 360° 边界处的突跳发散)
//           5. 硬件尺度定点化: 将 12 位采样刻度精准线性映射至 Q12.16 定点弧度 (rad)
//           6. 1ms 定时差分测速 + 一阶数字 IIR 低通滤波器输出超平滑摆杆角速度 dtheta (rad/s)
// =============================================================================

module angle_sensor_reader #(
    parameter integer CLK_FREQ_HZ   = 50_000_000, // 主系统时钟 (50MHz)
    parameter integer SPI_SCLK_HZ   = 2_500_000,  // SPI 时钟频率 (2.5MHz, 周期 400ns)
    parameter integer ADC_RESOLUTION= 12,         // 采样位数 (默认 12 位: 0~4095)
    parameter integer INVERT_DIR    = 0,          // 角度极性反转控制 (0: 正常, 1: 软取反)
    parameter integer USE_SPI_ADC   = 0           // 1: SPI 接口, 0: 3PA1030 并行直接输入 (默认 0 并行模式)
)(
    input  wire                   clk,            // 系统时钟 (50MHz)
    input  wire                   rst_n,          // 异步低电平复位
    input  wire                   calc_en,        // 1ms 控制主节拍脉冲 (启动一次完整转换)

    // 硬件 SPI 接口引脚 (连接套件上的 12 位 ADC 芯片或磁编码器)
    output reg                    spi_cs_n,       // SPI 片选信号 (低电平有效)
    output reg                    spi_sclk,       // SPI 同步时钟 (Mode 0: 空闲为低)
    input  wire                   spi_miso,       // SPI 从机串行数据输入

    // 零位与校准接口
    input  wire [11:0]            zero_offset_raw,// 摆杆绝对垂直朝上时的 ADC 原始计数值 (0~4095)

    // 外部并行原始数据旁路接口 (测试/板载直接 ADC 模式)
    input  wire                   ext_raw_valid,  // 外部直接有效标志
    input  wire [11:0]            ext_raw_data,   // 外部 12 位原始 ADC 码值

    // 状态解算输出接口 (与 LQR 姿态控制算法直接互联)
    output reg  [11:0]            raw_adc_data,   // 经采样锁存的 12 位原始 ADC 码值
    output reg  signed [31:0]     theta_err_q16,  // 摆杆偏离垂直倒立位置的弧度偏差 (Q12.16, 0 代表垂直)
    output reg  signed [31:0]     dtheta_q16,     // 摆杆滤波后角速度 (Q12.16 rad/s)
    output reg                    sample_done     // 单次采样转换解算完成脉冲
);

    // -------------------------------------------------------------------------
    // 1. SPI 时钟分频器生成 (50MHz -> 2.5MHz, 分频比 = 50M / (2.5M * 2) = 10)
    // -------------------------------------------------------------------------
    localparam integer SCLK_DIV = CLK_FREQ_HZ / (SPI_SCLK_HZ * 2);
    reg [7:0] sclk_cnt;
    reg       sclk_pulse;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sclk_cnt   <= 8'd0;
            sclk_pulse <= 1'b0;
        end else begin
            if (sclk_cnt >= SCLK_DIV - 1) begin
                sclk_cnt   <= 8'd0;
                sclk_pulse <= 1'b1;
            end else begin
                sclk_cnt   <= sclk_cnt + 1'b1;
                sclk_pulse <= 1'b0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. SPI 通信状态机 (标准 16 位传输时序，读取 12 位有效 ADC 转换数据)
    // -------------------------------------------------------------------------
    localparam STATE_IDLE    = 3'd0;
    localparam STATE_START   = 3'd1;
    localparam STATE_XFER    = 3'd2;
    localparam STATE_FINISH  = 3'd3;

    reg [2:0]  spi_state;
    reg [4:0]  bit_index;
    reg [15:0] shift_reg;
    reg [11:0] adc_latch;
    reg        adc_valid_internal;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            spi_state          <= STATE_IDLE;
            spi_cs_n           <= 1'b1;
            spi_sclk           <= 1'b0;
            bit_index          <= 5'd0;
            shift_reg          <= 16'd0;
            adc_latch          <= 12'd0;
            adc_valid_internal <= 1'b0;
        end else begin
            adc_valid_internal <= 1'b0;

            case (spi_state)
                STATE_IDLE: begin
                    spi_cs_n <= 1'b1;
                    spi_sclk <= 1'b0;
                    // 当收到 1ms 控制脉冲时，启动一次新的 SPI 帧采样
                    if (calc_en) begin
                        spi_cs_n  <= 1'b0;
                        bit_index <= 5'd0;
                        shift_reg <= 16'd0;
                        spi_state <= STATE_START;
                    end
                end

                STATE_START: begin
                    if (sclk_pulse) begin
                        spi_sclk  <= 1'b0;
                        spi_state <= STATE_XFER;
                    end
                end

                STATE_XFER: begin
                    if (sclk_pulse) begin
                        spi_sclk <= ~spi_sclk;
                        // 在 SCLK 上升沿采样 MISO 输入引脚 (SPI Mode 0)
                        if (~spi_sclk == 1'b1) begin
                            shift_reg <= {shift_reg[14:0], spi_miso};
                            bit_index <= bit_index + 1'b1;
                            if (bit_index >= 5'd15) begin
                                spi_state <= STATE_FINISH;
                            end
                        end
                    end
                end

                STATE_FINISH: begin
                    if (sclk_pulse) begin
                        spi_cs_n           <= 1'b1;
                        spi_sclk           <= 1'b0;
                        // 提取 12 位转换数据 (典型 ADC 如 ADS7886/MCP3201 位于中间高位或低 12 位)
                        adc_latch          <= shift_reg[11:0];
                        adc_valid_internal <= 1'b1;
                        spi_state          <= STATE_IDLE;
                    end
                end

                default: spi_state <= STATE_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 3. 原始数据选择 (根据 USE_SPI_ADC 选择内部 SPI 还是外部 3PA1030 并行直接输入)
    // -------------------------------------------------------------------------
    wire        process_trigger = USE_SPI_ADC ? adc_valid_internal : ext_raw_valid;
    wire [11:0] active_raw_adc  = USE_SPI_ADC ? adc_latch : ext_raw_data;

    // -------------------------------------------------------------------------
    // 4. 零滞后单拍接触毛刺抑制 + 绝对零点扣减与 360° 全圆周越界解卷绕 (Unwrapping)
    // -------------------------------------------------------------------------
    // 物理最大角速度 ±35 rad/s 在 1ms 内最大变化仅 ~2.0° (~23 LSB @ 12-bit)。
    // Phase 2 收紧阈值至 40 LSB (3.52° @ 12-bit, 即 10-bit 域 10 LSB)：
    // 若单拍出现 > 40 LSB 的孤立尖刺 (例如电位器滑片 1ms 接触毛刺),
    // 抑制器仅保持上一拍值 1 拍而不引入正常采样通道相位滞后; 若新值连续两拍维持
    // 则立即放行跟踪真实高速阶跃。
    localparam [11:0] ADC_GLITCH_STEP_MAX = 12'd40;

    reg        raw_valid_seen_r;
    reg [11:0] raw_prev_clean_r;
    reg [11:0] raw_spike_pend_r;
    reg        raw_spike_held_r;
    reg [11:0] adc_cand_r;
    reg [11:0] clean_raw_r;

    wire signed [11:0] sdiff_prev    = $signed(adc_cand_r - raw_prev_clean_r);
    wire [11:0]        abs_diff_prev = sdiff_prev[11] ? (-sdiff_prev) : sdiff_prev;
    wire signed [11:0] sdiff_pend    = $signed(adc_cand_r - raw_spike_pend_r);
    wire [11:0]        abs_diff_pend = sdiff_pend[11] ? (-sdiff_pend) : sdiff_pend;
    wire               accept_cand   = !raw_valid_seen_r ||
                                       (abs_diff_prev <= ADC_GLITCH_STEP_MAX) ||
                                       (raw_spike_held_r && (abs_diff_pend <= ADC_GLITCH_STEP_MAX));

    // 12 位 ADC 刻度范围: [0, 4095]
    // 设零点为 zero_offset_raw，则相对偏离量 diff = clean_raw_r - zero_offset_raw
    // 若 diff > 2047，说明从逆时针转过了半周边界，将其平移 -4096 (映射到 [-2048, 2047])
    // 若 diff < -2048，说明从顺时针转过了半周边界，将其平移 +4096
    // 这样摆杆在垂直向上 (theta = 0) 附近做微小左右摆动时，diff 严格围绕 0 线性连续变化！
    // -------------------------------------------------------------------------
    reg signed [12:0] diff_raw;
    reg signed [12:0] diff_unwrapped;

    always @(*) begin
        diff_raw = $signed({1'b0, clean_raw_r}) - $signed({1'b0, zero_offset_raw});
        if (diff_raw > 13'sd2047) begin
            diff_unwrapped = diff_raw - 13'sd4096;
        end else if (diff_raw < -13'sd2048) begin
            diff_unwrapped = diff_raw + 13'sd4096;
        end else begin
            diff_unwrapped = diff_raw;
        end
    end

    // -------------------------------------------------------------------------
    // 5. 角度尺度变换 (刻度 -> Q12.16 弧度) 与差分角速度滤波
    // -------------------------------------------------------------------------
    // 4096 刻度对应 2*pi rad
    // 定点数 Q16: theta_q16 = diff * (2 * pi * 65536 / 4096)
    // 2 * pi * 65536 = 411774.8 ~= 411775
    // 变换公式: (diff * 411775) >>> 12 (相当于先乘 411775 再除以 4096)
    //
    // 角速度计算:
    // 在 1ms 周期内: dtheta_raw = (theta_err_q16 - theta_err_prev) * 1000
    // 一阶 IIR 滤波: dtheta = dtheta + 0.35 * (dtheta_raw - dtheta)
    // -------------------------------------------------------------------------
    localparam signed [31:0] SCALE_NUM_Q16    = 32'sd411775;
    localparam signed [31:0] FILTER_ALPHA_Q16 = 32'sd7864;  // 滤波系数 0.12 * 65536 (截止频率 ~11Hz，彻底消除 10 位 ADC 离散速度底噪与电机高频抽动)

    // 64 位中间乘法节点避免位宽截断与符号位混淆
    wire signed [63:0] diff_scaled_64     = $signed({{51{diff_unwrapped[12]}}, diff_unwrapped}) * $signed(SCALE_NUM_Q16);
    wire signed [63:0] diff_rad_shifted   = diff_scaled_64 >>> 12;
    wire signed [31:0] diff_rad_q16       = diff_rad_shifted[31:0];

    reg signed [31:0] theta_prev_q16;
    reg signed [31:0] diff_raw_r;       // 拍1 寄存: 未解卷绕的角度差值
    reg signed [31:0] diff_unwrapped_r; // 拍2 寄存: 解卷绕后的角度差值 (切断 20ns 关键路径)
    reg signed [31:0] raw_dtheta_q16;   // 拍4 寄存: 8ms 均值换算后的原始角速度
    reg        [2:0]  filter_step;      // 5 状态流水步进

    // 8-Tap 摆杆角速度滑窗 (2026-10-20):
    // 3PA1030 实际有效分辨率为 10 bit (原始码值按 4 递增)，单步角度量化
    // 0.352 deg = 6.15 mrad。直接 1ms 差分时，±1 LSB 就对应 ±6.15 rad/s 的
    // 速度噪声，IIR(beta=0.12) 只能把它压到 0.74 rad/s，K2=-600 下仍有约
    // 36 PWM 的持续抖动 —— 这是平衡态电机嗡鸣的主要来源之一。
    // 改为 8ms 均值后分辨率提升到 0.77 rad/s (8 倍)，群延迟仅 4ms，
    // 对 1.58Hz 的摆杆不稳定极点相位影响约 2.3 deg，可忽略。
    reg signed [31:0] dtheta_step_pipe [0:7];
    reg signed [31:0] dtheta_sum_r;     // 拍3 寄存: 8ms 解卷绕差值累加
    wire signed [31:0] dtheta_sum_now = dtheta_step_pipe[0] + dtheta_step_pipe[1] +
                                       dtheta_step_pipe[2] + dtheta_step_pipe[3] +
                                       dtheta_step_pipe[4] + dtheta_step_pipe[5] +
                                       dtheta_step_pipe[6] + dtheta_step_pipe[7];

    // 拍 1 组合逻辑: 角度尺度变换结果与前一拍角度相减
    // diff_rad_q16 已含一次 64 位乘法 + >>>12，故本拍只做减法，不再串接后续乘法
    wire signed [31:0] current_theta_q16  = (INVERT_DIR == 0) ? diff_rad_q16 : (-diff_rad_q16);
    wire signed [31:0] diff_theta_raw     = current_theta_q16 - theta_prev_q16;

    // 拍 2 组合逻辑: 最短角位移解卷绕 (对标 controller.py#L208 的 %2pi 保护)
    // theta_err_q16 的定义域为 [-pi, +pi]（Q16: [-205887, +205887]）。当摆杆跨过
    // ±180° 边界时（起摆过程必然发生），直接相减会注入 ±2pi 的假跳变：
    //   例: +179° -> -179°（真实只动 2°）
    //       raw diff = -409488 Q16 -> 乘 1000 后 = -6248 rad/s 假尖峰
    //       真实角速度仅 34.9 rad/s，尖峰为其 179 倍
    // IIR (beta=0.35) 无法滤除该量级冲击，污染会持续 15~20ms，
    // 直接破坏起摆方向因子 theta_dot*cos(theta) 与能量判据。
    // 2pi 的 Q16 表示为 411775（与 SCALE_NUM_Q16 一致），pi 为 205887。
    wire signed [31:0] diff_theta_step    = (diff_raw_r >  32'sd205887) ? (diff_raw_r - 32'sd411775) :
                                           ((diff_raw_r < -32'sd205888) ? (diff_raw_r + 32'sd411775) :
                                                                          diff_raw_r);

    // 拍 3 组合逻辑: 8ms 差值累加除以 8 换算为 rad/s (×125) 并执行物理安全限幅
    // 独立占一拍，避免与解卷绕比较逻辑串联导致 20.2ns 时序违例
    wire signed [47:0] raw_dtheta_mult    = $signed(dtheta_sum_r) * 32'sd125;
    wire signed [31:0] raw_dtheta_calc    = raw_dtheta_mult[31:0];

    // 针对官方 FAQ 指出的 WDD35D4 电位器 345° 盲区 (约 15° 绝缘间隙) 的防御性限幅:
    // 摆杆在起摆旋转过程中越过 15° 盲区时, 滑片可能引起 ADC 码值跳变, 导致差分测速产生 90+ rad/s 虚假尖峰
    // 实际 90g 摆杆物理最大角速度约为 20~25 rad/s, 故设置 ±35 rad/s (Q16: 2293760) 物理安全门限
    // 既完全不影响正常起摆与自平衡 (实测最大仅 20.379 rad/s), 又能彻底遏制盲区跳变对动能计算与 IIR 滤波的冲击
    localparam signed [31:0] DTHETA_PHYS_LIMIT_Q16 = 32'sd2293760; // ±35 rad/s (Q16)
    wire signed [31:0] raw_dtheta_clamped = (raw_dtheta_calc > DTHETA_PHYS_LIMIT_Q16) ? DTHETA_PHYS_LIMIT_Q16 :
                                           ((raw_dtheta_calc < -DTHETA_PHYS_LIMIT_Q16) ? -DTHETA_PHYS_LIMIT_Q16 :
                                            raw_dtheta_calc);

    // 拍 4 组合逻辑: 针对已寄存的 raw_dtheta_q16 执行 IIR 滤波乘法
    wire signed [47:0] filter_diff_mult   = $signed(raw_dtheta_q16 - dtheta_q16) * $signed(FILTER_ALPHA_Q16);
    wire signed [47:0] filter_diff_shift  = filter_diff_mult >>> 16;
    wire signed [31:0] filter_diff_q16    = filter_diff_shift[31:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            raw_valid_seen_r <= 1'b0;
            raw_prev_clean_r <= 12'd0;
            raw_spike_pend_r <= 12'd0;
            raw_spike_held_r <= 1'b0;
            adc_cand_r       <= 12'd0;
            clean_raw_r      <= 12'd0;
            raw_adc_data     <= 12'd0;
            theta_err_q16    <= 32'sd0;
            theta_prev_q16   <= 32'sd0;
            diff_raw_r       <= 32'sd0;
            diff_unwrapped_r <= 32'sd0;
            raw_dtheta_q16   <= 32'sd0;
            dtheta_q16       <= 32'sd0;
            dtheta_sum_r     <= 32'sd0;
            dtheta_step_pipe[0] <= 32'sd0;
            dtheta_step_pipe[1] <= 32'sd0;
            dtheta_step_pipe[2] <= 32'sd0;
            dtheta_step_pipe[3] <= 32'sd0;
            dtheta_step_pipe[4] <= 32'sd0;
            dtheta_step_pipe[5] <= 32'sd0;
            dtheta_step_pipe[6] <= 32'sd0;
            dtheta_step_pipe[7] <= 32'sd0;
            sample_done      <= 1'b0;
            filter_step      <= 3'd0;
        end else if (filter_step == 3'd5) begin
            // 毛刺抑制预拍: 12-bit 模差尖刺抑制 (>64 LSB 单拍保持上拍干净值, 次拍稳态即跟随)
            if (accept_cand) begin
                clean_raw_r      <= adc_cand_r;
                raw_prev_clean_r <= adc_cand_r;
                raw_valid_seen_r <= 1'b1;
                raw_spike_held_r <= 1'b0;
            end else begin
                clean_raw_r      <= raw_prev_clean_r;
                raw_spike_pend_r <= adc_cand_r;
                raw_spike_held_r <= 1'b1;
            end
            filter_step <= 3'd6;
            sample_done <= 1'b0;
        end else if (filter_step == 3'd6) begin
            // 流水拍 1: 锁存去毛刺后 ADC 码值、更新角度、寄存未解卷绕差值
            raw_adc_data   <= clean_raw_r;
            theta_err_q16  <= current_theta_q16;
            theta_prev_q16 <= current_theta_q16;
            diff_raw_r     <= diff_theta_raw;
            filter_step    <= 3'd1;
            sample_done    <= 1'b0;
        end else if (filter_step == 3'd1) begin
            // 流水拍 2: 最短角位移解卷绕 + 推入 8-Tap 滑窗
            diff_unwrapped_r    <= diff_theta_step;
            dtheta_step_pipe[0] <= diff_theta_step;
            dtheta_step_pipe[1] <= dtheta_step_pipe[0];
            dtheta_step_pipe[2] <= dtheta_step_pipe[1];
            dtheta_step_pipe[3] <= dtheta_step_pipe[2];
            dtheta_step_pipe[4] <= dtheta_step_pipe[3];
            dtheta_step_pipe[5] <= dtheta_step_pipe[4];
            dtheta_step_pipe[6] <= dtheta_step_pipe[5];
            dtheta_step_pipe[7] <= dtheta_step_pipe[6];
            filter_step         <= 3'd2;
            sample_done         <= 1'b0;
        end else if (filter_step == 3'd2) begin
            // 流水拍 3: 8ms 解卷绕差值累加
            dtheta_sum_r <= dtheta_sum_now;
            filter_step  <= 3'd3;
            sample_done  <= 1'b0;
        end else if (filter_step == 3'd3) begin
            // 流水拍 4: ×125 换算为 rad/s 并执行 ±35 rad/s 盲区物理限幅
            raw_dtheta_q16 <= raw_dtheta_clamped;
            filter_step    <= 3'd4;
            sample_done    <= 1'b0;
        end else if (filter_step == 3'd4) begin
            // 流水拍 5: IIR 低通滤波并产生 sample_done 脉冲
            dtheta_q16  <= dtheta_q16 + filter_diff_q16;
            filter_step <= 3'd0;
            sample_done <= 1'b1;
        end else if (process_trigger) begin
            // 毛刺抑制锁存候选输入采样
            adc_cand_r  <= active_raw_adc;
            filter_step <= 3'd5;
            sample_done <= 1'b0;
        end else begin
            sample_done <= 1'b0;
        end
    end

endmodule
