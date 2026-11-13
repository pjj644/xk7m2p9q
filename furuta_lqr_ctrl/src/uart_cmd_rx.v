// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一 (J280 姿态控制系统竞赛套件)
// 模块名称: uart_cmd_rx
// 功能描述: 硬件高速调试串口指令与参数接收器 (115200 bps, 8-N-1)
//           支持双模式控制:
//           1. 单字符即时控制 ('S':启停, 'Z':归零, 'C':标定, 'M':模式, 'R':重置参数)
//           2. 二进制带校验在线调参与轨迹控制协议:
//              - CMD=0x01: 24 字节原子 PID/LQR 调参帧
//              - CMD=0x02: 12 字节轨迹控制帧 (目标角度、规划时长、模式选择、前馈使能)
//              - CMD=0x03: 6 字节零位设定帧
//
// 轨迹控制帧格式 (CMD=0x02, 12 字节):
//   [0..1] 0xAA 0x55 (同步字)
//   [2]    0x02 (CMD_TRAJ_CTRL)
//   [3..6] target_alpha_q16 (int32 big-endian, Q12.16 目标角度)
//   [7..8] duration_ms (uint16 big-endian, 规划时长)
//   [9]    mode_sel (uint8, 0:0°保持, 1:S曲线定点伺服, 2:0.2Hz正弦跟踪)
//   [10]   param_flags (uint8, bit0: 前馈使能 ff_enable)
//   [11]   checksum = (0x02 + byte3 + ... + byte10) & 0xFF
// =============================================================================

module uart_cmd_rx #(
    parameter integer CLK_FREQ_HZ = 50_000_000,
    parameter integer UART_BAUD   = 115_200,
    // 默认基准控制参数 (实物闭环长稳验证达标最优常数: 保持率与无漂移兼顾)
    parameter signed [17:0] DEF_K1 = -18'sd16500,          // -16.113 V/rad (2026-10-20 实测最优内环刚度)
    parameter signed [17:0] DEF_K2 = -18'sd1020,           // -0.996 V/(rad/s) (强微分阻尼, 抵消 pk4 使摆杆刹停在自锁核内)
    parameter signed [17:0] DEF_K3 = -18'sd600,            // -0.586 V/rad (抑制大偏角非最小相位冲浪, 确保异位停顿满足 <=1.1° 重锚定判据)
    parameter signed [17:0] DEF_K4_MIN = -18'sd4800,       // -4.688 V/(rad/s) (低速强阻尼抑制外围滑行, 停稳 200ms 后自动切除齿隙微振)
    parameter signed [17:0] DEF_K4_MAX = -18'sd3200,       // -3.125 V/(rad/s) (高速段适度阻尼, 兼顾捕获瞬态收敛)
    parameter signed [17:0] DEF_K4 = DEF_K4_MIN,           // 兼容原有 DEF_K4 参数名
    parameter signed [31:0] DEF_KICK_ACC_Q16 = 32'sd857222, // 13.08 rad/s^2 * 65536 (实测平滑起摆冲顶推力)
    parameter [11:0]        DEF_ZERO_OFFSET   = 12'd3196     // 默认垂直绝对零位基准 (多轮静态锁死段实测 ADC 中位数黄金点 3196)
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   uart_rx,

    // 单拍按键脉冲模拟输出 (1 时钟周期高有效脉冲)
    output reg                    cmd_sw1_pulse,       // 'S'/'s': 电机启停切换
    output reg                    cmd_sw2_pulse,       // 'Z'/'z': 水平转臂归零
    output reg                    cmd_sw3_pulse,       // 'C'/'c': 垂直绝对零位标定
    output reg                    cmd_sw4_pulse,       // 'M'/'m': 轨迹模式轮换
    output reg                    cmd_reset_pulse,     // 'R'/'r': 恢复默认参数
    output reg                    cmd_motor_start_pulse,// 'S'/'s'/'1': 显式启动电机脉冲
    output reg                    cmd_motor_stop_pulse, // 'E'/'e'/'X'/'x'/'Q'/'q'/'0': 显式急停电机脉冲
    output reg cmd_mode2_capture_pulse, // D: capture; no motor side effects
    output reg cmd_mode2_predict_pulse, // J: Mode 2 predictor comparison
    output reg cmd_mode2_control_pulse, // K: bounded predictive correction
    output reg cmd_nn_toggle_pulse,     // 'N'/'n': 切换神经网络 (NN) 与 LQR 控制核
    output reg                    cmd_query_state_pulse, // V/v: complete read-only snapshot
    output reg [31:0]             state_query_seq,
    output reg [15:0]             param_duration_ms, // readback only; not a motion time limit
    output reg                    cmd_query_params_pulse, // 'P'/'p'/'?': 参数查询与回显脉冲
    output reg                    cmd_servo_zero_hold_pulse, // 'F'/'f': Mode 1 diagnostic toggle (top-level gated)
    output reg                    cmd_servo_linear_pulse, // 'G'/'g': Mode 1 position-shaping diagnostic
    output reg                    cmd_servo_gain_pulse, // 'H'/'h': Mode 1 position-stiffness diagnostic
    output reg                    cmd_mode1_trim_query_pulse,
    output reg signed [7:0]       param_mode1_trim_pulses, // physical +120 deg / 347 counts plus [-50,+50] counts

    // Mode 3 only, physical radians Q16. Neither command starts the motor.
    // 0x07: live target [-360,+360] deg; 0x08: compensation [-30,+30] deg.
    output reg signed [31:0] param_mode3_live_q16,
    output reg signed [31:0] param_mode3_offset_q16,
    output reg cmd_mode3_live_pulse,

    // 动态在线调参寄存器输出 (CMD=0x01)
    output reg  signed [17:0]     param_k1_18,
    output reg  signed [17:0]     param_k2_18,
    output reg  signed [17:0]     param_k3_18,
    output reg  signed [17:0]     param_k4_18,         // K4_min (默认 -18'sd4800)
    output reg  signed [17:0]     param_k4_max_18,     // K4_max (默认 -18'sd3200)
    output reg  signed [31:0]     param_kick_acc_q16,
    output reg                    param_updated_pulse, // 参数更新单拍脉冲

    // 轨迹在线控制接口 (拓展要求 1 & 2 & 3, CMD=0x02 12字节帧)
    output reg  signed [31:0]     param_target_alpha_q16,
    output reg  [1:0]             param_traj_mode,
    output reg                    param_ff_en,
    output reg                    cmd_traj_target_pulse,

    // 标定专用开环摆杆零点偏置接口 (CMD=0x05 6字节帧, 仅 Mode 1/2 生效)
    //   载荷: [0]=enable, [1]=bias (signed 8bit, 12位ADC码)
    //   Mode 0 / Mode 3 下该覆盖值被顶层强制旁路, 不影响固化逻辑。
    output reg                    param_cal_en,
    output reg  signed [7:0]      param_cal_bias_8,

    // 零位在线微调与设定寄存器接口 (CMD=0x03)
    output reg  [11:0]            param_zero_offset_12,
    output reg                    param_zero_updated_pulse,
    input  wire [11:0]            hw_calib_zero_in,    // 外部按键/自动标定锁存的新零位同步输入
    input  wire                   hw_calib_pulse_in,   // 外部标定有效脉冲

    // 原始接收字节镜像输出 (供独立扩展协议模块如 uart_weight_loader 共享物理串口流)
    output wire [7:0]             rx_byte_mon,
    output wire                   rx_byte_valid_mon
);

    assign rx_byte_mon       = rx_byte;
    assign rx_byte_valid_mon = rx_byte_valid;

    // -------------------------------------------------------------------------
    // 1. 物理引脚双级同步器与边沿检测
    // -------------------------------------------------------------------------
    reg [1:0] rx_sync;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            rx_sync <= 2'b11;
        else
            rx_sync <= {rx_sync[0], uart_rx};
    end
    wire rx_bit = rx_sync[1];

    // -------------------------------------------------------------------------
    // 2. UART 8-N-1 字节级接收状态机
    // -------------------------------------------------------------------------
    localparam integer BIT_CNT_MAX   = CLK_FREQ_HZ / UART_BAUD; // 434
    localparam integer HALF_BIT_CNT  = BIT_CNT_MAX / 2;         // 217

    localparam [1:0] RX_IDLE  = 2'd0;
    localparam [1:0] RX_START = 2'd1;
    localparam [1:0] RX_DATA  = 2'd2;
    localparam [1:0] RX_STOP  = 2'd3;

    reg [1:0]  rx_state;
    reg [15:0] baud_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  rx_shift;
    reg [7:0]  rx_byte;
    reg        rx_byte_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_state      <= RX_IDLE;
            baud_cnt      <= 16'd0;
            bit_idx       <= 3'd0;
            rx_shift      <= 8'd0;
            rx_byte       <= 8'd0;
            rx_byte_valid <= 1'b0;
        end else begin
            rx_byte_valid <= 1'b0;
            case (rx_state)
                RX_IDLE: begin
                    baud_cnt <= 16'd0;
                    bit_idx  <= 3'd0;
                    if (rx_bit == 1'b0) // 检测到起始位下降沿
                        rx_state <= RX_START;
                end

                RX_START: begin
                    if (baud_cnt >= HALF_BIT_CNT - 1) begin
                        baud_cnt <= 16'd0;
                        if (rx_bit == 1'b0) // 起始位中点采样依然为 0，确认有效
                            rx_state <= RX_DATA;
                        else
                            rx_state <= RX_IDLE; // 噪声干扰，放弃
                    end else begin
                        baud_cnt <= baud_cnt + 1'b1;
                    end
                end

                RX_DATA: begin
                    if (baud_cnt >= BIT_CNT_MAX - 1) begin
                        baud_cnt           <= 16'd0;
                        rx_shift[bit_idx]  <= rx_bit; // 采样数据位 (LSB 先出)
                        if (bit_idx == 3'd7) begin
                            bit_idx  <= 3'd0;
                            rx_state <= RX_STOP;
                        end else begin
                            bit_idx  <= bit_idx + 1'b1;
                        end
                    end else begin
                        baud_cnt <= baud_cnt + 1'b1;
                    end
                end

                RX_STOP: begin
                    if (baud_cnt >= BIT_CNT_MAX - 1) begin
                        baud_cnt <= 16'd0;
                        if (rx_bit == 1'b1) begin // 停止位验证
                            rx_byte       <= rx_shift;
                            rx_byte_valid <= 1'b1;
                        end
                        rx_state <= RX_IDLE;
                    end else begin
                        baud_cnt <= baud_cnt + 1'b1;
                    end
                end

                default: rx_state <= RX_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 3. 指令与调参协议解析状态机 (带 50ms 帧超时保护)
    // -------------------------------------------------------------------------
    localparam [2:0] PKT_IDLE     = 3'd0;
    localparam [2:0] PKT_SYNC2    = 3'd1;
    localparam [2:0] PKT_CMD      = 3'd2;
    localparam [2:0] PKT_DATA     = 3'd3;
    localparam [2:0] PKT_CHK      = 3'd4;
    localparam [2:0] PKT_NN_SYNC2 = 3'd5;
    localparam [2:0] PKT_NN_CMD   = 3'd6;
    localparam [2:0] PKT_NN_SKIP  = 3'd7;

    reg [2:0]  pkt_state;
    reg [7:0]  pkt_cmd;
    reg [4:0]  byte_idx;
    reg [7:0]  chk_sum;
    reg        nn_skip_hdr;
    reg [2:0]  nn_hdr_idx;
    reg [7:0]  nn_skip_rem;
    wire [5:0] nn_word_cnt_clamped = (rx_byte > 8'd32) ? 6'd32 : rx_byte[5:0];
    reg [7:0]  pkt_buf [23:0];
    reg [23:0] timeout_cnt;

    localparam integer TIMEOUT_LIMIT = CLK_FREQ_HZ / 20; // 50ms 超时
    localparam integer GAP_LIMIT     = CLK_FREQ_HZ / 500; // 2ms 帧间隙定时阈值 (向下兼容 20 字节旧帧)

    reg [16:0] gap_cnt;
    reg        gap_timer_en;
    reg        legacy_20_candidate;
    reg [7:0]  chk_sum_20;

    wire [31:0] full_k1     = {pkt_buf[0],  pkt_buf[1],  pkt_buf[2],  pkt_buf[3]};
    wire [31:0] full_k2     = {pkt_buf[4],  pkt_buf[5],  pkt_buf[6],  pkt_buf[7]};
    wire [31:0] full_k3     = {pkt_buf[8],  pkt_buf[9],  pkt_buf[10], pkt_buf[11]};
    wire [31:0] full_k4_min = {pkt_buf[12], pkt_buf[13], pkt_buf[14], pkt_buf[15]};
    wire [31:0] full_k4_max = {pkt_buf[16], pkt_buf[17], pkt_buf[18], pkt_buf[19]};
    wire [31:0] full_kick   = {pkt_buf[20], pkt_buf[21], pkt_buf[22], pkt_buf[23]};

    // 20 字节旧帧别名定义:
    wire [31:0] full_k4_legacy   = {pkt_buf[12], pkt_buf[13], pkt_buf[14], pkt_buf[15]};
    wire [31:0] full_kick_legacy = {pkt_buf[16], pkt_buf[17], pkt_buf[18], pkt_buf[19]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cmd_sw1_pulse            <= 1'b0;
            cmd_sw2_pulse            <= 1'b0;
            cmd_sw3_pulse            <= 1'b0;
            cmd_sw4_pulse            <= 1'b0;
            cmd_reset_pulse          <= 1'b0;
            cmd_motor_start_pulse    <= 1'b0;
            cmd_motor_stop_pulse     <= 1'b0;
            cmd_query_params_pulse   <= 1'b0;
            cmd_query_state_pulse    <= 1'b0;
            cmd_mode2_capture_pulse <= 1'b0;
            cmd_mode2_predict_pulse <= 1'b0;
            cmd_mode2_control_pulse <= 1'b0;
            cmd_nn_toggle_pulse     <= 1'b0;
            cmd_servo_zero_hold_pulse <= 1'b0;
            cmd_servo_linear_pulse <= 1'b0;
            cmd_servo_gain_pulse <= 1'b0;
            cmd_mode1_trim_query_pulse <= 1'b0;
            cmd_mode3_live_pulse <= 1'b0;
            param_mode1_trim_pulses <= 8'sd0;
            param_mode3_live_q16 <= 32'sd0;
            param_mode3_offset_q16 <= 32'sd0;
            param_k1_18              <= DEF_K1;
            param_k2_18              <= DEF_K2;
            param_k3_18              <= DEF_K3;
            param_k4_18              <= DEF_K4_MIN;
            param_k4_max_18          <= DEF_K4_MAX;
            param_kick_acc_q16       <= DEF_KICK_ACC_Q16;
            param_updated_pulse      <= 1'b0;
            param_target_alpha_q16   <= 32'sd0;
            param_traj_mode          <= 2'b00;
            state_query_seq          <= 32'd0;
            param_duration_ms        <= 16'd1024;
            param_ff_en              <= 1'b1;
            cmd_traj_target_pulse    <= 1'b0;
            param_zero_offset_12     <= DEF_ZERO_OFFSET;
            param_zero_updated_pulse <= 1'b0;
            param_cal_en             <= 1'b0;   // 标定覆盖默认关闭
            param_cal_bias_8         <= 8'sd0;
            pkt_state                <= PKT_IDLE;
            pkt_cmd                  <= 8'd0;
            byte_idx                 <= 5'd0;
            chk_sum                  <= 8'd0;
            nn_skip_hdr              <= 1'b0;
            nn_hdr_idx               <= 3'd0;
            nn_skip_rem              <= 8'd0;
            chk_sum_20               <= 8'd0;
            timeout_cnt              <= 24'd0;
            gap_cnt                  <= 17'd0;
            gap_timer_en             <= 1'b0;
            legacy_20_candidate      <= 1'b0;
        end else begin
            // 默认单拍脉冲清零
            cmd_sw1_pulse            <= 1'b0;
            cmd_sw2_pulse            <= 1'b0;
            cmd_sw3_pulse            <= 1'b0;
            cmd_sw4_pulse            <= 1'b0;
            cmd_reset_pulse          <= 1'b0;
            cmd_motor_start_pulse    <= 1'b0;
            cmd_motor_stop_pulse     <= 1'b0;
            cmd_query_params_pulse   <= 1'b0;
            cmd_query_state_pulse    <= 1'b0;
            cmd_mode2_capture_pulse <= 1'b0;
            cmd_mode2_predict_pulse <= 1'b0;
            cmd_mode2_control_pulse <= 1'b0;
            cmd_nn_toggle_pulse     <= 1'b0;
            cmd_servo_zero_hold_pulse <= 1'b0;
            cmd_servo_linear_pulse <= 1'b0;
            cmd_servo_gain_pulse <= 1'b0;
            cmd_mode1_trim_query_pulse <= 1'b0;
            cmd_mode3_live_pulse <= 1'b0;
            param_updated_pulse      <= 1'b0;
            cmd_traj_target_pulse    <= 1'b0;
            param_zero_updated_pulse <= 1'b0;

            // 硬件按键/自动标定触发时，同步更新内部零位寄存器
            if (hw_calib_pulse_in) begin
                param_zero_offset_12 <= hw_calib_zero_in;
            end

            // 2ms 帧间隙定时器 (向下兼容 20 字节旧调参帧)
            if (gap_timer_en) begin
                if (gap_cnt >= GAP_LIMIT) begin
                    gap_timer_en <= 1'b0;
                    if (legacy_20_candidate && (pkt_state == PKT_DATA)) begin
                        // 确认收到 20 字节旧帧并校验通过，且后续无多余字节
                        param_k1_18         <= full_k1[17:0];
                        param_k2_18         <= full_k2[17:0];
                        param_k3_18         <= full_k3[17:0];
                        param_k4_18         <= full_k4_legacy[17:0];
                        param_k4_max_18     <= full_k4_legacy[17:0];
                        param_kick_acc_q16  <= full_kick_legacy;
                        param_updated_pulse <= 1'b1;
                    end
                    legacy_20_candidate <= 1'b0;
                    pkt_state           <= PKT_IDLE;
                end else begin
                    gap_cnt <= gap_cnt + 1'b1;
                end
            end else begin
                gap_cnt <= 17'd0;
            end

            // 超时计数
            if (pkt_state != PKT_IDLE) begin
                if (timeout_cnt >= TIMEOUT_LIMIT) begin
                    pkt_state           <= PKT_IDLE;
                    timeout_cnt         <= 24'd0;
                    gap_timer_en        <= 1'b0;
                    legacy_20_candidate <= 1'b0;
                end else begin
                    timeout_cnt <= timeout_cnt + 1'b1;
                end
            end else begin
                timeout_cnt <= 24'd0;
            end

            if (rx_byte_valid) begin
                timeout_cnt <= 24'd0; // 收到有效字节，刷新超时计数器
                case (pkt_state)
                    PKT_IDLE: begin
                        // 1. 优先判定单字节 ASCII 快捷指令
                        if (rx_byte == 8'h53 || rx_byte == 8'h73) begin          // 'S' / 's' (启停切换/启动)
                            cmd_sw1_pulse         <= 1'b1;
                            cmd_motor_start_pulse <= 1'b1;
                        end else if (rx_byte == 8'h31) begin                     // '1' (显式强制启动)
                            cmd_motor_start_pulse <= 1'b1;
                        end else if (rx_byte == 8'h45 || rx_byte == 8'h65 ||    // 'E' / 'e' (Emergency Stop)
                                   rx_byte == 8'h58 || rx_byte == 8'h78 ||    // 'X' / 'x' (Exit / Stop)
                                   rx_byte == 8'h51 || rx_byte == 8'h71 ||    // 'Q' / 'q' (Quit / Stop)
                                   rx_byte == 8'h30) begin                    // '0' (显式停机)
                            cmd_motor_stop_pulse  <= 1'b1;
                            param_cal_en          <= 1'b0;   // 急停必定撤销标定覆盖
                        end else if (rx_byte == 8'h5A || rx_byte == 8'h7A) begin // 'Z' / 'z' (归零)
                            cmd_sw2_pulse <= 1'b1;
                        end else if (rx_byte == 8'h43 || rx_byte == 8'h63) begin // 'C' / 'c' (标定)
                            cmd_sw3_pulse <= 1'b1;
                        end else if (rx_byte == 8'h4D || rx_byte == 8'h6D) begin // 'M' / 'm' (模式)
                            cmd_sw4_pulse <= 1'b1;
                        end else if (rx_byte == 8'h44 || rx_byte == 8'h64) begin
                            cmd_mode2_capture_pulse <= 1'b1;
                        end else if (rx_byte == 8'h4A || rx_byte == 8'h6A) begin
                            cmd_mode2_predict_pulse <= 1'b1;
                        end else if (rx_byte == 8'h4B || rx_byte == 8'h6B) begin
                            cmd_mode2_control_pulse <= 1'b1;
                        end else if (rx_byte == 8'h4E || rx_byte == 8'h6E) begin // 'N'/'n': toggle NN vs LQR controller
                            cmd_nn_toggle_pulse <= 1'b1;
                        end else if (rx_byte == 8'h56 || rx_byte == 8'h76) begin // V/v, no control side effects
                            cmd_query_state_pulse <= 1'b1;
                            state_query_seq <= state_query_seq + 32'd1;
                        end else if (rx_byte == 8'h50 || rx_byte == 8'h70 || rx_byte == 8'h3F) begin // 'P' / 'p' / '?' (参数查询与回显)
                            cmd_query_params_pulse <= 1'b1;
                        end else if (rx_byte == 8'h46 || rx_byte == 8'h66) begin // 'F'/'f': diagnostic toggle
                            cmd_servo_zero_hold_pulse <= 1'b1;
                        end else if (rx_byte == 8'h47 || rx_byte == 8'h67) begin // 'G'/'g': diagnostic toggle
                            cmd_servo_linear_pulse <= 1'b1;
                        end else if (rx_byte == 8'h48 || rx_byte == 8'h68) begin // 'H'/'h': diagnostic toggle
                            cmd_servo_gain_pulse <= 1'b1;
                        end else if (rx_byte == 8'h3E) begin // '>': target trim +1 pulse
                            if (param_mode1_trim_pulses < 8'sd50)
                                param_mode1_trim_pulses <= param_mode1_trim_pulses + 8'sd1;
                            cmd_mode1_trim_query_pulse <= 1'b1;
                        end else if (rx_byte == 8'h3C) begin // '<': target trim -1 pulse
                            if (param_mode1_trim_pulses > -8'sd50)
                                param_mode1_trim_pulses <= param_mode1_trim_pulses - 8'sd1;
                            cmd_mode1_trim_query_pulse <= 1'b1;
                        end else if (rx_byte == 8'h7D) begin // '}': target trim +5 pulses
                            param_mode1_trim_pulses <= (param_mode1_trim_pulses > 8'sd45) ? 8'sd50 : param_mode1_trim_pulses + 8'sd5;
                            cmd_mode1_trim_query_pulse <= 1'b1;
                        end else if (rx_byte == 8'h7B) begin // '{': target trim -5 pulses
                            param_mode1_trim_pulses <= (param_mode1_trim_pulses < -8'sd45) ? -8'sd50 : param_mode1_trim_pulses - 8'sd5;
                            cmd_mode1_trim_query_pulse <= 1'b1;
                        end else if (rx_byte == 8'h54 || rx_byte == 8'h74) begin // 'T': clear target trim
                            param_mode1_trim_pulses <= 8'sd0;
                            cmd_mode1_trim_query_pulse <= 1'b1;
                        end else if (rx_byte == 8'h55 || rx_byte == 8'h75) begin // 'U': query target trim
                            cmd_mode1_trim_query_pulse <= 1'b1;
                        end else if (rx_byte == 8'h2B) begin                     // '+' (零位微调 +1)
                            param_zero_offset_12     <= param_zero_offset_12 + 12'd1;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h2D) begin                     // '-' (零位微调 -1)
                            param_zero_offset_12     <= param_zero_offset_12 - 12'd1;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h5D) begin                     // ']' (零位粗调 +5)
                            param_zero_offset_12     <= param_zero_offset_12 + 12'd5;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h5B) begin                     // '[' (零位粗调 -5)
                            param_zero_offset_12     <= param_zero_offset_12 - 12'd5;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h52 || rx_byte == 8'h72) begin // 'R' / 'r' (重置参数)
                            param_k1_18              <= DEF_K1;
                            param_k2_18              <= DEF_K2;
                            param_k3_18              <= DEF_K3;
                            param_k4_18              <= DEF_K4_MIN;
                            param_k4_max_18          <= DEF_K4_MAX;
                            param_kick_acc_q16       <= DEF_KICK_ACC_Q16;
                            param_target_alpha_q16   <= 32'sd0;
                            param_traj_mode          <= 2'b00;
                            param_duration_ms        <= 16'd1024;
                            param_ff_en              <= 1'b1;
                            param_zero_offset_12     <= DEF_ZERO_OFFSET;
                            param_zero_updated_pulse <= 1'b1;
                            param_cal_en             <= 1'b0;   // 复位参数必定撤销标定覆盖
                            param_cal_bias_8         <= 8'sd0;
                            param_mode1_trim_pulses  <= 8'sd0;
                            cmd_reset_pulse          <= 1'b1;
                        end else if (rx_byte == 8'hAA) begin
                            // 2. 检测到二进制调参/控制帧同步字 1
                            pkt_state <= PKT_SYNC2;
                        end else if (rx_byte == 8'hEA) begin
                            // 3. 检测到 NN 权重热更新帧同步字 1 (屏蔽载荷中的 ASCII 字符碰撞)
                            pkt_state <= PKT_NN_SYNC2;
                        end
                    end

                    PKT_NN_SYNC2: begin
                        if (rx_byte == 8'hAE)
                            pkt_state <= PKT_NN_CMD;
                        else if (rx_byte != 8'hEA)
                            pkt_state <= PKT_IDLE;
                    end

                    PKT_NN_CMD: begin
                        if (rx_byte == 8'h10) begin
                            // CMD_WRITE_CHUNK: 等待 5 字节头 (bank, layer, addr_h, addr_l, cnt)
                            nn_skip_hdr <= 1'b1;
                            nn_hdr_idx  <= 3'd0;
                            nn_skip_rem <= 8'd0;
                            pkt_state   <= PKT_NN_SKIP;
                        end else if (rx_byte == 8'h11 || rx_byte == 8'h12) begin
                            // CMD_SWITCH_BANK / CMD_NN_FORCE_EN: 1 字节参数 + 1 字节校验
                            nn_skip_hdr <= 1'b0;
                            nn_skip_rem <= 8'd2;
                            pkt_state   <= PKT_NN_SKIP;
                        end else begin
                            pkt_state <= PKT_IDLE;
                        end
                    end

                    PKT_NN_SKIP: begin
                        if (nn_skip_hdr) begin
                            if (nn_hdr_idx == 3'd4) begin
                                nn_skip_hdr <= 1'b0;
                                if (rx_byte == 8'd0)
                                    nn_skip_rem <= 8'd1;
                                else
                                    nn_skip_rem <= {1'b0, nn_word_cnt_clamped, 1'b0} + 8'd1;
                            end else begin
                                nn_hdr_idx <= nn_hdr_idx + 3'd1;
                            end
                        end else begin
                            if (nn_skip_rem <= 8'd1)
                                pkt_state <= PKT_IDLE;
                            else
                                nn_skip_rem <= nn_skip_rem - 8'd1;
                        end
                    end

                    PKT_SYNC2: begin
                        if (rx_byte == 8'h55)
                            pkt_state <= PKT_CMD;
                        else if (rx_byte != 8'hAA)
                            pkt_state <= PKT_IDLE;
                    end

                    PKT_CMD: begin
                        if (rx_byte == 8'h01) begin // CMD_SET_PARAMS (0x01) - 24 字节调参帧
                            pkt_cmd   <= 8'h01;
                            byte_idx  <= 5'd0;
                            chk_sum   <= 8'h01;
                            pkt_state <= PKT_DATA;
                        end else if (rx_byte == 8'h02) begin // CMD_SET_ZERO (0x02) - 6 字节零位设定帧 (向后兼容)
                            pkt_cmd   <= 8'h02;
                            byte_idx  <= 5'd0;
                            chk_sum   <= 8'h02;
                            pkt_state <= PKT_DATA;
                        end else if (rx_byte == 8'h04) begin // CMD_TRAJ_CTRL (0x04) - 12 字节轨迹控制帧
                            pkt_cmd   <= 8'h04;
                            byte_idx  <= 5'd0;
                            chk_sum   <= 8'h04;
                            pkt_state <= PKT_DATA;
                        end else if (rx_byte == 8'h05) begin // CMD_CAL_BIAS (0x05) - 6 字节开环零点偏置标定帧
                            pkt_cmd   <= 8'h05;
                            byte_idx  <= 5'd0;
                            chk_sum   <= 8'h05;
                            pkt_state <= PKT_DATA;
                        end else if (rx_byte == 8'h07 || rx_byte == 8'h08) begin
                            pkt_cmd <= rx_byte;
                            byte_idx <= 5'd0;
                            chk_sum <= rx_byte;
                            pkt_state <= PKT_DATA;
                        end else if (rx_byte == 8'h06) begin // signed int16 target trim, 6-byte frame
                            pkt_cmd <= 8'h06;
                            byte_idx <= 5'd0;
                            chk_sum <= 8'h06;
                            pkt_state <= PKT_DATA;
                        end else begin
                            pkt_state <= PKT_IDLE;
                        end
                    end

                    PKT_DATA: begin
                        pkt_buf[byte_idx] <= rx_byte;
                        chk_sum           <= chk_sum + rx_byte;

                        if (pkt_cmd == 8'h02 && byte_idx == 5'd1) begin
                            // CMD_SET_ZERO (0x02): 2 字节载荷结束，等待校验字
                            pkt_state <= PKT_CHK;
                        end else if (pkt_cmd == 8'h04 && byte_idx == 5'd7) begin
                            // CMD_TRAJ_CTRL (0x04): 8 字节载荷结束，等待校验字
                            pkt_state <= PKT_CHK;
                        end else if ((pkt_cmd == 8'h07 || pkt_cmd == 8'h08) && byte_idx == 5'd3) begin
                            pkt_state <= PKT_CHK;
                        end else if ((pkt_cmd == 8'h05 || pkt_cmd == 8'h06) && byte_idx == 5'd1) begin
                            // CMD_CAL_BIAS (0x05): 2 字节载荷结束，等待校验字
                            pkt_state <= PKT_CHK;
                        end else if (pkt_cmd == 8'h01) begin
                            if (byte_idx == 5'd19) begin
                                // 收到第 20 个载荷字节，记录此时的前 20 字节累计校验和
                                chk_sum_20 <= chk_sum + rx_byte;
                                byte_idx   <= byte_idx + 1'b1;
                            end else if (byte_idx == 5'd20) begin
                                // 收到第 21 个字节: 既可能是 20 字节旧帧的校验和，也可能是 24 字节新帧的第 21 个载荷字节
                                if (rx_byte == chk_sum_20) begin
                                    legacy_20_candidate <= 1'b1;
                                    gap_timer_en        <= 1'b1;
                                    gap_cnt             <= 17'd0;
                                end
                                byte_idx <= byte_idx + 1'b1;
                            end else if (byte_idx == 5'd23) begin
                                // 24 字节载荷完整收满，清除旧帧候选并转入校验字检查
                                legacy_20_candidate <= 1'b0;
                                gap_timer_en        <= 1'b0;
                                pkt_state           <= PKT_CHK;
                            end else begin
                                // 收到新字节，说明是 24 字节新帧，取消旧帧候选
                                legacy_20_candidate <= 1'b0;
                                gap_timer_en        <= 1'b0;
                                byte_idx            <= byte_idx + 1'b1;
                            end
                        end else begin
                            byte_idx <= byte_idx + 1'b1;
                        end
                    end

                    PKT_CHK: begin
                        if (rx_byte == chk_sum) begin
                            if (pkt_cmd == 8'h01) begin
                                // 24 字节新帧校验通过，原子装载全部 6 项控制参数
                                param_k1_18         <= full_k1[17:0];
                                param_k2_18         <= full_k2[17:0];
                                param_k3_18         <= full_k3[17:0];
                                param_k4_18         <= full_k4_min[17:0]; // K4_min
                                param_k4_max_18     <= full_k4_max[17:0]; // K4_max
                                param_kick_acc_q16  <= full_kick;
                                param_updated_pulse <= 1'b1;
                            end else if (pkt_cmd == 8'h02) begin
                                // 6 字节零位参数帧校验通过，原子装载 12 位零位参数 (向后兼容)
                                param_zero_offset_12     <= {pkt_buf[0][3:0], pkt_buf[1]};
                                param_zero_updated_pulse <= 1'b1;
                            end else if (pkt_cmd == 8'h04) begin
                                // 12 字节轨迹控制帧校验通过，原子装载目标角与模式
                                param_target_alpha_q16 <= {pkt_buf[0], pkt_buf[1], pkt_buf[2], pkt_buf[3]};
                                param_traj_mode        <= pkt_buf[6][1:0];
                                param_duration_ms      <= {pkt_buf[4],pkt_buf[5]};
                                param_ff_en            <= pkt_buf[7][0];
                                cmd_traj_target_pulse  <= 1'b1;
                            end else if (pkt_cmd == 8'h05) begin
                                // 6 字节开环零点偏置标定帧: [0]=enable, [1]=signed 8bit bias
                                param_cal_en      <= pkt_buf[0][0];
                                param_cal_bias_8  <= pkt_buf[1];
                            end else if (pkt_cmd == 8'h07) begin
                                if ($signed({pkt_buf[0],pkt_buf[1],pkt_buf[2],pkt_buf[3]}) > 32'sd411775)
                                    param_mode3_live_q16 <= 32'sd411775;
                                else if ($signed({pkt_buf[0],pkt_buf[1],pkt_buf[2],pkt_buf[3]}) < -32'sd411775)
                                    param_mode3_live_q16 <= -32'sd411775;
                                else param_mode3_live_q16 <= {pkt_buf[0],pkt_buf[1],pkt_buf[2],pkt_buf[3]};
                                cmd_mode3_live_pulse <= 1'b1;
                            end else if (pkt_cmd == 8'h08) begin
                                if ($signed({pkt_buf[0],pkt_buf[1],pkt_buf[2],pkt_buf[3]}) > 32'sd34315)
                                    param_mode3_offset_q16 <= 32'sd34315;
                                else if ($signed({pkt_buf[0],pkt_buf[1],pkt_buf[2],pkt_buf[3]}) < -32'sd34315)
                                    param_mode3_offset_q16 <= -32'sd34315;
                                else param_mode3_offset_q16 <= {pkt_buf[0],pkt_buf[1],pkt_buf[2],pkt_buf[3]};
                            end else if (pkt_cmd == 8'h06) begin
                                if ($signed({pkt_buf[0],pkt_buf[1]}) > 16'sd50)
                                    param_mode1_trim_pulses <= 8'sd50;
                                else if ($signed({pkt_buf[0],pkt_buf[1]}) < -16'sd50)
                                    param_mode1_trim_pulses <= -8'sd50;
                                else
                                    param_mode1_trim_pulses <= pkt_buf[1];
                                cmd_mode1_trim_query_pulse <= 1'b1;
                            end
                        end
                        legacy_20_candidate <= 1'b0;
                        gap_timer_en        <= 1'b0;
                        pkt_state           <= PKT_IDLE;
                    end

                    default: pkt_state <= PKT_IDLE;
                endcase
            end
        end
    end

endmodule
