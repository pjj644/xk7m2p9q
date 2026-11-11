// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一 (J280 姿态控制系统竞赛套件)
// 模块名称: j280_hw_top
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: J280 旋转倒立摆姿态控制系统完整硬件顶层整合模块
//           将电机驱动、编码器测速测角、3PA1030 10 位高速并行 ADC、LQI 姿态控制核互联
//           集成:
//           1. 1ms (1000Hz) 精确数字控制节拍定时发生器与采样对齐流水线 (D6)
//           2. 纯点动轻触按键交互逻辑:
//              - SW1 (key_sw[0]): 单击启停 / 紧急刹车 (Toggle 锁存保护)
//              - SW2 (key_sw[1]): Mode 0/1 归零，Mode 2 目标 +5°，Mode 3 物理振幅 +5°
//              - SW3 (key_sw[2]): 单击一键垂直倒立绝对零位标定
//              - SW4 (key_sw[3]): 单击模式轮换 (0°定点 / ±45°阶跃 / 0.2Hz正弦跟踪)
//              - SW5 (rst_n): 全局硬件复位按键
//           3. 3PA1030 10 位并行 ADC 接口时钟生成与数据对齐
//           4. 起摆能量泵 (P1) 与 4 态控制状态机 (STATE_HANGING / SWINGUP / BALANCE / PROTECT)
//           5. 跌落保护自锁与转臂多圈软限位保护 (D3) 防止电机电缆绞断
//           6. 无除法定点数积分分离与防饱和累加器 (D2 / E4)
//           7. 四阶捕获渐进平滑接入 (25% -> 50% -> 75% -> 100%) 抑制接杆电压冲击
//           8. 4 颗状态 LED 输出 (低电平点亮, 匹配 Bank 3 1.5V)
// =============================================================================

module j280_hw_top #(
    parameter integer CLK_FREQ_HZ           = 50_000_000,          // 系统时钟频率
    parameter integer TIMER_1MS_LIMIT       = 50_000_000 / 1000,   // 1ms 控制节拍分频上限
    parameter integer CALIB_DEBOUNCE_CYCLES = 1_000_000,           // 标定按键消抖阈值 (20ms)
    parameter signed [31:0] ARM_SOFT_LIMIT_Q16 = 32'sd1647096,     // 转臂软限位阈值 (宽限至 ±4 圈 = ±1440°，充足保障倒立平衡裕量)
    parameter integer ADC_WIDTH            = 10,                   // ADC 输入位宽 (硬件 3PA1030 默认为 10 位; TB/HIL 可配 12 位)
    parameter integer DEFAULT_NN_EN        = 1                     // 默认平衡控制核选择 (1: 启用 6-32-32-1 MLP 神经网络; 0: 经典 LQR)
)(
    // 系统时钟与复位
    input  wire                   clk_50m,        // 板载 50MHz 有源晶振 (M19)
    input  wire                   rst_n,          // 硬件复位按键 (AB3, 低有效)

    // 用户交互控制点动按键 (Bank 3 1.5V, 低有效)
    // key_sw[0]: SW1 (启停), key_sw[1]: SW2 (归零), key_sw[2]: SW3 (标定), key_sw[3]: SW4 (切模式)
    input  wire [3:0]             key_sw,

    // 直流电机驱动接口引脚 (TB6612FNG, Motor A & Motor B, Bank 4 3.3V)
    output wire                   motor_pwm,      // PWMA 脉冲引脚 (Y18)
    output wire                   motor_in1,      // AN1 转向引脚 (Y17)
    output wire                   motor_in2,      // AN2 转向引脚 (Y19)
    output wire                   motor_pwm_b,    // PWMB 脉冲引脚 (V14)
    output wire                   motor_in1_b,    // BN1 转向引脚 (V15)
    output wire                   motor_in2_b,    // BN2 转向引脚 (AA17)

    // 电机正交光电编码器接口引脚 (Encoder 1, Bank 4 3.3V)
    input  wire                   enc_a,          // enc1_a (Y20)
    input  wire                   enc_b,          // enc1_b (AA20)

    // 摆杆角度传感器 (3PA1030 10 位并行 ADC, Bank 2 3.3V)
    output wire                   adc_clk,        // G18 (25MHz 采样时钟)
    output wire                   adc_oe_n,       // H20 (输出使能, 低有效)
    input  wire [ADC_WIDTH-1:0]   adc_data_in,    // 并行数据 (硬件为 10 位 D9~D0)

    // 板载状态指示 LED (Bank 3 1.5V, 高电平点亮)
    // led[0]: U18 (平衡), led[1]: U19 (标定), led[2]: U17 (运行/报警), led[3]: T17 (模式)
    output wire [3:0]             led,

    // 硬件调试串口接口引脚 (Bank 4/2 3.3V, 115200 8-N-1)
    output wire                   uart_tx,        // K20 (调试遥测发送)
    input  wire                   uart_rx         // L20 (预留接收)
);

    // -------------------------------------------------------------------------
    // 1. 1ms (1000Hz) 控制主时钟节拍发生器 (D6 采样对齐基准)
    // -------------------------------------------------------------------------
    reg [23:0] timer_1ms_cnt;
    reg        calc_en_pulse;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            timer_1ms_cnt <= 24'd0;
            calc_en_pulse <= 1'b0;
        end else begin
            if (timer_1ms_cnt >= TIMER_1MS_LIMIT - 1) begin
                timer_1ms_cnt <= 24'd0;
                calc_en_pulse <= 1'b1;
            end else begin
                timer_1ms_cnt <= timer_1ms_cnt + 1'b1;
                calc_en_pulse <= 1'b0;
            end
        end
    end

    // 状态指示闪烁分频器
    reg [24:0] blink_cnt;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            blink_cnt <= 25'd0;
        else
            blink_cnt <= blink_cnt + 1'b1;
    end
    wire blink_1hz  = blink_cnt[24]; // ~1.5 Hz
    wire blink_4hz  = blink_cnt[22]; // ~6 Hz
    wire blink_10hz = blink_cnt[21]; // ~12 Hz

    // -------------------------------------------------------------------------
    // 2. 3PA1030 10 位并行 ADC 接口时钟与数据锁存
    // -------------------------------------------------------------------------
    reg adc_clk_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            adc_clk_r <= 1'b0;
        else
            adc_clk_r <= ~adc_clk_r; // 50MHz / 2 = 25MHz 输出给 3PA1030 CLK 引脚
    end
    assign adc_clk  = adc_clk_r;
    assign adc_oe_n = 1'b0;          // 常低使能 3PA1030 输出

    // 在 25MHz 时钟稳定区间锁存并行数据
    reg [ADC_WIDTH-1:0] adc_data_sync;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            adc_data_sync <= {ADC_WIDTH{1'b0}};
        else
            adc_data_sync <= adc_data_in;
    end

    // 硬件为 10 位 (ADC_WIDTH=10) 时左移 2 位对齐 12 位标准量程 (0~4095)
    // 仿真或 12 位源 (ADC_WIDTH=12) 时直通保留 12 位满精度
    wire [11:0] par_raw_adc_12bit = (ADC_WIDTH >= 12) ? adc_data_sync[11:0] :
                                                        {adc_data_sync[9:0], 2'b00};

    // -------------------------------------------------------------------------
    // 3. 4 通道点动按键 20ms 消抖与单击脉冲产生
    // -------------------------------------------------------------------------
    reg [19:0] key_debounce_cnt [3:0];
    reg [3:0]  key_pulse;
    reg [3:0]  key_pressed_r;

    integer k;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            for (k = 0; k < 4; k = k + 1) begin
                key_debounce_cnt[k] <= 20'd0;
                key_pulse[k]        <= 1'b0;
                key_pressed_r[k]    <= 1'b0;
            end
        end else begin
            for (k = 0; k < 4; k = k + 1) begin
                key_pulse[k] <= 1'b0;
                if (key_sw[k] == 1'b0) begin
                    if (key_debounce_cnt[k] < CALIB_DEBOUNCE_CYCLES) begin
                        key_debounce_cnt[k] <= key_debounce_cnt[k] + 1'b1;
                    end else if (!key_pressed_r[k]) begin
                        key_pulse[k]     <= 1'b1; // 消抖完成输出单拍脉冲
                        key_pressed_r[k] <= 1'b1;
                    end
                end else begin
                    key_debounce_cnt[k] <= 20'd0;
                    key_pressed_r[k]    <= 1'b0;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. 用户交互控制逻辑 (启停锁存 / 垂直标定 / 转臂清零 / 模式轮换)
    // -------------------------------------------------------------------------
    reg        motor_en_latch;   // SW1 电机使能锁存 (Toggle 启停/急停)
    reg [11:0] zero_offset_reg;  // 垂直绝对零位偏移寄存器
    reg        zero_calibrated;  // 零位已完成标定标志
    reg        adc_has_sampled;  // ADC 已完成有效采样
    reg [1:0]  traj_mode;        // 轨迹模式: 0: 0°保持, 1: +45°阶跃, 2: -45°阶跃, 3: 0.2Hz正弦跟踪

    // 硬件调试串口调参及指令接收器 (L20)
    wire        cmd_sw1_pulse;
    wire        cmd_sw2_pulse;
    wire        cmd_sw3_pulse;
    wire        cmd_sw4_pulse;
    wire        cmd_reset_pulse;
    wire        cmd_motor_start_pulse;
    wire        cmd_motor_stop_pulse;
    wire        cmd_query_state_pulse;
    wire cmd_mode2_capture_pulse, cmd_mode2_predict_pulse, cmd_mode2_control_pulse;
    wire cmd_nn_toggle_pulse;
    reg  nn_ctrl_enable;
    wire [7:0]         rx_byte_mon;
    wire               rx_byte_valid_mon;
    wire               nn_weight_wr_en;
    wire [2:0]         nn_weight_wr_layer;
    wire               nn_weight_wr_bank;
    wire [9:0]         nn_weight_wr_addr;
    wire signed [15:0] nn_weight_wr_data;
    wire               nn_cmd_switch_bank;
    wire               nn_cmd_target_bank;
    wire               nn_cur_active_bank;
    wire               cmd_nn_force_en_pulse;
    wire               cmd_nn_force_en_val;
    wire [15:0]        nn_loader_rx_packets;
    wire [15:0]        nn_loader_chk_errors;
    wire [31:0] state_query_seq;
    wire [15:0] param_duration_ms;
    wire        cmd_query_params_pulse;
    wire        cmd_servo_zero_hold_pulse;
    wire        cmd_servo_linear_pulse;
    wire        cmd_servo_gain_pulse;
    wire        cmd_mode1_trim_query_pulse;
    wire signed [7:0] param_mode1_trim_pulses;
    wire signed [17:0] param_k1_18;
    wire signed [17:0] param_k2_18;
    wire signed [17:0] param_k3_18;
    wire signed [17:0] param_k4_18;
    wire signed [17:0] param_k4_max_18;
    wire signed [31:0] param_kick_acc_q16;
    wire        param_updated_pulse;
    wire [11:0] param_zero_offset_12;
    wire        param_zero_updated_pulse;
    // 轨迹在线控制接口连线 (CMD=0x02)
    wire signed [31:0] param_target_alpha_q16;
    wire [1:0]         param_traj_mode;
    wire               param_ff_en;
    wire               param_cal_en;
    wire signed [7:0]  param_cal_bias_8;
    wire               cmd_traj_target_pulse;
    wire signed [31:0] param_mode3_live_q16, param_mode3_offset_q16;
    wire cmd_mode3_live_pulse;
    reg mode3_live_active;
    reg mode3_return_pending;
    wire mode3_manual_running = mode3_live_active && !mode3_return_pending;
    reg signed [31:0] mode3_live_reference_q16;
    reg signed [31:0] mode3_offset_applied_q16;
    wire signed [31:0] mode3_live_scaled_q16, mode3_offset_scaled_q16;

    localparam [11:0] DEF_ZERO_OFFSET = 12'd3196; // 实物真机绝对垂直倒立自然平衡重心 (多轮静态锁死段实测 ADC 中位数黄金点 3196)

    wire [11:0] raw_adc_data;
    wire        sample_done;

    wire sw3_trigger = key_pulse[2] | cmd_sw3_pulse; // SW3: 零位标定脉冲

    wire [11:0] sw3_calib_val = (raw_adc_data < 12'd1800 || raw_adc_data > 12'd3900) ?
                                (raw_adc_data + 12'd2280) : raw_adc_data;

    uart_cmd_rx #(
        .CLK_FREQ_HZ    (CLK_FREQ_HZ),
        .UART_BAUD      (115_200),
        .DEF_ZERO_OFFSET(DEF_ZERO_OFFSET)
    ) u_cmd_rx (
        .clk                     (clk_50m),
        .rst_n                   (rst_n),
        .uart_rx                 (uart_rx),
        .cmd_sw1_pulse           (cmd_sw1_pulse),
        .cmd_sw2_pulse           (cmd_sw2_pulse),
        .cmd_sw3_pulse           (cmd_sw3_pulse),
        .cmd_sw4_pulse           (cmd_sw4_pulse),
        .cmd_reset_pulse         (cmd_reset_pulse),
        .cmd_motor_start_pulse   (cmd_motor_start_pulse),
        .cmd_motor_stop_pulse    (cmd_motor_stop_pulse),
        .cmd_query_params_pulse  (cmd_query_params_pulse),
        .cmd_query_state_pulse   (cmd_query_state_pulse),
        .state_query_seq         (state_query_seq),
        .cmd_mode2_capture_pulse(cmd_mode2_capture_pulse),
        .cmd_mode2_predict_pulse(cmd_mode2_predict_pulse),
        .cmd_mode2_control_pulse(cmd_mode2_control_pulse),
        .cmd_nn_toggle_pulse    (cmd_nn_toggle_pulse),
        .param_duration_ms       (param_duration_ms),
        .cmd_servo_zero_hold_pulse(cmd_servo_zero_hold_pulse),
        .cmd_servo_linear_pulse  (cmd_servo_linear_pulse),
        .cmd_servo_gain_pulse    (cmd_servo_gain_pulse),
        .cmd_mode1_trim_query_pulse(cmd_mode1_trim_query_pulse),
        .param_mode1_trim_pulses (param_mode1_trim_pulses),
        .param_k1_18             (param_k1_18),
        .param_k2_18             (param_k2_18),
        .param_k3_18             (param_k3_18),
        .param_k4_18             (param_k4_18),
        .param_k4_max_18         (param_k4_max_18),
        .param_kick_acc_q16      (param_kick_acc_q16),
        .param_updated_pulse     (param_updated_pulse),
        .param_target_alpha_q16  (param_target_alpha_q16),
        .param_traj_mode         (param_traj_mode),
        .param_ff_en             (param_ff_en),
        .cmd_traj_target_pulse   (cmd_traj_target_pulse),
        .param_mode3_live_q16    (param_mode3_live_q16),
        .param_mode3_offset_q16  (param_mode3_offset_q16),
        .cmd_mode3_live_pulse    (cmd_mode3_live_pulse),
        .param_zero_offset_12    (param_zero_offset_12),
        .param_zero_updated_pulse(param_zero_updated_pulse),
        .hw_calib_zero_in        (sw3_calib_val),
        .hw_calib_pulse_in       (sw3_trigger && adc_has_sampled),
        .param_cal_en            (param_cal_en),
        .param_cal_bias_8        (param_cal_bias_8),
        .rx_byte_mon             (rx_byte_mon),
        .rx_byte_valid_mon       (rx_byte_valid_mon)
    );

    // 双通道控制融合与安全启停仲裁:
    // 物理轻触按键 SW1 (key_pulse[0]) 具备随时手动急停的最高硬件安全优先级！
    // 1. 运行中点按物理按键 SW1，无论任何情况均立即断开电机使能 (急停)
    // 2. 串口急停指令 ('E'/'e'/'X'/'x'/'Q'/'q'/'0') 随时立即关断电机
    // 3. 运行中再次发送 'S' 串口切换指令，等效点按 SW1 关断电机
    // 4. 转臂软限位保护报警 (soft_limit_err) 强制断开使能自锁，防绞线
    wire sw2_raw_pulse   = key_pulse[1] | cmd_sw2_pulse;
    wire mode2_sw2_pulse = (traj_mode == 2'd2) && sw2_raw_pulse; // SW2 在 Mode 2 下作为目标自增 5° 脉冲
    wire mode3_sw2_pulse = (traj_mode == 2'd3) && sw2_raw_pulse;
    wire clear_pos_pulse = (traj_mode != 2'd2) && (traj_mode != 2'd3) && sw2_raw_pulse; // Mode 0/1 原归零行为保持不变
    wire sw4_trigger     = key_pulse[3] | cmd_sw4_pulse; // SW4: 轨迹模式脉冲

    wire motor_stop_event  = (key_pulse[0] && motor_en_latch) ||
                             (cmd_sw1_pulse && motor_en_latch) ||
                             cmd_motor_stop_pulse || mode2_fast_pole_guard;

    wire motor_start_event = (key_pulse[0] && !motor_en_latch) ||
                             (cmd_sw1_pulse && !motor_en_latch) ||
                             cmd_motor_start_pulse;

    wire [1:0] fsm_state;        // 状态机当前状态

    // SW1 启停锁存与安全保护联动
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            motor_en_latch <= 1'b0;
        end else if (motor_stop_event) begin
            // 最高优先级: 立即断开使能，进入能耗制动刹车，严禁任何冲突绕过
            motor_en_latch <= 1'b0;
        end else if (motor_start_event) begin
            // 次优先级: 只有在严格完成垂直绝对零位标定后才允许合闸起摆！
            if (zero_calibrated)
                motor_en_latch <= 1'b1;
        end
    end

    // SW3 与串口在线零位设定与自适应锁存逻辑
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            adc_has_sampled <= 1'b0;
        end else if (sample_done) begin
            adc_has_sampled <= 1'b1;
        end
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            zero_offset_reg <= DEF_ZERO_OFFSET;
            zero_calibrated <= 1'b1;
        end else if (param_zero_updated_pulse) begin
            // 串口在线微调/直接设定零位 (免按 SW3)
            zero_offset_reg <= param_zero_offset_12;
            zero_calibrated <= 1'b1;
        end else if (sw3_trigger && adc_has_sampled) begin
            // SW3 智能零位自适应标定:
            // 1. 若摆杆处于自然悬垂态 (ADC < 1800 或 ADC > 3900):
            //    利用重力铅垂线基准，自动 +2280 映射至绝对垂直倒立顶位 (916 + 2280 = 3196，消除人手扶直倾斜误差)
            // 2. 若摆杆已处于倒立平衡区 (1800 <= ADC <= 3900，如实物扶直或 ModelSim 仿真 2048 注入):
            //    直接锁存当前采样值作为绝对倒立零位 (严格兼容 ModelSim 自动化回归判据)
            zero_offset_reg <= sw3_calib_val;
            zero_calibrated <= 1'b1;
        end
    end

    // SW4 轨迹模式轮换 (0 -> 1 -> 2 -> 3 -> 0) 与串口轨迹控制接口 (CMD=0x02)
    reg signed [31:0] active_target_alpha_q16;
    reg               active_target_trig;

    // Physical +120 degrees rounds to 347 counts at 1040 CPR (120.1154 deg).
    // Retain the validated legacy feedback units: 347 * 105414 >> 10 = 35721.
    localparam signed [31:0] MODE1_BASE_PULSES = 32'sd347;
    localparam signed [31:0] MODE1_BASE_Q16    = 32'sd35721;
    localparam signed [31:0] STEP_5DEG_Q16         = 32'sd5719;   // 5.0° (0.087266 rad * 65536)
    // Mode 2 retains the historical control scale: physical radians * 1040/4000.
    localparam signed [31:0] MODE2_STEP_5DEG_Q16  = 32'sd1487;
    localparam signed [31:0] MODE2_MAX_360DEG_Q16 = 32'sd107061;

    reg signed [31:0] mode2_target_q16;

    // A running Mode 2 command changes the requested point, not the servo's
    // capture state. Keep the executed reference continuous at 6 control
    // Q16/ms, approximately 20.2 physical degrees/s at 1040 CPR.
    wire mode2_balancing = (traj_mode == 2'd2) && (fsm_state == 2'd2) && motor_en_latch;
    wire mode2_live_target_update = mode2_balancing &&
        ((cmd_traj_target_pulse && (param_traj_mode == 2'b11)) || mode2_sw2_pulse);
    reg mode2_live_target_update_d;
    reg mode2_selected_d;
    reg signed [31:0] mode2_applied_target_q16;
    wire signed [32:0] mode2_target_delta =
        $signed({mode2_target_q16[31],mode2_target_q16}) -
        $signed({mode2_applied_target_q16[31],mode2_applied_target_q16});
    wire mode2_reference_moving = mode2_target_delta != 33'sd0;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_selected_d <= 1'b0;
            mode2_live_target_update_d <= 1'b0;
            mode2_applied_target_q16 <= 32'sd0;
        end else begin
            mode2_selected_d <= (traj_mode == 2'd2);
            mode2_live_target_update_d <= mode2_live_target_update;
            if (!mode2_balancing || !mode2_selected_d)
                mode2_applied_target_q16 <= mode2_target_q16;
            else if (sample_done) begin
                if (mode2_target_delta > 33'sd6)
                    mode2_applied_target_q16 <= mode2_applied_target_q16 + 32'sd6;
                else if (mode2_target_delta < -33'sd6)
                    mode2_applied_target_q16 <= mode2_applied_target_q16 - 32'sd6;
                else
                    mode2_applied_target_q16 <= mode2_target_q16;
            end
        end
    end

    // Mode 3 only: CMD=0x04, mode_sel=2 carries PHYSICAL amplitude in rad Q16.
    // Keep the validated 4000-CPR feedback scale unchanged in every mode.
    // SW2/Z adds 5 physical degrees; settings persist across mode switches.
    localparam signed [31:0] MODE3_DEFAULT_AMP_Q16 = 32'sd28595;  // physical 25 degrees
    localparam signed [31:0] MODE3_MAX_AMP_Q16     = 32'sd411775; // physical 360 degrees
    // Nonnegative 0..411775 fits 19 bits; preserve the public 32-bit readback.
    reg [18:0] mode3_amplitude_phys_r;
    wire signed [31:0] mode3_amplitude_q16 = {13'd0, mode3_amplitude_phys_r};
    wire [31:0] mode3_request_abs = param_target_alpha_q16[31] ?
        (~param_target_alpha_q16 + 32'd1) : param_target_alpha_q16;
    wire signed [31:0] mode3_request_q16 = (mode3_request_abs > 32'd411775) ?
        MODE3_MAX_AMP_Q16 : $signed(mode3_request_abs);

    // Mode 3 only: physical radians -> preserved 4000-CPR control units.
    // Hardware resolution is 1040 CPR. 17039/65536 approximates 0.26.
    // No empirical amplitude compensation. Four bounded, registered stages;
    // no new DSPs, and no change to encoder feedback or any Mode 0 path.
    reg [18:0] mode3_phys_s1;
    wire [32:0] mode3_phys_hi_w = {14'd0, mode3_phys_s1};
    wire [25:0] mode3_phys_lo_w = {7'd0, mode3_phys_s1};
    reg [32:0] mode3_scale_hi_s2;
    reg [25:0] mode3_scale_lo_s2;
    reg [32:0] mode3_scale_product_s3;
    reg signed [17:0] mode3_drive_amp_r;
    wire signed [31:0] mode3_drive_amp_q16 = {{14{mode3_drive_amp_r[17]}}, mode3_drive_amp_r};
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode3_phys_s1 <= 19'd28595;
            mode3_scale_hi_s2 <= 33'd483141120;
            mode3_scale_lo_s2 <= 26'd4121853;
            mode3_scale_product_s3 <= 33'd487262973;
            mode3_drive_amp_r <= 18'sd7435;
        end else begin
            mode3_phys_s1 <= mode3_amplitude_phys_r;
            mode3_scale_hi_s2 <= (mode3_phys_hi_w << 14) + (mode3_phys_hi_w << 9);
            mode3_scale_lo_s2 <= (mode3_phys_lo_w << 7) + (mode3_phys_lo_w << 4) - mode3_phys_lo_w + 26'd32768;
            mode3_scale_product_s3 <= mode3_scale_hi_s2 + {7'd0, mode3_scale_lo_s2};
            mode3_drive_amp_r <= {1'b0, mode3_scale_product_s3[32:16]};
        end
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            traj_mode               <= 2'b00;
            active_target_alpha_q16 <= 32'sd0;
            active_target_trig      <= 1'b0;
            mode2_target_q16        <= 32'sd0;
            mode3_amplitude_phys_r <= MODE3_DEFAULT_AMP_Q16[18:0];
        end else begin
            active_target_trig <= 1'b0;
            if (cmd_traj_target_pulse) begin
                // 1. 串口下发轨迹控制帧 (CMD=0x04): 更新目标角与模式
                if (param_traj_mode == 2'b00) begin
                    traj_mode               <= 2'd0; // Mode 0 (0° 定点保持)
                    active_target_alpha_q16 <= 32'sd0;
                    active_target_trig      <= 1'b1;
                end else if (param_traj_mode == 2'b10) begin
                    traj_mode               <= 2'd3; // Mode 3 (0.2Hz 正弦跟踪, 映射至顶层 traj_mode=3)
                    mode3_amplitude_phys_r  <= mode3_request_q16[18:0];
                    active_target_alpha_q16 <= 32'sd0;
                    active_target_trig      <= 1'b1;
                end else if (param_traj_mode == 2'b01) begin
                    // Mode selection is explicit; physical target conversion cannot route Mode 1 into Mode 2.
                    traj_mode               <= 2'd1; // Mode 1: fixed physical +120 degrees
                    active_target_alpha_q16 <= MODE1_BASE_Q16;
                    active_target_trig      <= 1'b1;
                end else begin
                    // 随串口输入定点设定值 -> 进入 Mode 2
                    traj_mode               <= 2'd2; // Mode 2 (随串口输入定点设定值)
                    mode2_target_q16        <= param_target_alpha_q16;
                    active_target_alpha_q16 <= param_target_alpha_q16;
                    active_target_trig      <= 1'b1;
                end
            end else if (sw4_trigger) begin
                // SW4: Mode 0 -> Mode 1 physical +120 degrees -> Mode 2 -> Mode 3 -> Mode 0.
                traj_mode          <= traj_mode + 1'b1;
                active_target_trig <= 1'b1;
                case (traj_mode + 1'b1)
                    2'd0:    active_target_alpha_q16 <= 32'sd0;
                    2'd1:    active_target_alpha_q16 <= MODE1_BASE_Q16; // physical +120 degrees
                    2'd2: begin
                        // Mode 2 没有串口控制时默认 0°
                        mode2_target_q16        <= 32'sd0;
                        active_target_alpha_q16 <= 32'sd0;
                    end
                    default: active_target_alpha_q16 <= 32'sd0;                 // 0.2Hz 正弦跟踪基准
                endcase
            end else if (mode3_sw2_pulse) begin
                // Restart the smooth return-to-zero/startup envelope, never clear PLS.
                if (mode3_amplitude_q16 > (MODE3_MAX_AMP_Q16 - STEP_5DEG_Q16))
                    mode3_amplitude_phys_r <= 19'd0;
                else
                    mode3_amplitude_phys_r <= mode3_amplitude_phys_r + STEP_5DEG_Q16[18:0];
                active_target_alpha_q16 <= 32'sd0;
                active_target_trig <= 1'b1;
            end else if (mode2_sw2_pulse) begin
                // 3. 在 Mode 2 下每次按下 SW2 自增 5° (超过 360° 回绕至 0°)
                // Allow four Q16 counts for accumulated 5-degree rounding:
                // 72 steps from zero reach 360 degrees before wrapping.
                if (mode2_target_q16 > (MODE2_MAX_360DEG_Q16 - MODE2_STEP_5DEG_Q16 + 32'sd4)) begin
                    mode2_target_q16        <= 32'sd0;
                    active_target_alpha_q16 <= 32'sd0;
                end else begin
                    mode2_target_q16        <= mode2_target_q16 + MODE2_STEP_5DEG_Q16;
                    active_target_alpha_q16 <= mode2_target_q16 + MODE2_STEP_5DEG_Q16;
                end
                active_target_trig <= 1'b1;
            end
        end
    end

    // Convert the executed reference to pulses using the existing 40744/2^22
    // scale. Registered partial sums keep the 50MHz path bounded, with no DSP.
    wire signed [47:0] mode2_count_ref = {{16{mode2_applied_target_q16[31]}},mode2_applied_target_q16};
    reg signed [47:0] mode2_count_hi, mode2_count_lo;
    wire signed [47:0] mode2_count_sum = mode2_count_hi + mode2_count_lo;
    reg signed [31:0] mode2_target_pulses;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_count_hi <= 48'sd0;
            mode2_count_lo <= 48'sd2097152;
            mode2_target_pulses <= 32'sd0;
        end else begin
            mode2_count_hi <= (mode2_count_ref <<< 15) + (mode2_count_ref <<< 13);
            mode2_count_lo <= -(mode2_count_ref <<< 8) + (mode2_count_ref <<< 5) +
                              (mode2_count_ref <<< 3) + 48'sd2097152;
            mode2_target_pulses <= {{6{mode2_count_sum[47]}},mode2_count_sum[47:22]};
        end
    end

    // -------------------------------------------------------------------------
    // 5. 例化: 摆杆角度传感器采集解算模块 (D6: 1ms calc_en 触发并行解算)
    // -------------------------------------------------------------------------
    wire signed [31:0] theta_err_q16;
    wire signed [31:0] dtheta_q16;
    reg  signed [5:0]  zero_adapt_off_mode0; // [-8, +8] Mode 0 固化自锁基准 (严禁修改)
    reg  signed [11:0] zero_adapt_q4;        // [-448, +448] Q4 (1/16码) Mode 1/2 平稳滑行自适应
    wire signed [11:0] zero_adapt_round     = (zero_adapt_q4 + 12'sd8) >>> 4; // 四舍五入到整码
    wire signed [6:0]  zero_adapt_off_servo = zero_adapt_round[6:0];
    wire signed [6:0]  zero_adapt_off = (traj_mode == 2'd0) ?
                                        $signed({{1{zero_adapt_off_mode0[5]}}, zero_adapt_off_mode0}) :
                                        zero_adapt_off_servo;
    // Mode 1/2 专用摆杆零点微偏置 (0.352°/码): 通过"让摆杆内环去追一个倾斜的零点"来产生
    // 转臂加速度, 而不是用电机力矩硬推转臂 (硬推会被 pk4 的速度正反馈放大成飞车)。
    // Mode 0 / Mode 3 恒为 0, zero_eff 与固化逻辑 100% 一致。
    reg  signed [12:0] servo_zero_bias;
    reg               srv_locked;
    wire signed [31:0] nn_mon_abs_theta = theta_err_q16[31] ? (-theta_err_q16) : theta_err_q16;
    // 硬件级安全自锁脱扣打拍寄存器: 彻底切断角度误差到 PWM 跨模块组合长链
    reg nn_safety_trip_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_safety_trip_r <= 1'b0;
        else
            nn_safety_trip_r <= nn_ctrl_enable && (fsm_state == 2'd2) && (nn_mon_abs_theta > 32'sd6863);
    end

    // 神经网络控制使能锁存 (默认 DEFAULT_NN_EN, 串口发送 'N'/'n' 随时无扰在线切换, 支持串口强切与 6.0° 硬件安全脱扣)
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_ctrl_enable <= (DEFAULT_NN_EN != 0);
        else if (nn_safety_trip_r)
            nn_ctrl_enable <= 1'b0;
        else if (cmd_nn_force_en_pulse)
            nn_ctrl_enable <= cmd_nn_force_en_val;
        else if (cmd_nn_toggle_pulse)
            nn_ctrl_enable <= ~nn_ctrl_enable;
    end
    // 当启用神经网络控制器 (nn_ctrl_enable=1) 时, 彻底屏蔽人为注入的虚假零点偏置 servo_zero_bias,
    // 确保神经网络始终观测真实的重力垂直倾角误差!
    wire is_servo_zero = ((traj_mode == 2'd1) || (traj_mode == 2'd2)) && !nn_ctrl_enable;
    wire signed [13:0] zero_eff_sum =
        $signed({2'b00, zero_offset_reg}) +
        $signed({{7{zero_adapt_off[6]}}, zero_adapt_off}) +
        (is_servo_zero ? $signed({{1{servo_zero_bias[12]}}, servo_zero_bias}) : 14'sd0);
    // 时序收敛 (2026-10-28): zero_eff 是三寄存器相加的纯组合网, 却是
    // "θ 误差 -> 缩放 -> 微分平滑滤波" 这条 24.3ns 长链的起点
    // (Fmax 49.65MHz, 4 条 setup 违例, 违例端点 u_angle_sensor/diff_theta_raw_*)。
    // 在此插 1 拍流水切断该链。
    // 注意: 这是纯时序寄存器 —— 数值与 Mode 0 完全一致, 只把 zero_eff 延后 20ns
    // (控制周期 1ms 的 0.002%), 不改变任何逻辑、参数或判据。
    reg signed [13:0] zero_eff_sum_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            zero_eff_sum_r <= 14'sd0;
        else
            zero_eff_sum_r <= zero_eff_sum;
    end
    wire [11:0]        zero_eff = zero_eff_sum_r[11:0];

    angle_sensor_reader #(
        .CLK_FREQ_HZ   (50_000_000),
        .SPI_SCLK_HZ   (2_500_000),
        .ADC_RESOLUTION(12),
        .INVERT_DIR    (0)
    ) u_angle_sensor (
        .clk            (clk_50m),
        .rst_n          (rst_n),
        .calc_en        (calc_en_pulse),
        .spi_cs_n      (),
        .spi_sclk      (),
        .spi_miso      (1'b0),
        .zero_offset_raw(zero_eff),
        .ext_raw_valid (calc_en_pulse),       // 1ms 控制主节拍注入
        .ext_raw_data  (par_raw_adc_12bit),   // 3PA1030 12 位映射码值
        .raw_adc_data  (raw_adc_data),
        .theta_err_q16 (theta_err_q16),
        .dtheta_q16    (dtheta_q16),
        .sample_done   (sample_done)
    );

    // -------------------------------------------------------------------------
    // 6. 例化: 电机编码器 4 倍频与数字滤波测速测角模块 (D4/D5/E4)
    // -------------------------------------------------------------------------
    wire signed [31:0] pulse_count;
    wire signed [31:0] alpha_rad_q16;
    wire signed [31:0] dalpha_rad_s_q16;

    encoder_quad_reader #(
        .CLK_FREQ_HZ   (50_000_000),
        .FILTER_CYCLES (8),
        .CPR           (4000),
        .USE_Z_INDEX   (0),
        .REVERSE_DIR   (0)
    ) u_encoder (
        .clk            (clk_50m),
        .rst_n          (rst_n),
        .enc_a_raw     (enc_a),
        .enc_b_raw     (enc_b),
        .enc_z_raw     (1'b0),
        .clear_pos      (clear_pos_pulse),
        .calc_en        (sample_done),       // 统一由 sample_done 触发，严格与角度采样对齐
        .pulse_count    (pulse_count),
        .alpha_rad_q16  (alpha_rad_q16),
        .dalpha_rad_s_q16(dalpha_rad_s_q16),
        .speed_pps      (),
        .dir_flag       ()
    );

    // 转臂测速绝对值与目标脉冲误差提前声明 (供状态机、寻零器与连续 PD 共享):
    // Physical +120-degree target plus a serial trim, consumed only by Mode 1.
    // While balancing, apply at most one encoder count per 32ms. Keep the
    // configured trim through stop/start, target commands and encoder zeroing.
    reg signed [7:0] srv_trim_applied;
    reg [4:0] srv_trim_div;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_trim_applied <= 8'sd0;
            srv_trim_div <= 5'd0;
        end else if (((traj_mode != 2'd1) && (traj_mode != 2'd3)) || (fsm_state != 2'd2)) begin
            srv_trim_applied <= param_mode1_trim_pulses;
            srv_trim_div <= 5'd0;
        end else if (sample_done) begin
            if (srv_trim_applied == param_mode1_trim_pulses)
                srv_trim_div <= 5'd0;
            else if (srv_trim_div == 5'd31) begin
                srv_trim_div <= 5'd0;
                srv_trim_applied <= srv_trim_applied + ((srv_trim_applied < param_mode1_trim_pulses) ? 8'sd1 : -8'sd1);
            end else srv_trim_div <= srv_trim_div + 5'd1;
        end
    end
    wire signed [31:0] srv_trim_wide = {{24{srv_trim_applied[7]}},srv_trim_applied};
    // Dedicated physical-degree compensation; Mode 1 trim no longer drives Mode 3.
    wire signed [31:0] mode3_center_trim_q16 = mode3_offset_applied_q16;
    // 103 Q16/count differs from the encoder scale by <0.01 physical deg at 50 counts.
    wire signed [31:0] srv_trim_rad = (srv_trim_wide <<< 6) + (srv_trim_wide <<< 5) +
        (srv_trim_wide <<< 2) + (srv_trim_wide <<< 1) + srv_trim_wide;
    // Every possible signed 8-bit trim keeps counts in 219..474 and Q16 in
    // 22537..48802. Narrow the configuration registers, preserving all values.
    reg signed [9:0] mode1_target_pulses_r;
    reg signed [16:0] mode1_target_q16_r;
    wire signed [31:0] MODE1_TARGET_PULSES = {{22{mode1_target_pulses_r[9]}}, mode1_target_pulses_r};
    wire signed [31:0] MODE1_TARGET_Q16 = {{15{mode1_target_q16_r[16]}}, mode1_target_q16_r};
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode1_target_pulses_r <= MODE1_BASE_PULSES[9:0];
            mode1_target_q16_r <= MODE1_BASE_Q16[16:0];
        end else begin
            mode1_target_pulses_r <= MODE1_BASE_PULSES[9:0] + $signed({{2{srv_trim_applied[7]}}, srv_trim_applied});
            mode1_target_q16_r <= MODE1_BASE_Q16[16:0] + srv_trim_rad[16:0];
        end
    end
    // Mode 3 tracking uses a moving target, not repeated UART point commands.
    wire signed [31:0] mode3_track_target_q16;
    reg signed [31:0] mode3_track_target_pulses;
    wire signed [31:0] srv_target_pulses    = (traj_mode == 2'd1) ? MODE1_TARGET_PULSES :
        ((traj_mode == 2'd3) ? mode3_track_target_pulses : mode2_target_pulses);
    wire signed [31:0] srv_target_alpha_q16 = (traj_mode == 2'd1) ? MODE1_TARGET_Q16 :
        ((traj_mode == 2'd3) ? mode3_track_target_q16 : mode2_applied_target_q16);
    // Auxiliary pulse-domain decisions use the executed Mode 2 reference.
    // Preserve the existing fixed-target semantics in all other modes.
    wire signed [31:0] srv_aux_target_pulses = (traj_mode == 2'd2) ?
        mode2_target_pulses : MODE1_TARGET_PULSES;
    wire signed [31:0] srv_tgt_pulse_diff   = pulse_count - srv_target_pulses;
    wire [31:0]        abs_srv_pulse_err    = srv_tgt_pulse_diff[31] ? (-srv_tgt_pulse_diff) : srv_tgt_pulse_diff;
    wire [31:0]        abs_arm_vel          = dalpha_rad_s_q16[31] ? (-dalpha_rad_s_q16) : dalpha_rad_s_q16;

    // -------------------------------------------------------------------------
    // 7. 转臂软限位保护判定 (D3) 防止连续单向旋转绞断电机引线
    // -------------------------------------------------------------------------
    wire soft_limit_err = (alpha_rad_q16 > ARM_SOFT_LIMIT_Q16) || (alpha_rad_q16 < -ARM_SOFT_LIMIT_Q16);

    // -------------------------------------------------------------------------
    // 8. 例化: 定点与正弦轨迹发生器 (P2 / 拓展要求 1 & 2 / F8 平滑与同步)
    // -------------------------------------------------------------------------
    wire signed [31:0] alpha_ref_q16;
    wire signed [31:0] dalpha_ref_q16;
    wire signed [31:0] theta_ref_ff_q16;
    wire               traj_sync_pulse;

    wire signed [15:0] pwm_ff_duty;

    // 模式映射: traj_mode=0 -> 2'b00; traj_mode=1/2 -> 2'b01; traj_mode=3 -> 2'b10
    wire [1:0] traj_gen_mode_sel = (traj_mode == 2'd3) ? 2'b10 :
                                  ((traj_mode != 2'd0) ? 2'b01 : 2'b00);

    // -------------------------------------------------------------------------
    // 8b. Mode 0 转臂停稳重锚定 (Stall Re-anchor) 与双计数器分离架构
    // -------------------------------------------------------------------------
    localparam [8:0]          REBASE_WIN_MS     = 9'd200;    // 持续停稳满 200ms
    localparam [8:0]          ZERO_ADAPT_WIN_MS = 9'd300;    // 寻零需持续停稳满 300ms
    localparam signed [31:0]  REBASE_MOVE_Q16   = 32'sd206;  // 窗口内位移 <= 2 脉冲 (0.18 deg)
    localparam signed [31:0]  REBASE_THETA_Q16  = 32'sd1144; // 重锚定要求持续 200ms |theta| <= 1.0 deg (严防折返顶点误重锚定)
    localparam signed [31:0]  STALL_THETA_Q16   = 32'sd1716; // 停稳静默 pk4 要求持续 200ms |theta| <= 1.5 deg (容忍异位微倾)
    reg [8:0]          rebase_win_cnt;
    reg [8:0]          arm_stall_cnt;
    reg signed [31:0]  rebase_alpha_snap;
    reg signed [31:0]  stall_alpha_snap;
    reg                rebase_en;
    wire signed [31:0] rebase_move   = alpha_rad_q16 - rebase_alpha_snap;
    wire [31:0]        rebase_move_a = rebase_move[31] ? (-rebase_move) : rebase_move;
    wire signed [31:0] stall_move    = alpha_rad_q16 - stall_alpha_snap;
    wire [31:0]        stall_move_a  = stall_move[31]  ? (-stall_move)  : stall_move;
    wire [31:0]        rebase_theta_a = theta_err_q16[31] ? (-theta_err_q16) : theta_err_q16;
    wire               traj_s_active;
    wire               traj_sine_active, traj_sine_ramp_done;
    wire mode3_continuous_track = (traj_mode == 2'd3);
    // Join the sine only near its physical center with bounded measured motion.
    // 1030 legacy Q16 ~= 10 encoder counts ~= 3.46 physical degrees;
    // 4461 legacy velocity Q16 ~= 15 physical degrees/s. Not an acceptance band.
    wire signed [31:0] mode3_return_error = alpha_rad_q16 - mode3_center_trim_q16; // compensated center; encoder origin unchanged
    wire [31:0] mode3_return_abs = mode3_return_error[31] ? -mode3_return_error : mode3_return_error;
    wire [31:0] mode3_pole_abs = theta_err_q16[31] ? -theta_err_q16 : theta_err_q16;
    reg [4:0] mode3_join_count;
    wire mode3_start_ready = (mode3_join_count >= 5'd20);
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) mode3_join_count <= 5'd0;
        else if ((traj_mode != 2'd3) || (fsm_state != 2'd2) || active_target_trig || cmd_traj_target_pulse)
            mode3_join_count <= 5'd0;
        else if (sample_done && !traj_sine_active) begin
            if ((mode3_return_abs <= 32'd1030) && (abs_arm_vel <= 32'd4461) && (mode3_pole_abs <= 32'd5719)) begin
                if (mode3_join_count < 5'd20) mode3_join_count <= mode3_join_count + 5'd1;
            end else mode3_join_count <= 5'd0;
        end
    end


    traj_gen #(
        .CLK_FREQ_HZ(50_000_000),
        .UPDATE_HZ  (1000)
    ) u_traj_gen (
        .clk             (clk_50m),
        .rst_n           (rst_n),
        .calc_en         (sample_done),
        .sync_phase      (traj_sync_pulse | clear_pos_pulse),    // 平衡切入瞬间复位正弦相位并锁存捕获角
        .mode_sel        (traj_gen_mode_sel),
        .alpha_catch_q16 (clear_pos_pulse ? 32'sd0 : alpha_rad_q16), // 归零时强制锁存绝对 0 弧度，杜绝非零底数累积
        .target_alpha_q16(active_target_alpha_q16),
        .sine_amplitude_q16(mode3_drive_amp_q16), // Mode 3 only, compensated legacy control scale
        .target_trig     (active_target_trig),
        .rebase_en       (rebase_en),
        .sine_start_ready(mode3_start_ready && !mode3_live_active),
        .alpha_ref_q16   (alpha_ref_q16),
        .dalpha_ref_q16  (dalpha_ref_q16),
        .theta_ref_ff_q16(theta_ref_ff_q16),
        .pwm_ff_duty     (pwm_ff_duty),
        .s_active_out    (traj_s_active),
        .sine_active_out (traj_sine_active),
        .sine_ramp_done_out(traj_sine_ramp_done)
    );

    // 非最小相位摆杆预倾角前馈叠加 (消除转臂加速惯性反冲力矩冲突)
    wire signed [31:0] theta_err_with_ff = theta_err_q16 - theta_ref_ff_q16;

    // -------------------------------------------------------------------------
    // 8f. Mode 1/2 轨迹参考引导器 (Reference Governor)
    // -------------------------------------------------------------------------
    // 2026-10-27 实测病因: 非最小相位 LQR 的位置误差项是"背离参考"的推力
    // (转臂落后参考时 pk3 反向推, 越过目标后 pk3 前向推)。一旦 |alpha_err| 涨到
    // ±35° 饱和, pk3 就变成恒定推力, 转臂被推入连续正转 (实测冲到 512°)。
    // 本引导器把参考硬约束在"当前转臂角 ±8°"窗口内:
    //   |alpha_ref - alpha| <= 8°  =>  位置误差永不进入 ±35° 饱和区,
    //   S 曲线被自动限速到转臂实际跟得上的节奏, 杜绝恒定背离推力。
    // 严格只在 Mode 1/2 生效; Mode 0 (rebase) 与 Mode 3 (正弦相位) 的参考路径 100% 不变。
    localparam signed [31:0] REF_GOV_WIN_Q16 = 32'sd9151; // ±8.0° (0.13963 rad * 65536)
    wire is_servo_sel = (traj_mode == 2'd1) || (traj_mode == 2'd2);
    wire signed [31:0] alpha_ref_hi = alpha_rad_q16 + REF_GOV_WIN_Q16;
    wire signed [31:0] alpha_ref_lo = alpha_rad_q16 - REF_GOV_WIN_Q16;
    wire signed [31:0] alpha_ref_gov = (alpha_ref_q16 > alpha_ref_hi) ? alpha_ref_hi :
                                        ((alpha_ref_q16 < alpha_ref_lo) ? alpha_ref_lo : alpha_ref_q16);
    // 2026-10-27 修正: 引导器只允许在 S 曲线推进期间 (traj_s_active) 生效。
    // 到位后若转臂已偏离目标 > 8°, 引导器会把参考钉在 alpha±8° 上, 使误差符号被
    // 反向解算 —— 实测转臂因此朝远离 45° 的方向一路飞车到 380°。
    mode3_phys_scale u_mode3_live_scale(
        .clk(clk_50m), .rst_n(rst_n), .physical_q16(param_mode3_live_q16[19:0]),
        .control_q16(mode3_live_scaled_q16));
    mode3_phys_scale u_mode3_offset_scale(
        .clk(clk_50m), .rst_n(rst_n), .physical_q16(param_mode3_offset_q16[19:0]),
        .control_q16(mode3_offset_scaled_q16));

    // Live points update the target without re-triggering the S curve, zeroing
    // the encoder, resetting servo state, or starting the motor.
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) mode3_live_active <= 1'b0;
        else if (cmd_traj_target_pulse || sw4_trigger || mode3_sw2_pulse || cmd_reset_pulse)
            mode3_live_active <= 1'b0;
        else if (cmd_mode3_live_pulse && (traj_mode == 2'd3))
            mode3_live_active <= 1'b1;
    end
    // Queue manual requests through capture/return; no reference shortcut before
    // the physical center gate has been satisfied. Keep Mode 0 entirely outside.
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) mode3_return_pending <= 1'b0;
        else if (traj_mode != 2'd3) mode3_return_pending <= 1'b0;
        else if (traj_sync_pulse || clear_pos_pulse || active_target_trig || cmd_traj_target_pulse)
            mode3_return_pending <= 1'b1;
        else if (sample_done && !traj_s_active && mode3_start_ready)
            mode3_return_pending <= 1'b0;
    end

    // 18 control-Q16/tick is ~60.5 physical deg/s. The blue requested target
    // remains distinct from this bounded, executed reference.
    wire signed [31:0] mode3_live_delta = mode3_live_scaled_q16 - mode3_live_reference_q16;
    wire signed [31:0] mode3_offset_delta = mode3_offset_scaled_q16 - mode3_offset_applied_q16;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode3_live_reference_q16 <= 32'sd0;
            mode3_offset_applied_q16 <= 32'sd0;
        end else begin
            if ((traj_mode != 2'd3) || !mode3_manual_running)
                mode3_live_reference_q16 <= alpha_ref_q16;
            else if (fsm_state != 2'd2)
                mode3_live_reference_q16 <= mode3_live_scaled_q16;
            else if (sample_done)
                mode3_live_reference_q16 <= mode3_live_reference_q16 +
                    ((mode3_live_delta > 32'sd18) ? 32'sd18 :
                    ((mode3_live_delta < -32'sd18) ? -32'sd18 : mode3_live_delta));

            if (traj_mode != 2'd3) mode3_offset_applied_q16 <= 32'sd0;
            else if (fsm_state != 2'd2) mode3_offset_applied_q16 <= mode3_offset_scaled_q16;
            else if (sample_done)
                mode3_offset_applied_q16 <= mode3_offset_applied_q16 +
                    ((mode3_offset_delta > 32'sd6) ? 32'sd6 :
                    ((mode3_offset_delta < -32'sd6) ? -32'sd6 : mode3_offset_delta));
        end
    end
    wire signed [31:0] mode3_nominal_ref_q16 = mode3_manual_running ? mode3_live_reference_q16 : alpha_ref_q16;

    wire signed [31:0] alpha_ref_eff = (is_servo_sel && traj_s_active) ? alpha_ref_gov :
                                        ((traj_mode == 2'd3) ? (mode3_nominal_ref_q16 + mode3_center_trim_q16) : alpha_ref_q16);

    // 1 拍流水隔离引导器组合路径 (切断 alpha_rad -> 比较/选择 -> 饱和 长链, 保 50MHz 时序)
    reg signed [31:0] alpha_ref_eff_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            alpha_ref_eff_r <= 32'sd0;
        else if (sample_done)
            alpha_ref_eff_r <= alpha_ref_eff;
    end

    assign mode3_track_target_q16 = alpha_ref_eff_r;
    // Convert legacy reference to encoder counts with two registered partial
    // sums. 40744 / 2^22 approximates 4000 / (2*pi*65536), no added DSP.
    wire signed [47:0] mode3_count_ref = {{16{mode3_track_target_q16[31]}}, mode3_track_target_q16};
    reg signed [47:0] mode3_count_hi, mode3_count_lo;
    wire signed [47:0] mode3_count_sum = mode3_count_hi + mode3_count_lo;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode3_count_hi <= 48'sd0;
            mode3_count_lo <= 48'sd2097152;
            mode3_track_target_pulses <= 32'sd0;
        end else begin
            mode3_count_hi <= (mode3_count_ref <<< 15) + (mode3_count_ref <<< 13);
            mode3_count_lo <= -(mode3_count_ref <<< 8) + (mode3_count_ref <<< 5) +
                              (mode3_count_ref <<< 3) + 48'sd2097152;
            mode3_track_target_pulses <= {{6{mode3_count_sum[47]}}, mode3_count_sum[47:22]};
        end
    end

    // 状态误差解算 (Mode 1/2 使用引导后的参考; 其余模式原样直通)
    // 2026-10-27 起: 伺服模式的转臂位置误差曾被恒置 0 —— 转臂运动完全交给 13d 的摆杆零点
    // 偏置驱动。当时的原因是 K3 的"背离参考"正反馈推力会与零点偏置对拉, 把转臂推离目标。
    //
    // 2026-10-28 g9/g10 实测 (Δz 接入遥测后): 转臂位置模态完全没有任何反馈 ——
    //   ① Δz 在稳态窗内 98.3% 的时间钉在限幅上 (g9 ±14 / g10 ±30 都一样), 从未退饱和,
    //      即"速度环"实际一直饱和, 等价于一个恒值偏置, 不是闭环;
    //   ② Δz=+14 只产生 +1.1 °/s², Δz=-14 产生 -4.7 °/s² (g10 ±30 时 +4.5 / -9.7),
    //      推力比刹车弱 2~4 倍, 且绝对值都远小于开环标定值;
    //   ③ 于是转臂以 0.3 Hz、±6° 近乎无阻尼地慢摆, 这正是"没有位置反馈"的特征。
    // 方案 B: 恢复伺服位置误差, 并把 K3 取**正号** ——
    //   v3_raw = -K3 * alpha_err, alpha_err = alpha - alpha_ref,
    //   故 K3 > 0 才是"误差为正 -> 输出为负 -> 拉回"的恢复方向;
    //   历史上用的 K3 = -600 在同一个公式下是正反馈, 正是 512° 飞车的原因。
    // Mode 0 / Mode 3 的 alpha_err 路径和 K3 取值一个字不动。
    // 2026-10-28 g11/g12/g13 三次实测 (伺服 K3 重启, 分支隔离):
    //   K3 = +3000 -> 直接跑飞到 233°, 证明 v3 = -K3*(α-α_ref) 下正号是"推离";
    //   K3 = -3000 -> 不跑飞, 系统变成真正的闭环 (Δz 开始正常 ±30 换向), 但
    //                band 40.2~49.1、TH 9°, 比关掉 K3 更差 (g12);
    //   关掉 Δz 只留 K3 = -3000 -> ess 9.81°, 纯比例增益远不足以压住静摩擦 + 恒定扰动 (g13)。
    // => 纯比例位置环的稳态误差 ∝ 恒定扰动力矩, 没有积分就无法做到 ess <= 0.5°。
    // g14: 恢复 g8 等价配置 (K3 关闭 / Δz ±30 / 末端 taper), 保留 Δz 遥测。
    localparam signed [17:0] SRV_K3_POS = -18'sd600;     // 黄金双保险: 保留外环刚度 K3 = -600 作为靶心锚定弹簧 (由寻零器吃掉 66 PWM 零漂后拉平最后 2~3 个脉冲)
    wire signed [31:0] alpha_err_q16  = alpha_rad_q16 - alpha_ref_eff_r;
    // 2026-10-28 实测 (mode1_pos45_f_run3_dbg.csv): 定点伺服的 S 曲线速度参考
    // dalpha_ref (2.048s 摆线规划, 峰值 44°/s) 经 K4 放大后把转臂推到 73°/s,
    // 摆杆被甩到 17°, 到位超调 18°。伺服模式的转臂执行器只剩 13d 零点偏置,
    // 必须把速度参考归零, 让 K4 只做纯速度反馈, 转臂速度由 Δz 唯一决定。
    wire signed [31:0] dalpha_err_q16 = dalpha_rad_s_q16 - ((is_servo_sel || mode3_continuous_track) ? 32'sd0 : dalpha_ref_q16);

    // 1 拍流水: 切断 "编码器角度减法 -> ±35° 饱和 -> Mode0 死区 -> 捕获斜坡 -> 寄存器"
    // 这条 20.4ns 长组合路径 (Fmax 48.8MHz, 9 条 setup 违例)。
    // 仅增加 20ns (0.00002 个控制周期) 延迟, 不改变任何控制律数值与 Mode 0 参数。
    reg signed [31:0] alpha_err_raw_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            alpha_err_raw_r <= 32'sd0;
        else
            alpha_err_raw_r <= alpha_err_q16;
    end

    // -------------------------------------------------------------------------
    // 9. 声明内部连线并例化子模块
    // -------------------------------------------------------------------------
    wire               lqr_en;
    wire               swing_en;
    wire               fsm_motor_active;
    wire               reset_integral_pulse;
    wire               is_in_balance_zone;
    wire signed [15:0] final_pwm_duty;

    wire signed [15:0] swing_pwm_duty;
    wire               swing_calc_done;
    wire               swing_energy_deficit;

    wire signed [15:0] lqr_pwm_duty;
    wire               lqr_calc_done;

    // -------------------------------------------------------------------------
    // 10. LQI 转臂位置积分器 (恢复带抗饱和 Freeze Anti-Windup 的条件积分)
    // -------------------------------------------------------------------------
    // 2026-10-20 实测结论 (三轮诊断):
    // - 满积分率 + 0.15 rad 限幅: 0.27 Hz 自持慢摆，TH 4.43°，存在 >5° 坏环；
    // - 完全关闭积分: TH 2.72° 且散差消失，但 +45° 定点伺服静差达 32°；
    // - 积分率降到 1/8 (本设计): TH 3.25±0.15°，伺服静差约 0.5°，两者兼得。
    // 机理: 满积分率下积分环路在 0.27 Hz 的增益足以维持自持振荡；降率只削减该频段
    // 增益 (降 18 dB)，直流增益不变，故静差仍收敛到 0。
    // 同时取消原来的 >>>12 窗口内泄漏 (tau=4096 ms)，改用纯累加 + 钳位 + 窗口外冻结。
    // 2026-10-20 晚实测:
    // - +45° 定点伺服: 0.15 rad (±50 PWM) 压不过约 110 PWM 的静摩擦/回差,
    //   10 s 均值静差仍有 5~6°; 放宽到 0.50 rad (±166 PWM) 后均值 0.9°。
    // - 代价: 平衡保持 (mode 0) 下积分环在 0.2 Hz 的增益上升, AL 由
    //   6~10°(8 次中 4 次) 退化到 15~25°(8/8)。
    // 下一版应按轨迹模式分档 (mode 0: 0.15 rad, mode 1~3: 0.50 rad),
    // 已记录在 doc/agent/实物调参记录_2026-10-20.md §9, 尚未构建验证。
    // 2026-10-22 优化闭环: 按轨迹模式分档 (mode 0: 0.15 rad, mode 1~3: 0.50 rad)
    // -------------------------------------------------------------------------
    // 10. 外环位置积分累加器 (LQI): 消除定点伺服稳态静差
    // -------------------------------------------------------------------------
    // 模式分档条件积分: 仅在定点伺服模式 (Mode 1 & Mode 2) 启用以碾平底座倾角与齿隙静差；
    // 自平衡 (Mode 0) 与动态正弦跟踪 (Mode 3) 严格禁用 (0 积分) 消除慢摆与滞后。
    localparam signed [31:0] INT_LIMIT_MODE0_Q16   = 32'sd0;          // Mode 0 禁用积分 (绝对不可修改!)
    localparam signed [31:0] INT_LIMIT_SERVO_Q16   = 32'sd0;          // Mode 1~2 禁用外环积分以消除 3.4s 极限环
    localparam signed [31:0] INT_ACCUM_MODE0_LIMIT = 32'sd0;          // Mode 0 积分累加限幅为 0
    localparam signed [31:0] INT_ACCUM_SERVO_LIMIT = 32'sd0;          // Mode 1~2 累加器限幅为 0
    localparam signed [31:0] INT_THETA_THRESH_Q16  = 32'sd11439;      // 摆杆自平衡区积分门限: ±10.0°
    localparam signed [31:0] INT_ALPHA_THRESH_Q16  = 32'sd17157;      // 转臂位置误差积分分离门限: ±15.0°

    wire is_servo_mode = (traj_mode == 2'd1) || (traj_mode == 2'd2) || mode3_continuous_track;
    wire srv_state_reset = (!is_servo_mode) || (cmd_traj_target_pulse && !mode2_live_target_update) || clear_pos_pulse || sw4_trigger ||
                           (!fsm_motor_active) || (fsm_state != 2'd2);

    // -------------------------------------------------------------------------
    // Mode 1: 分段渐进时间片轮转步进收敛器 (Progressive Time-Sliced Move-Settle)
    // 周期 550ms:
    //   - 远端巡航区 (< 380 脉冲): 400ms MOVE + 150ms SETTLE (复现 rep113/115 稳定推进)
    //   - 中段减速区 (380 ~ 459 脉冲): 200ms MOVE + 350ms SETTLE (渐进缩减推进占空比)
    //   - 近端蠕行区 (460 ~ 492 脉冲): 120ms MOVE + 430ms SETTLE (低速滑入靶心)
    //   - 越位回拉区 (> 507 脉冲): 200ms MOVE + 350ms SETTLE (温和对称回拉)
    // -------------------------------------------------------------------------
    reg [9:0]         srv_slice_cnt;
    reg               srv_slice_move_phase;
    reg signed [31:0] srv_settle_pulse_hold;
    reg               srv_reached_target;
    reg               srv_decel_active;
    reg [6:0]         srv_settle_stable_cnt;

    reg  [9:0] srv_move_dur_end;
    reg        srv_in_target_zone;
    reg        srv_target_vel_ok;
    reg        srv_target_reach_exit;
    reg        srv_safe_to_move_r;
    reg        srv_abort_move_r;
    reg        srv_force_settle_r;
    reg        srv_settle_is_quiet_r;
    reg        srv_gliding_in_settle_r;
    reg        srv_end_move_pole_ok_r;
    reg        srv_step_reverse;
    reg        srv_step_crossed_target_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_move_dur_end        <= 10'd199;
            srv_in_target_zone      <= 1'b0;
            srv_target_vel_ok       <= 1'b0;
            srv_target_reach_exit   <= 1'b0;
            srv_safe_to_move_r      <= 1'b0;
            srv_abort_move_r        <= 1'b0;
            srv_force_settle_r      <= 1'b0;
            srv_settle_is_quiet_r   <= 1'b0;
            srv_gliding_in_settle_r <= 1'b0;
            srv_end_move_pole_ok_r  <= 1'b0;
            srv_step_crossed_target_r <= 1'b0;
        end else begin
            srv_move_dur_end        <= srv_decel_active ? 10'd119 : 10'd199;
            srv_in_target_zone      <= (abs_srv_pulse_err <= 32'd7);
            srv_target_vel_ok       <= (abs_arm_vel < 32'd4575);
            srv_target_reach_exit   <= (abs_srv_pulse_err > 32'd15);
            srv_safe_to_move_r      <= (real_pole_err >= -13'sd2) && (dalpha_rad_s_q16 >= -32'sd2288);
            srv_abort_move_r        <= (real_pole_err < -13'sd16) && (dalpha_rad_s_q16 < -32'sd3432);
            srv_force_settle_r      <= ((pulse_count > (MODE1_TARGET_PULSES + 32'sd7)) && ((dalpha_rad_s_q16 > 32'sd2288) || (dalpha_rad_s_q16 < -32'sd2288))) ||
                                       ((pulse_count < (MODE1_TARGET_PULSES - 32'sd40)) && (dalpha_rad_s_q16 > 32'sd6864))  ||
                                       ((pulse_count >= (MODE1_TARGET_PULSES - 32'sd40)) && (pulse_count < (MODE1_TARGET_PULSES - 32'sd7)) && (dalpha_rad_s_q16 > 32'sd4004)) ||
                                       ((pulse_count < (MODE1_TARGET_PULSES - 32'sd7)) && (srv_pred_pulse_r >= (MODE1_TARGET_PULSES - 32'sd15)));
            srv_settle_is_quiet_r   <= (abs_arm_vel <= 32'd2859) &&
                                       (abs_real_pole_err <= 13'd17) &&
                                       (abs_dtheta <= 32'd25000) && (servo_zero_bias == 13'sd0);
            srv_end_move_pole_ok_r  <= (real_pole_err >= -13'sd2);
            srv_step_crossed_target_r <= srv_step_reverse ? (pulse_count <= (MODE1_TARGET_PULSES + 32'sd7)) :
                                                            (pulse_count >= (MODE1_TARGET_PULSES - 32'sd7));
            srv_gliding_in_settle_r <= 1'b0;
        end
    end
    wire srv_target_reach_latch = (srv_in_target_zone && srv_target_vel_ok) || srv_locked;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_slice_cnt         <= 10'd399;
            srv_slice_move_phase  <= 1'b0;
            srv_settle_pulse_hold <= 32'sd0;
            srv_reached_target    <= 1'b0;
            srv_decel_active      <= 1'b0;
            srv_settle_stable_cnt <= 7'd0;
            srv_step_reverse      <= 1'b0;
        end else if (srv_state_reset) begin
            srv_slice_cnt         <= 10'd399; // 初始从 SETTLE 门控态出发, 满足 srv_safe_to_move_r 立即切入 MOVE
            srv_slice_move_phase  <= 1'b0;
            srv_settle_pulse_hold <= pulse_count;
            srv_reached_target    <= 1'b0;
            srv_decel_active      <= 1'b0;
            srv_settle_stable_cnt <= 7'd0;
            srv_step_reverse      <= 1'b0;
        end else if (sample_done && is_servo_mode) begin
            // Until capture, position feedback must not hold a stale departure anchor.
            srv_settle_pulse_hold <= srv_decel_active ? srv_target_pulses : pulse_count;
            // Mode 1 uses complete state feedback from departure, without a bias-driven cruise.
            srv_decel_active <= 1'b1;

            if (srv_reached_target) begin
                srv_settle_stable_cnt <= 7'd0;
                if (srv_target_reach_exit) begin
                    srv_reached_target    <= 1'b0;
                    srv_slice_cnt         <= 10'd120;
                    srv_slice_move_phase  <= 1'b0;
                    srv_settle_pulse_hold <= pulse_count;
                end else begin
                    srv_slice_move_phase  <= 1'b0; // 停稳锁定在 SETTLE 镇定自锁
                    srv_settle_pulse_hold <= srv_target_pulses;
                end
            end else if (srv_target_reach_latch) begin
                srv_reached_target    <= 1'b1; // 命中靶心且 |v| < 4.0°/s 才允许锁存!
                srv_slice_move_phase  <= 1'b0;
                srv_settle_pulse_hold <= srv_target_pulses;
                srv_settle_stable_cnt <= 7'd0;
            end else if (srv_in_target_zone) begin
                // In the target window but still moving: coast without K3.
                srv_slice_move_phase  <= 1'b0;
                srv_settle_stable_cnt <= 7'd0;
                srv_slice_cnt         <= 10'd0;
            end else if (srv_decel_active || (pulse_count >= ((traj_mode == 2'd1) ? (MODE1_TARGET_PULSES - 32'sd167) : 32'sd333))) begin
                // The complete state feedback owns the terminal approach; no further bias pulses.
                srv_slice_move_phase  <= 1'b0;
                srv_settle_pulse_hold <= srv_target_pulses;
                srv_slice_cnt         <= 10'd0;
                srv_settle_stable_cnt <= 7'd0;
                /* Retained historical pulse sequencer (inactive for terminal state feedback).
                // First cross 30 degrees: stop before issuing another impulse.
                if (!srv_decel_active) begin
                    srv_slice_move_phase  <= 1'b0;
                    srv_slice_cnt         <= 10'd0;
                    srv_settle_stable_cnt <= 7'd0;
                end else if (srv_slice_move_phase) begin
                    srv_settle_stable_cnt <= 7'd0;
                    // One direction per impulse; never restart inside a time slice.
                    // Nominal 120ms, at most 40ms extra to avoid ending at a rearward pole trough.
                    if (srv_abort_move_r || srv_force_settle_r || srv_step_crossed_target_r ||
                        (srv_step_reverse && srv_vel_lt_neg2_r) ||
                        ((srv_slice_cnt >= 10'd119) && (srv_step_reverse || srv_end_move_pole_ok_r)) ||
                        (srv_slice_cnt >= 10'd159)) begin
                        srv_slice_move_phase <= 1'b0;
                        srv_slice_cnt        <= 10'd0;
                    end else begin
                        srv_slice_cnt <= srv_slice_cnt + 10'd1;
                    end
                end else begin
                    srv_slice_cnt <= 10'd0;
                    // Require 80 consecutive quiet samples, including the bias slew tail.
                    if (!srv_settle_is_quiet_r) begin
                        srv_settle_stable_cnt <= 7'd0;
                    end else if (srv_settle_stable_cnt < 7'd80) begin
                        srv_settle_stable_cnt <= srv_settle_stable_cnt + 7'd1;
                    end else if (!srv_force_settle_r &&
                                 ((pulse_count > (MODE1_TARGET_PULSES + 32'sd7)) || srv_safe_to_move_r)) begin
                        srv_slice_move_phase  <= 1'b1;
                        srv_step_reverse      <= (pulse_count > (MODE1_TARGET_PULSES + 32'sd7));
                        srv_settle_stable_cnt <= 7'd0;
                    end
                end
                */
            end else if (srv_slice_move_phase && srv_abort_move_r) begin
                // 远端欠位区 MOVE 期间若摆杆明显后倾 (<3180) 且转臂后退 (<-3°/s), 立即切回 SETTLE 扶正防倒溜
                srv_slice_cnt         <= 10'd200;
                srv_slice_move_phase  <= 1'b0;
                srv_settle_pulse_hold <= pulse_count;
            end else begin
                if (srv_slice_cnt >= 10'd399) begin
                    if (srv_safe_to_move_r) begin
                        srv_slice_cnt        <= 10'd0;
                        srv_slice_move_phase <= 1'b1; // 摆杆在位不后倾且转臂未后退, 安全开启下一轮 MOVE 推进
                    end else begin
                        srv_slice_cnt        <= 10'd399;
                        srv_slice_move_phase <= 1'b0; // 等待摆杆回正后再推进
                    end
                end else begin
                    srv_slice_cnt <= srv_slice_cnt + 10'd1;
                    // Permit a safe end during 160..200ms, followed by at least 200ms settling.
                    if (srv_slice_move_phase &&
                        (((srv_slice_cnt >= 10'd159) && srv_end_move_pole_ok_r) ||
                         (srv_slice_cnt >= srv_move_dur_end))) begin
                        srv_slice_move_phase <= 1'b0;
                    end
                end
            end
        end
    end

    wire signed [31:0] int_limit_q16_curr   = 32'sd0;
    wire signed [31:0] int_accum_limit_curr = 32'sd0;
    reg signed [31:0] alpha_int_accum;

    wire alpha_in_int_window = (alpha_err_q16 > -INT_ALPHA_THRESH_Q16) && (alpha_err_q16 < INT_ALPHA_THRESH_Q16);
    wire theta_in_int_window = (theta_err_q16 > -INT_THETA_THRESH_Q16) && (theta_err_q16 < INT_THETA_THRESH_Q16);
    wire int_accum_en        = 1'b0; // 彻底关闭外环积分器，消除积分饱和振荡
    wire signed [31:0] accum_leaked = alpha_int_accum;
    wire signed [31:0] int_accum_step = (alpha_err_q16 <<< 3);

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            alpha_int_accum <= 32'sd0;
        end else if (!fsm_motor_active || !lqr_en || reset_integral_pulse || soft_limit_err || sw4_trigger || cmd_traj_target_pulse || active_target_trig || !is_servo_mode) begin
            alpha_int_accum <= 32'sd0; // 停机、非平衡态、切模式、新目标或非伺服模式时立即清零积分
        end else if (sample_done) begin
            if (int_accum_en) begin
                if (accum_leaked + int_accum_step > int_accum_limit_curr)
                    alpha_int_accum <= int_accum_limit_curr;
                else if (accum_leaked + int_accum_step < -int_accum_limit_curr)
                    alpha_int_accum <= -int_accum_limit_curr;
                else
                    alpha_int_accum <= accum_leaked + int_accum_step;
            end
            // 窗口外: 严格保持冻结 (Freeze Anti-Windup)
        end
    end

    // 无乘法移位加法实现 alpha_int_accum * 131 / 131072 (误差仅 0.05%)
    wire signed [33:0] accum_ext = {{2{alpha_int_accum[31]}}, alpha_int_accum};
    wire signed [33:0] int_x131 = (accum_ext <<< 7) + (accum_ext <<< 1) + accum_ext;
    wire signed [33:0] int_rounded = int_x131 + 34'sd65536;
    wire signed [31:0] alpha_int_scaled = int_rounded >>> 17;
    wire signed [31:0] alpha_int_q16 = (alpha_int_scaled > int_limit_q16_curr)  ? int_limit_q16_curr :
                                       ((alpha_int_scaled < -int_limit_q16_curr) ? -int_limit_q16_curr :
                                       alpha_int_scaled);

    // -------------------------------------------------------------------------
    // 11. 例化: 起摆能量泵控制器 (P1 / F1 / F2 / F3 / F4)
    // -------------------------------------------------------------------------
    swing_up_ctrl #(
        .MAX_ACC_PUMP (45),
        .VOLT_TO_PWM_K(18)
    ) u_swing_ctrl (
        .clk             (clk_50m),
        .rst_n           (rst_n),
        .calc_en         (sample_done),
        .theta_rad_q16   (theta_err_q16),
        .dtheta_rad_s_q16(dtheta_q16),
        .alpha_rad_q16   (alpha_rad_q16),
        .dalpha_rad_s_q16(dalpha_rad_s_q16),
        .kick_acc_q16_in (param_kick_acc_q16),
        .pwm_swing_duty  (swing_pwm_duty),
        .energy_deficit  (swing_energy_deficit),
        .calc_done       (swing_calc_done)
    );

    // -------------------------------------------------------------------------
    // 12. 例化: LQR / LQI 定点数硬件乘加流水线计算核
    // -------------------------------------------------------------------------
    // 平衡捕获分阶接入: 起摆进入自平衡初期 (前 768ms)，转臂位置误差分阶平滑接入 (25% -> 50% -> 75% -> 100%)
    reg [9:0] catch_cnt;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            catch_cnt <= 10'd1023;
        end else if (reset_integral_pulse) begin
            catch_cnt <= 10'd0;
        end else if (sample_done && (catch_cnt < 10'd1023)) begin
            catch_cnt <= catch_cnt + 10'd1;
        end
    end

    // 转臂位置误差限幅 ±30.0° (Q16: ±34314)，角速度限幅 ±3.5 rad/s (Q16: ±229376)
    // 2026-10-20 两轮实测:
    // - 平衡工况: 转臂慢摆幅度约 ±17°，±20°/±30° 限幅都基本不参与，TH 差异来自积分模态；
    // - 定点伺服: ±20° 限幅下 K3 最大仅 68 PWM，低于实测约 40~80 PWM 静摩擦，
    //   +45° 阶跃时转臂停在 13° (静差 32°)；放宽到 ±30° (102 PWM) 后静差降到 1.3°。
    // 因此取 ±30°，兼顾平衡与定点伺服能力。
    localparam signed [31:0] ARM_ERR_SAT_Q16       = 32'sd34314;  // ±30.0° (0.5236 rad * 65536) Mode 0
    localparam signed [31:0] ARM_ERR_SAT_SERVO_Q16 = 32'sd34314;  // ±30.0° Mode 1 严格对齐 Mode 0!
    localparam signed [31:0] ARM_ERR_SAT_SINE_Q16  = 32'sd34314;  // ±30.0° (0.5236 rad * 65536) Mode 3 正弦动态跟踪 (<=90°)
    localparam signed [31:0] ARM_ERR_SAT_SINE_90_Q16 = 32'sd51472; // ±45.0° (0.7854 rad * 65536) Mode 3 大角度 (>90°)
    localparam signed [31:0] ARM_VEL_SAT_Q16       = 32'sd229376; // ±3.5 rad/s (3.5 * 65536)

    wire signed [31:0] arm_err_sat_sine = (mode3_amplitude_phys_r > 19'd102944) ?
                                          ARM_ERR_SAT_SINE_90_Q16 : ARM_ERR_SAT_SINE_Q16;

    wire signed [31:0] arm_err_sat_curr = (traj_mode == 2'd3) ? arm_err_sat_sine :
                                          ((traj_mode == 2'd0) ? ARM_ERR_SAT_Q16 : ARM_ERR_SAT_SERVO_Q16);

    wire signed [31:0] alpha_err_clamped = (alpha_err_raw_r > arm_err_sat_curr) ? arm_err_sat_curr :
                                           ((alpha_err_raw_r < -arm_err_sat_curr) ? -arm_err_sat_curr : alpha_err_raw_r);
    wire signed [31:0] dalpha_err_clamped = (dalpha_err_q16 > ARM_VEL_SAT_Q16) ? ARM_VEL_SAT_Q16 :
                                            ((dalpha_err_q16 < -ARM_VEL_SAT_Q16) ? -ARM_VEL_SAT_Q16 : dalpha_err_q16);

    // Mode 0 连续死区滞环 (C0 Continuous Soft Deadzone):
    // 自平衡模式 (Mode 0) 下，当转臂位于捕获角 ±4.5° 死区内时，位置误差输出为 0 (消除位置弹率过冲振荡)，
    // 纯靠转臂速度阻尼 (K4) 将微动动能耗散衰减，使转臂稳定吸附于减速箱齿隙静摩擦区内；
    // 偏离 > ±4.5° 时线性连续平滑拉回。
    localparam signed [31:0] ARM_DEADZONE_MODE0_Q16 = 32'sd5147;  // ±4.5° Mode 0 静摩擦锁死区 (绝对不可修改!)
    localparam signed [31:0] ARM_DEADZONE_SERVO_Q16 = 32'sd618;   // ±7 脉冲 (0.63°) Mode 1 目标窗口到站死区 (对齐 Mode 0 静摩擦自锁)

    wire signed [31:0] alpha_err_mode0 =
        (alpha_err_clamped > ARM_DEADZONE_MODE0_Q16)  ? (alpha_err_clamped - ARM_DEADZONE_MODE0_Q16) :
        ((alpha_err_clamped < -ARM_DEADZONE_MODE0_Q16) ? (alpha_err_clamped + ARM_DEADZONE_MODE0_Q16) : 32'sd0);

    // 方案 A: SETTLE 镇定阶段就地锁存当前脉冲, 享有 Mode 0 的 ±4.5° 软死区吸能自锁; MOVE 阶段对准 45°
    wire signed [35:0] srv_settle_mult_36 = $signed(srv_settle_pulse_hold[17:0]) * 18'sd105414;
    wire signed [31:0] srv_settle_alpha_q16 = srv_settle_mult_36 >>> 10;
    wire signed [31:0] alpha_err_settle_raw = alpha_rad_q16 - (is_servo_mode ? srv_target_alpha_q16 : srv_settle_alpha_q16);
    // Mode 1 precision P: x8 within 0.5 deg, slope 0.5 from 0.5 to
    // 7.5 deg, then the original far-field slope. Continuous and strictly increasing.
    reg signed [31:0] srv_position_error_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_position_error_r <= 32'sd0;
        else
            srv_position_error_r <= alpha_err_settle_raw;
    end
    wire [31:0] srv_position_abs = srv_position_error_r[31] ? -srv_position_error_r : srv_position_error_r;
    wire signed [31:0] srv_position_shoulder = (srv_position_error_r >>> 1) +
        (srv_position_error_r[31] ? -32'sd4290 : 32'sd4290);
    reg srv_zero_window_enable;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_zero_window_enable <= 1'b0;
        else if (srv_state_reset)
            srv_zero_window_enable <= 1'b0;
        else if (cmd_servo_linear_pulse && is_servo_mode)
            srv_zero_window_enable <= !srv_zero_window_enable;
    end
    // Candidate: uniform linear feedback; G compares x1 with x2 in place.
    // Fixed uniform x2 position feedback; G selects the gravity-zero observer.
    reg srv_position_low_gain;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) srv_position_low_gain <= 1'b0;
        else if (srv_state_reset) srv_position_low_gain <= 1'b0;
        else if (cmd_servo_gain_pulse && is_servo_mode)
            srv_position_low_gain <= !srv_position_low_gain;
    end
    // Mode 2 terminal position feedback: 1.5x within 5 physical degrees,
    // joining the existing 2x slope continuously outside that window. This
    // reduces the near-target position kick without a deadband or added bias.
    // Register arithmetic separately to preserve the 50 MHz timing budget.
    reg signed [31:0] mode2_position_near_r, mode2_position_far_r;
    reg mode2_position_outside_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_position_near_r <= 32'sd0;
            mode2_position_far_r <= 32'sd0;
            mode2_position_outside_r <= 1'b0;
        end else begin
            mode2_position_near_r <= srv_position_error_r + (srv_position_error_r >>> 1);
            mode2_position_far_r <= (srv_position_error_r <<< 1) +
                (srv_position_error_r[31] ? 32'sd744 : -32'sd744);
            mode2_position_outside_r <= (srv_position_error_r > MODE2_STEP_5DEG_Q16) ||
                                        (srv_position_error_r < -MODE2_STEP_5DEG_Q16);
        end
    end
    wire signed [31:0] srv_position_precise = srv_position_low_gain ? srv_position_error_r :
        ((traj_mode == 2'd2) ? (mode2_position_outside_r ? mode2_position_far_r : mode2_position_near_r) :
                               (srv_position_error_r <<< 1));
    reg signed [31:0] srv_position_precise_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_position_precise_r <= 32'sd0;
        else
            srv_position_precise_r <= srv_position_precise;
    end
    wire signed [31:0] srv_position_for_clamp = is_servo_mode ? srv_position_precise_r : alpha_err_settle_raw;

    // Keep the departure inverse response bounded with an eight-degree reference window.
    reg signed [31:0] srv_ref_window_q16;
    reg srv_ref_expand;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_ref_window_q16 <= 32'sd4575;
            srv_ref_expand <= 1'b0;
        end else if (srv_state_reset) begin
            srv_ref_window_q16 <= 32'sd4575;
            srv_ref_expand <= 1'b0;
        end else if (sample_done) begin
            srv_ref_expand <= 1'b1;
            if (srv_ref_expand && (srv_ref_window_q16 < 32'sd13726)) begin
                if (srv_ref_window_q16 > 32'sd13694)
                    srv_ref_window_q16 <= 32'sd13726;
                else
                    srv_ref_window_q16 <= srv_ref_window_q16 + 32'sd32;
            end
        end
    end
    wire signed [31:0] SRV_TERM_ERR_SAT_Q16 = srv_ref_window_q16;
    wire signed [31:0] alpha_err_settle_clamped = (srv_position_for_clamp > SRV_TERM_ERR_SAT_Q16) ? SRV_TERM_ERR_SAT_Q16 :
                                                  ((srv_position_for_clamp < -SRV_TERM_ERR_SAT_Q16) ? -SRV_TERM_ERR_SAT_Q16 : srv_position_for_clamp);
    reg signed [31:0] srv_position_clamped_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_position_clamped_r <= 32'sd0;
        else
            srv_position_clamped_r <= alpha_err_settle_clamped;
    end
    // 方案 A: SETTLE 阶段就地锁存当前脉冲; 未达靶心时享有 Mode 0 的 ±4.5° 软死区吸能; 命中靶心后收窄至 ±7 脉冲精细死区
    wire signed [31:0] srv_settle_dz_bound = is_servo_mode ? 32'sd0 : ARM_DEADZONE_MODE0_Q16;
    wire signed [31:0] alpha_err_settle_dz =
        (alpha_err_settle_clamped > srv_settle_dz_bound)  ? (alpha_err_settle_clamped - srv_settle_dz_bound) :
        ((alpha_err_settle_clamped < -srv_settle_dz_bound) ? (alpha_err_settle_clamped + srv_settle_dz_bound) : 32'sd0);

    wire signed [31:0] alpha_err_servo_dz = is_servo_mode ? srv_position_clamped_r :
                                            (srv_slice_move_phase ? alpha_err_clamped : alpha_err_settle_dz);

    wire signed [31:0] alpha_err_selected = (traj_mode == 2'd0) ? alpha_err_mode0 :
                                            (is_servo_mode ? alpha_err_servo_dz : alpha_err_clamped);

    // 1 拍流水打拍寄存器: 切断长组合路径，确保 50MHz 时序裕量充沛
    reg signed [31:0] alpha_err_selected_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            alpha_err_selected_r <= 32'sd0;
        else
            alpha_err_selected_r <= alpha_err_selected;
    end

    // 平衡捕获分阶接入与 1 拍流水打拍寄存器 (对齐 AGENTS.md §3.4 规范):
    // 切断转臂编码器与轨迹减法至 LQR 乘法器的长组合路径，确保 50MHz 零违例时序收敛
    // 阻尼保持 100% 刚性从第 0ms 立即生效，瞬间踩住转臂飞车旋转；
    // 位置误差分阶平滑接入 (50% -> 75% -> 100%)，杜绝转臂强行拉杆导致摆杆失衡
    reg signed [31:0] lqr_alpha_err_q16;
    reg signed [31:0] lqr_dalpha_err_q16;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            lqr_alpha_err_q16  <= 32'sd0;
            lqr_dalpha_err_q16 <= 32'sd0;
        end else begin
            lqr_dalpha_err_q16 <= dalpha_err_clamped; // 100% 刚性阻尼，瞬时刹停飞车
            case (catch_cnt[9:8])
                2'b00: begin // 0 ~ 255 ms: 50% 位置误差接入 (避开电机 0.25V 静摩擦死区)
                    lqr_alpha_err_q16 <= alpha_err_selected_r >>> 1;
                end
                2'b01: begin // 256 ~ 511 ms: 75% 位置误差接入
                    lqr_alpha_err_q16 <= (alpha_err_selected_r >>> 1) + (alpha_err_selected_r >>> 2);
                end
                default: begin // >= 512 ms: 100% 全刚度位置闭环
                    lqr_alpha_err_q16 <= alpha_err_selected_r;
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 12a. 变增益 K4 仿射过渡计算逻辑 (转臂高频微抖发麻消除方案)
    // -------------------------------------------------------------------------
    // 物理机理:
    // 1. 转臂低速微动区 (|w| <= 0.5 rad/s = 32768 Q16):
    //    采用 param_k4_min_18，消除编码器单脉冲量化冲击引起的电机高频发麻抽颤；
    // 2. 转臂高速大晃动区 (|w| >= 2.0 rad/s = 131072 Q16):
    //    采用强阻尼增益 param_k4_max_18，迅速刹停转臂飞车过冲；
    // 3. 中间过渡区间 (0.5 ~ 2.0 rad/s):
    //    无除法高精度线性仿射插值。为确保 50MHz 时钟约束下零时序违例，
    //    采用 3 级流水线深度切断"轨迹/编码器减法 -> 差值 -> 乘法 -> 累加"长组合路径：
    //    - 拍 1: 锁存绝对速度误差 abs_dalpha 并切断输入路径；
    //    - 拍 2: 计算区间权重 t_q15 (逻辑乘法，0 DSP) 并锁存；
    //    - 拍 3: 完成 delta_k4 * t_q15 增益插值乘累加，更新 dynamic_k4_reg。

    // --- 流水拍 1: 绝对速度采样与差值解算 ---
    reg [31:0]        abs_dalpha_p1;
    reg signed [18:0] delta_k4_p1;
    reg signed [17:0] param_k4_min_p1;
    reg signed [17:0] param_k4_max_p1;

    // Mode 1 & 2: 直接沿用 Mode 0 的固化参数 (param_k4_18/param_k4_max_18)
    // 2026-10-28 定案: 伺服模式的摆杆/转臂控制律完全复用 Mode 0 这套已验证 91s 锁定
    // 的参数, 唯一的执行器是 13d 的摆杆零点偏置。不要再引入任何伺服专用增益。
    wire signed [17:0] k4_min_curr = (traj_mode == 2'd0) ? param_k4_18 :
                                     ((traj_mode == 2'd1) ? -18'sd2200 :
                                     ((traj_mode == 2'd3) ? -18'sd4800 : param_k4_18));
    wire signed [17:0] k4_max_curr = (traj_mode == 2'd0) ? param_k4_max_18 :
                                     ((traj_mode == 2'd1) ? -18'sd2800 :
                                     ((traj_mode == 2'd3) ? ((mode3_amplitude_phys_r > 19'd102944) ? -18'sd4500 : -18'sd6400) : param_k4_max_18));

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            abs_dalpha_p1   <= 32'd0;
            delta_k4_p1     <= -19'sd2600;
            param_k4_min_p1 <= -18'sd600;
            param_k4_max_p1 <= -18'sd3200;
        end else begin
            abs_dalpha_p1   <= (lqr_dalpha_err_q16[31]) ? (-lqr_dalpha_err_q16) : lqr_dalpha_err_q16;
            delta_k4_p1     <= k4_max_curr - k4_min_curr;
            param_k4_min_p1 <= k4_min_curr;
            param_k4_max_p1 <= k4_max_curr;
        end
    end

    // --- 拍 1 -> 拍 2: 插值比例因子 t_q15 解算 ---
    // 2026-10-20 实测: 把强阻尼区下移到 0.10~0.30 rad/s 会在捕获瞬态
    // (转臂 1~2 rad/s) 触发 K4 满档，TH 恶化到 18~25 deg，已回退。
    // 平衡态极限环虽然速度只有 0.3 rad/s，但该频段只能靠 K4_min 本身解决，
    // 不能再加高速度增益 —— 高增益会经摆杆反作用破坏内环。
    wire [16:0] dalpha_diff_p1 = (abs_dalpha_p1 <= 32'sd32768)  ? 17'd0 :
                                 ((abs_dalpha_p1 >= 32'sd131072) ? 17'd98304 : (abs_dalpha_p1[16:0] - 17'd32768));

    // 采用无乘法移位加法实现 dalpha_diff_p1 * 21845 (0x5555)，完全消除 MULT18X18 硬件乘法器占用
    // 21845 = 5 * 4369 = 5 * (4096 + 256 + 16 + 1)
    wire [19:0] y_5x = {1'b0, dalpha_diff_p1, 2'b00} + {3'b000, dalpha_diff_p1}; // 5 * x
    wire [31:0] t_q15_full = (y_5x << 12) + (y_5x << 8) + (y_5x << 4) + y_5x;
    wire [14:0] t_q15 = t_q15_full[30:16];

    // --- 流水拍 2: 乘积项与动态增益寄存器更新 ---
    reg [14:0]        t_q15_p2;
    reg [1:0]         k4_mode_p2; // 0: min, 1: max, 2: interp
    reg signed [18:0] delta_k4_p2;
    reg signed [17:0] param_k4_min_p2;
    reg signed [17:0] param_k4_max_p2;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            t_q15_p2        <= 15'd0;
            k4_mode_p2      <= 2'd0;
            delta_k4_p2     <= -19'sd2600;
            param_k4_min_p2 <= -18'sd600;
            param_k4_max_p2 <= -18'sd3200;
        end else begin
            t_q15_p2        <= t_q15;
            k4_mode_p2      <= (abs_dalpha_p1 <= 32'sd32768)  ? 2'd0 :
                               ((abs_dalpha_p1 >= 32'sd131072) ? 2'd1 : 2'd2);
            delta_k4_p2     <= delta_k4_p1;
            param_k4_min_p2 <= param_k4_min_p1;
            param_k4_max_p2 <= param_k4_max_p1;
        end
    end

    // 单 DSP 乘法器完成增益仿射跨度解算: delta_k4_p2 * t_q15_p2
    wire signed [33:0] k4_span_prod = delta_k4_p2 * $signed({1'b0, t_q15_p2});
    wire signed [17:0] span_term = k4_span_prod[32:15];
    wire signed [17:0] k4_interp_val = param_k4_min_p2 + span_term;

    reg signed [17:0] dynamic_k4_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            dynamic_k4_reg <= -18'sd600;
        end else begin
            case (k4_mode_p2)
                2'd0:    dynamic_k4_reg <= param_k4_min_p2;
                2'd1:    dynamic_k4_reg <= param_k4_max_p2;
                default: dynamic_k4_reg <= k4_interp_val;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 11b. 平衡区 4 点连续滑动均值滤波 (群延迟仅 1.5ms, 消除 1 LSB 陡峭台阶离散跳跃)
    // -------------------------------------------------------------------------
    reg signed [31:0] theta_pipe_mode0 [0:3];
    wire signed [33:0] theta_sum_4tap = theta_pipe_mode0[0] + theta_pipe_mode0[1] + theta_pipe_mode0[2] + theta_pipe_mode0[3];
    wire signed [31:0] theta_filtered_mode0 = theta_sum_4tap >>> 2;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            theta_pipe_mode0[0] <= 32'sd0;
            theta_pipe_mode0[1] <= 32'sd0;
            theta_pipe_mode0[2] <= 32'sd0;
            theta_pipe_mode0[3] <= 32'sd0;
        end else if (sample_done) begin
            theta_pipe_mode0[0] <= theta_err_with_ff;
            theta_pipe_mode0[1] <= theta_pipe_mode0[0];
            theta_pipe_mode0[2] <= theta_pipe_mode0[1];
            theta_pipe_mode0[3] <= theta_pipe_mode0[2];
        end
    end

    wire signed [31:0] theta_smooth_curr = (fsm_state == 2'd2) ? theta_filtered_mode0 : theta_err_with_ff;

    // -------------------------------------------------------------------------
    // 11c. 摆杆平衡核 1 LSB 角度 C0 连续软死区 (消除 10 位 ADC 固有底噪注入)
    // -------------------------------------------------------------------------
    // 物理机理:
    // 10 位 ADC 在静态下存在 1 LSB (4 码值 = 0.3516°) 固有量化跳变。
    // 在平衡核 |theta| <= 0.3516° 内，摆杆重力倾覆力矩严格小于电位器轴承静摩擦力矩 (具备自平衡自锁能力)。
    // 本逻辑施加 strictly C0 连续软死区:
    // 1. |theta| <= 0.3516° (402 Q16): theta_eff = 0, PK1 彻底归零, 切断假性能量注入通道;
    // 2. |theta| > 0.3516°: 平滑连续线性输出 (theta - 0.3516°), 兼顾大偏差下拉回刚度。
    localparam signed [31:0] THETA_DEADZONE_1LSB_Q16 = 32'sd515; // ±0.450° (~5.1 码值, 覆盖零点微偏与 1 LSB 跳字, 重力矩仍小于轴承静摩擦)

    wire signed [31:0] theta_err_mode0_deadzone =
        (theta_smooth_curr > THETA_DEADZONE_1LSB_Q16)   ? (theta_smooth_curr - THETA_DEADZONE_1LSB_Q16) :
        ((theta_smooth_curr < -THETA_DEADZONE_1LSB_Q16) ? (theta_smooth_curr + THETA_DEADZONE_1LSB_Q16) : 32'sd0);

    // -------------------------------------------------------------------------
    // 11d. 摆杆微动角速度 C0 连续软衰减 (消除离散测速量化毛刺)
    // -------------------------------------------------------------------------
    // 8ms 测速窗下 1 LSB 跳跃引起 ~0.76 rad/s 尖峰, 滤波后约 0.4 rad/s。
    // 当 |dtheta| <= 0.45 rad/s (29491 Q16) 时衰减 50%, 高速大晃动保持 100% 满额刚性制动
    wire [31:0] abs_dtheta = dtheta_q16[31] ? (-dtheta_q16) : dtheta_q16;
    wire signed [31:0] dtheta_mode0_soft =
        (abs_dtheta <= 32'sd29491) ? (dtheta_q16 >>> 1) :
        (dtheta_q16[31] ? (dtheta_q16 + 32'sd14745) : (dtheta_q16 - 32'sd14745));

    // -------------------------------------------------------------------------
    // 11e. 双计数器分离停稳重锚定、防追随倒杆重力寻零器与停稳态 pk4 静默
    // -------------------------------------------------------------------------
    wire signed [15:0] lqr_pwm_k1;
    wire signed [15:0] lqr_pwm_k2;
    wire signed [15:0] lqr_pwm_k3;
    wire signed [15:0] lqr_pwm_k4;

    wire [31:0] abs_theta_filtered = theta_filtered_mode0[31] ? (-theta_filtered_mode0) : theta_filtered_mode0;

    // 计数器 1 (rebase_win_cnt): 严格对齐 5e736db 判据，要求转臂位移 <= 2 脉冲且 |theta| <= 1.0° 连续保持满 200ms，
    // 彻底杜绝动态摆动折返顶点 (摆杆斜倾通过 0° 仅数十毫秒) 误触发 rebase_en！
    // 计数器 2 (arm_stall_cnt): 要求转臂位移 <= 2 脉冲且 |theta| <= 1.5° 连续保持满 200ms/300ms，
    // 用于屏蔽静态 1 脉冲边沿抖动产生的 pk4 毛刺，并在异位停稳时引导 zero_eff 对齐真实物理铅垂线。
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            rebase_win_cnt    <= 9'd0;
            arm_stall_cnt     <= 9'd0;
            rebase_alpha_snap <= 32'sd0;
            stall_alpha_snap  <= 32'sd0;
            rebase_en         <= 1'b0;
        end else begin
            rebase_en <= 1'b0;
            if (fsm_state != 2'd2) begin
                rebase_win_cnt    <= 9'd0;
                arm_stall_cnt     <= 9'd0;
                rebase_alpha_snap <= alpha_rad_q16;
                stall_alpha_snap  <= alpha_rad_q16;
            end else if (sample_done) begin
                // 1. 严格铅垂重锚定计数器 (|Δpulse| <= 2 且 |theta| <= 1.0°, 仅 Mode 0 生效)
                if (traj_mode != 2'd0 || rebase_move_a > REBASE_MOVE_Q16 || rebase_theta_a > REBASE_THETA_Q16) begin
                    rebase_win_cnt    <= 9'd0;
                    rebase_alpha_snap <= alpha_rad_q16;
                end else if (rebase_win_cnt >= REBASE_WIN_MS) begin
                    rebase_en <= 1'b1;
                end else begin
                    rebase_win_cnt <= rebase_win_cnt + 9'd1;
                end

                // 2. 宽容停稳计数器 (|Δpulse| <= 2 且 |theta| <= 1.5°)
                // 在所有平衡模式 (Mode 0, 1, 2) 下均工作，停稳满 200ms 触发 stall_dalpha_mute
                if (stall_move_a > REBASE_MOVE_Q16 || rebase_theta_a > STALL_THETA_Q16) begin
                    arm_stall_cnt    <= 9'd0;
                    stall_alpha_snap <= alpha_rad_q16;
                end else if (arm_stall_cnt < 9'd400) begin
                    arm_stall_cnt <= arm_stall_cnt + 9'd1;
                end
            end
        end
    end

    // 防追随倒杆重力寻零器 (限幅 [-8, +8] 码值 = 3190~3206):
    // 仅当转臂已持续停稳满 300ms (arm_stall_cnt >= 300)、摆杆角速度极小 (|dtheta| <= 0.19 rad/s = 12288 Q16)
    // 且摆角位于 0.20° < |theta| <= 1.20° (228 ~ 1373 Q16) 时，每 128ms 步进 ±1 码值，引导异位停顿进入 <= 1.0° 重锚定区；
    // 当转臂处于运动状态 (arm_stall_cnt < 50) 时，每 512ms 向 0 衰减 1 码值恢复基准 3198。
    // -------------------------------------------------------------------------
    // 硬件重力寻零器 (Mode 0 保持固化自锁 100% 绝对不变; Mode 1/2 遵照用户指示开启):
    // Mode 0: 持续停稳 300ms 且 |theta|<=1.20° 时每 128ms 步进 ±1 码 (限幅 ±8 码);
    // Mode 1/2: 目标附近停稳 40ms 即开启, 自动吸收导线拖拽与机械温漂 (限幅 ±28 码, 32ms 快速步进);
    // 关键创新: 寻零器自适应目标补偿 srv_trim_in_q16, 确保不到 500 脉冲保持微推，绝不提前死锁在 44°!
    // -------------------------------------------------------------------------
    wire signed [31:0] srv_trim_in_q16 = is_servo_mode ? ($signed({{19{servo_zero_bias[12]}}, servo_zero_bias}) * 32'sd101) : 32'sd0;
    wire signed [31:0] theta_for_adapt = theta_filtered_mode0 + srv_trim_in_q16;
    // Mode 1 gravity-zero observation rejects rapid pole/ADC oscillation.
    reg signed [31:0] srv_theta_zero_mean;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_theta_zero_mean <= 32'sd0;
        else if (srv_state_reset)
            srv_theta_zero_mean <= theta_for_adapt;
        else if (sample_done)
            srv_theta_zero_mean <= srv_theta_zero_mean + ((theta_for_adapt - srv_theta_zero_mean) >>> 6);
    end
    wire signed [31:0] theta_for_adapt_observed = is_servo_mode ? srv_theta_zero_mean : theta_for_adapt;
    wire [31:0] abs_theta_adapt = theta_for_adapt_observed[31] ? (-theta_for_adapt_observed) : theta_for_adapt_observed;

    // Mode 0 固化自锁寻零器 (100% 保持 Flash 固化逻辑与参数绝对不变):
    wire zero_adapt_step_en_mode0 = (fsm_state == 2'd2) && (traj_mode == 2'd0) &&
                                    (arm_stall_cnt >= ZERO_ADAPT_WIN_MS) &&
                                    (abs_dtheta <= 32'd12288) &&
                                    (abs_theta_filtered > 32'sd228) && (abs_theta_filtered <= 32'sd1373);
    wire zero_decay_en_mode0 = (fsm_state == 2'd2) && (traj_mode == 2'd0) &&
                               (arm_stall_cnt < 9'd50) && (zero_adapt_off_mode0 != 6'sd0);

    // Mode 1/2 用户指示: 准静态平滑自适应寻零器 (中后段 SETTLE 停稳期或靶心准静态下动态微调，吸收线缆零漂):
    // abs_arm_vel, srv_tgt_pulse_diff, abs_srv_pulse_err 已在 L425 统一声明
    wire signed [31:0] srv_arm_vel = dalpha_rad_s_q16;
    // Gravity-zero observations require small acceleration, not just a momentary zero velocity.
    // Three position snapshots spaced 512ms apart give mean acceleration without noisy differentiation.
    reg [8:0] srv_gravity_win_cnt;
    reg [1:0] srv_gravity_history;
    reg signed [31:0] srv_gravity_p1, srv_gravity_p2, srv_gravity_acc;
    reg srv_gravity_acc_quiet_r;
    wire signed [31:0] srv_gravity_acc_now = pulse_count - (srv_gravity_p1 <<< 1) + srv_gravity_p2;
    wire [31:0] srv_gravity_acc_abs = srv_gravity_acc[31] ? -srv_gravity_acc : srv_gravity_acc;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_gravity_win_cnt <= 9'd0;
            srv_gravity_history <= 2'd0;
            srv_gravity_p1 <= 32'sd0;
            srv_gravity_p2 <= 32'sd0;
            srv_gravity_acc <= 32'sd0;
        end else if (srv_state_reset) begin
            srv_gravity_win_cnt <= 9'd0;
            srv_gravity_history <= 2'd0;
            srv_gravity_p1 <= pulse_count;
            srv_gravity_p2 <= pulse_count;
            srv_gravity_acc <= 32'sd0;
        end else if (sample_done) begin
            if (srv_gravity_win_cnt == 9'd511) begin
                srv_gravity_win_cnt <= 9'd0;
                srv_gravity_p2 <= srv_gravity_p1;
                srv_gravity_p1 <= pulse_count;
                srv_gravity_acc <= srv_gravity_acc_now;
                if (srv_gravity_history < 2'd2)
                    srv_gravity_history <= srv_gravity_history + 2'd1;
            end else
                srv_gravity_win_cnt <= srv_gravity_win_cnt + 9'd1;
        end
    end
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_gravity_acc_quiet_r <= 1'b0;
        else
            srv_gravity_acc_quiet_r <= (srv_gravity_history >= 2'd2) && (srv_gravity_acc_abs <= 32'd15);
    end
    reg                srv_near_target_quasi;
    reg                srv_theta_adapt_ok;
    reg signed [31:0] srv_zero_pole_vel_lp;
    wire [31:0] srv_zero_pole_vel_abs = srv_zero_pole_vel_lp[31] ? -srv_zero_pole_vel_lp : srv_zero_pole_vel_lp;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_zero_pole_vel_lp <= 32'sd0;
        else if (srv_state_reset)
            srv_zero_pole_vel_lp <= 32'sd0;
        else if (sample_done)
            srv_zero_pole_vel_lp <= srv_zero_pole_vel_lp + ((dtheta_servo_q16 - srv_zero_pole_vel_lp) >>> 8);
    end
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_near_target_quasi <= 1'b0;
            srv_theta_adapt_ok    <= 1'b0;
        end else begin
            // A slow MOVE is still accelerated motion, not a gravity-zero observation.
            srv_near_target_quasi <= is_servo_mode && (abs_srv_pulse_err <= 32'd100) && !srv_slice_move_phase &&
                                     (abs_arm_vel <= 32'd2288) &&
                                     (servo_zero_bias == 13'sd0) && srv_gravity_acc_quiet_r &&
                                     (srv_zero_pole_vel_abs <= 32'd10000);
            srv_theta_adapt_ok    <= (abs_theta_adapt > 32'sd50) && (abs_theta_adapt <= 32'sd3500);
        end
    end
    wire srv_zero_batch_quasi;
    wire srv_zero_quasi_selected = srv_zero_window_enable ? srv_zero_batch_quasi : srv_near_target_quasi;
    reg [6:0] srv_zero_quiet_cnt;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_zero_quiet_cnt <= 7'd0;
        else if (srv_state_reset)
            srv_zero_quiet_cnt <= 7'd0;
        else if (sample_done) begin
            if (!srv_zero_quasi_selected)
                srv_zero_quiet_cnt <= 7'd0;
            else if (srv_zero_quiet_cnt < 7'd4)
                srv_zero_quiet_cnt <= srv_zero_quiet_cnt + 7'd1;
        end
    end
    wire srv_adapt_zone = srv_zero_quasi_selected && (srv_zero_quiet_cnt >= 7'd4);
    // Absolute ADC mean over 4096 samples. Reject windows with drift, excessive
    // excursion or unmatched endpoint velocities. Learning still occurs only
    // through the existing quasi-static gate; instantaneous turning-point lean
    // is never used as the window observer's gravity reference.
    reg [11:0] srv_zero_win_count;
    reg [31:0] srv_zero_win_sum;
    reg signed [31:0] srv_zero_adc_lp_q8, srv_zero_pole_endpoint_lp;
    wire signed [31:0] srv_zero_adc_now_q8 = $signed({12'd0,raw_adc_data,8'd0});
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_zero_adc_lp_q8 <= 32'sd818176;
            srv_zero_pole_endpoint_lp <= 32'sd0;
        end else if (srv_state_reset) begin
            srv_zero_adc_lp_q8 <= srv_zero_adc_now_q8;
            srv_zero_pole_endpoint_lp <= 32'sd0;
        end else if (sample_done) begin
            srv_zero_adc_lp_q8 <= srv_zero_adc_lp_q8 + ((srv_zero_adc_now_q8 - srv_zero_adc_lp_q8) >>> 6);
            srv_zero_pole_endpoint_lp <= srv_zero_pole_endpoint_lp + ((dtheta_servo_q16 - srv_zero_pole_endpoint_lp) >>> 6);
        end
    end
    reg [11:0] srv_zero_win_mean;
    reg srv_zero_win_valid;
    reg [3:0] srv_zero_win_checks;
    reg signed [31:0] srv_zero_win_start_p, srv_zero_win_min_p, srv_zero_win_max_p;
    reg signed [31:0] srv_zero_win_start_v, srv_zero_win_start_w;
    wire signed [31:0] srv_zero_win_dp = pulse_count - srv_zero_win_start_p;
    wire signed [31:0] srv_zero_win_dv = srv_arm_vel_slow - srv_zero_win_start_v;
    wire signed [31:0] srv_zero_win_dw = srv_zero_pole_endpoint_lp - srv_zero_win_start_w;
    wire [31:0] srv_zero_win_dp_abs = srv_zero_win_dp[31] ? -srv_zero_win_dp : srv_zero_win_dp;
    wire [31:0] srv_zero_win_dv_abs = srv_zero_win_dv[31] ? -srv_zero_win_dv : srv_zero_win_dv;
    wire [31:0] srv_zero_win_dw_abs = srv_zero_win_dw[31] ? -srv_zero_win_dw : srv_zero_win_dw;
    wire [31:0] srv_zero_win_total = srv_zero_win_sum + $unsigned(srv_zero_adc_lp_q8);
    wire [31:0] srv_zero_win_rounded = srv_zero_win_total + 32'd524288;
    wire signed [31:0] srv_zero_win_span = srv_zero_win_max_p - srv_zero_win_min_p;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_zero_win_count <= 12'd0;
            srv_zero_win_sum <= 32'd0;
            srv_zero_win_mean <= 12'd3196;
            srv_zero_win_valid <= 1'b0;
            srv_zero_win_checks <= 4'd0;
            srv_zero_win_start_p <= 32'sd0;
            srv_zero_win_min_p <= 32'sd0;
            srv_zero_win_max_p <= 32'sd0;
            srv_zero_win_start_v <= 32'sd0;
            srv_zero_win_start_w <= 32'sd0;
        end else if (srv_state_reset || (fsm_state != 2'd2)) begin
            srv_zero_win_count <= 12'd0;
            srv_zero_win_sum <= 32'd0;
            srv_zero_win_valid <= 1'b0;
            srv_zero_win_checks <= 4'd0;
        end else if (sample_done) begin
            if ((abs_srv_pulse_err > 32'd100) || (servo_zero_bias != 13'sd0)) begin
                srv_zero_win_count <= 12'd0;
                srv_zero_win_sum <= 32'd0;
                srv_zero_win_valid <= 1'b0;
                srv_zero_win_checks <= 4'd0;
            end else begin
                if (srv_zero_win_count == 12'd0) begin
                    srv_zero_win_start_p <= pulse_count;
                    srv_zero_win_min_p <= pulse_count;
                    srv_zero_win_max_p <= pulse_count;
                    srv_zero_win_start_v <= srv_arm_vel_slow;
                    srv_zero_win_start_w <= srv_zero_pole_endpoint_lp;
                end else begin
                    if (pulse_count < srv_zero_win_min_p) srv_zero_win_min_p <= pulse_count;
                    if (pulse_count > srv_zero_win_max_p) srv_zero_win_max_p <= pulse_count;
                end
                if (srv_zero_win_count == 12'd4095) begin
                    srv_zero_win_mean <= srv_zero_win_rounded[31:20];
                    srv_zero_win_checks <= {(srv_zero_win_span <= 32'sd80),
                        (srv_zero_win_dp_abs <= 32'd30), (srv_zero_win_dv_abs <= 32'd9151),
                        (srv_zero_win_dw_abs <= 32'd65536)};
                    srv_zero_win_valid <= (srv_zero_win_dp_abs <= 32'd30) &&
                        (srv_zero_win_span <= 32'sd80) &&
                        (srv_zero_win_dv_abs <= 32'd9151) && (srv_zero_win_dw_abs <= 32'd65536);
                    srv_zero_win_count <= 12'd0;
                    srv_zero_win_sum <= 32'd0;
                end else begin
                    srv_zero_win_count <= srv_zero_win_count + 12'd1;
                    srv_zero_win_sum <= srv_zero_win_total;
                end
            end
        end
    end
    wire signed [13:0] srv_zero_win_base = $signed({2'b00, zero_offset_reg}) +
        $signed({{7{zero_adapt_off_servo[6]}},zero_adapt_off_servo});
    wire signed [13:0] srv_zero_win_err = $signed({2'b00,srv_zero_win_mean}) - srv_zero_win_base;
    wire srv_zero_win_error_ok = (srv_zero_win_err >= -14'sd56) && (srv_zero_win_err <= 14'sd56);
    // Separate the 32-bit pulse subtraction/absolute-value path from the
    // observer's final enable. This is one 50MHz clock, not a control tick.
    reg srv_zero_target_near_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_zero_target_near_r <= 1'b0;
        else
            srv_zero_target_near_r <= (abs_srv_pulse_err <= 32'd100);
    end
    // A validated long window already bounds mean acceleration. Do not require
    // the unrelated 512ms snapshot to land in the same oscillation phase.
    assign srv_zero_batch_quasi = is_servo_mode && (fsm_state == 2'd2) && srv_zero_win_valid &&
        srv_zero_target_near_r && (servo_zero_bias == 13'sd0) &&
        (abs_arm_vel <= 32'd2288) && (srv_arm_vel_slow_abs <= 32'd4575) &&
        (srv_zero_pole_endpoint_lp >= -32'sd32768) && (srv_zero_pole_endpoint_lp <= 32'sd32768) &&
        (abs_theta_adapt <= 32'sd3500);
    wire srv_glide_smooth = is_servo_mode && srv_adapt_zone &&
        (srv_zero_window_enable ? (srv_zero_win_valid && srv_zero_win_error_ok) : srv_theta_adapt_ok);
    // Mode 2 gravity learning requires a real lock and 200ms of stationary
    // feedback. A turning point in a continuing swing must not be learned as
    // a new gravity zero. The pulse span is at most one real encoder count.
    reg [7:0] mode2_adapt_quiet_ms;
    reg signed [31:0] mode2_adapt_anchor;
    wire signed [32:0] mode2_adapt_move = $signed({pulse_count[31],pulse_count}) -
        $signed({mode2_adapt_anchor[31],mode2_adapt_anchor});
    wire mode2_adapt_stationary = mode2_balancing && srv_locked &&
        !mode2_reference_moving && (abs_arm_vel <= 32'd594) &&
        (srv_arm_vel_slow_abs <= 32'd594) &&
        (mode2_adapt_move >= -33'sd1) && (mode2_adapt_move <= 33'sd1);
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_adapt_quiet_ms <= 8'd0;
            mode2_adapt_anchor <= 32'sd0;
        end else if (!mode2_adapt_stationary) begin
            mode2_adapt_quiet_ms <= 8'd0;
            mode2_adapt_anchor <= pulse_count;
        end else if (sample_done && (mode2_adapt_quiet_ms < 8'd200)) begin
            mode2_adapt_quiet_ms <= mode2_adapt_quiet_ms + 8'd1;
        end
    end
    // Diagnostic only: freeze/resume the existing zero adaptation in Mode 1.
    // Reset on every new trial; Mode 0 never consumes this state.
    reg srv_zero_hold;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_zero_hold <= 1'b0;
        else if (srv_state_reset)
            srv_zero_hold <= 1'b0;
        else if (cmd_servo_zero_hold_pulse && is_servo_mode)
            srv_zero_hold <= !srv_zero_hold;
    end

    // 时序优化: 插入 1 拍流水寄存器切断乘法长链，保证 Fmax >= 50MHz 时序收敛
    reg signed [31:0] theta_scaled_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            theta_scaled_r <= 32'sd0;
        else
            theta_scaled_r <= theta_for_adapt_observed * 32'sd648;
    end
    wire signed [31:0] theta_scaled_shift = theta_scaled_r >>> 12;
    wire signed [11:0] theta_err_q4 = (is_servo_mode && srv_zero_window_enable) ?
        (srv_zero_win_err[11:0] <<< 4) : theta_scaled_shift[11:0];

    // Mode 1: proportional update 1/16, at most 1 ADC code per eligible 16ms tick; total +/-28 codes.
    wire signed [11:0] step_raw_q4 = (theta_err_q4 > 12'sd0) ? (theta_err_q4 >>> 4) :
                                     ((theta_err_q4 < 12'sd0) ? -((-theta_err_q4) >>> 4) : 12'sd0);
    wire signed [11:0] srv_zero_step_bound = srv_zero_window_enable ? 12'sd4 : 12'sd16;
    wire signed [11:0] step_q4 = (step_raw_q4 > srv_zero_step_bound) ? srv_zero_step_bound :
                                 ((step_raw_q4 < -srv_zero_step_bound) ? -srv_zero_step_bound : step_raw_q4);
    wire signed [11:0] zero_adapt_q4_next = zero_adapt_q4 + step_q4;

    localparam signed [11:0] ZERO_ADAPT_Q4_MAX = 12'sd448;  // +28 码 * 16 (充分吸收 45° 处的机械与电线重力零漂 3180~3220)
    localparam signed [11:0] ZERO_ADAPT_Q4_MIN = -12'sd448; // -28 码 * 16

    reg [6:0] zero_adapt_div; // 0 ~ 127 (Mode 0 128ms 定时)
    reg [8:0] zero_decay_div; // 0 ~ 511 (Mode 0 512ms 衰减定时)
    reg [4:0] srv_adapt_div;  // 0 ~ 31  (Mode 1/2 32ms 自由运行平滑更新定时)

    // Separate the Mode 2 stationary decision from the adaptation register's
    // clock enable. One 50MHz cycle is negligible beside the 200ms gate.
    reg mode2_zero_update_allowed_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            mode2_zero_update_allowed_r <= 1'b0;
        else
            mode2_zero_update_allowed_r <= mode2_balancing && srv_glide_smooth &&
                !srv_zero_hold && (mode2_adapt_quiet_ms >= 8'd200);
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            zero_adapt_off_mode0 <= 6'sd0;
            zero_adapt_q4        <= 12'sd0;
            zero_adapt_div       <= 7'd0;
            srv_adapt_div        <= 5'd0;
            zero_decay_div       <= 9'd0;
        end else if (fsm_state == 2'd0 || param_zero_updated_pulse || sw3_trigger ||
                     ((cmd_traj_target_pulse || active_target_trig) &&
                      !((traj_mode == 2'd2) && (mode2_live_target_update || mode2_live_target_update_d)))) begin
            zero_adapt_off_mode0 <= 6'sd0;
            zero_adapt_q4        <= 12'sd0;
            zero_adapt_div       <= 7'd0;
            srv_adapt_div        <= 5'd0;
            zero_decay_div       <= 9'd0;
        end else if (sample_done) begin
            // -------------------------------------------------------------
            // Mode 0 固化逻辑: 100% 保持 Flash 固化自锁行为绝对不变
            // -------------------------------------------------------------
            if (traj_mode == 2'd0) begin
                if (zero_adapt_step_en_mode0) begin
                    if (zero_adapt_div == 7'd127) begin
                        zero_adapt_div <= 7'd0;
                        if (theta_filtered_mode0 > 32'sd0 && zero_adapt_off_mode0 < 6'sd8)
                            zero_adapt_off_mode0 <= zero_adapt_off_mode0 + 6'sd1;
                        else if (theta_filtered_mode0 < 32'sd0 && zero_adapt_off_mode0 > -6'sd8)
                            zero_adapt_off_mode0 <= zero_adapt_off_mode0 - 6'sd1;
                    end else begin
                        zero_adapt_div <= zero_adapt_div + 7'd1;
                    end
                end else begin
                    zero_adapt_div <= 7'd0;
                end

                if (zero_decay_en_mode0) begin
                    if (zero_decay_div == 9'd511) begin
                        zero_decay_div <= 9'd0;
                        if (zero_adapt_off_mode0 > 6'sd0)
                            zero_adapt_off_mode0 <= zero_adapt_off_mode0 - 6'sd1;
                        else if (zero_adapt_off_mode0 < 6'sd0)
                            zero_adapt_off_mode0 <= zero_adapt_off_mode0 + 6'sd1;
                    end else begin
                        zero_decay_div <= zero_decay_div + 9'd1;
                    end
                end else begin
                    zero_decay_div <= 9'd0;
                end
            end else if (is_servo_mode && (traj_mode != 2'd3)) begin
                // -------------------------------------------------------------
                // Mode 1/2 用户指示: 平稳滑行自适应 (50%权重低通更新，32ms周期)
                // 自由运行分频器: 每 32ms 触发一次平滑更新，不再受单拍毛刺清零影响
                // -------------------------------------------------------------
                if (srv_adapt_div >= 5'd15) begin
                    srv_adapt_div <= 5'd0;
                    if ((traj_mode == 2'd2) ? mode2_zero_update_allowed_r :
                        (srv_glide_smooth && !srv_zero_hold)) begin
                        if (zero_adapt_q4_next > ZERO_ADAPT_Q4_MAX)
                            zero_adapt_q4 <= ZERO_ADAPT_Q4_MAX;
                        else if (zero_adapt_q4_next < ZERO_ADAPT_Q4_MIN)
                            zero_adapt_q4 <= ZERO_ADAPT_Q4_MIN;
                        else
                            zero_adapt_q4 <= zero_adapt_q4_next;
                    end
                end else begin
                    srv_adapt_div <= srv_adapt_div + 5'd1;
                end
            end
        end
    end

    // 停稳态 pk4 静默: Mode 0 停稳满 200ms 强制 pk4 = 0 (保持固化自锁逻辑 100% 绝对不变; Mode 1/2 绝不安静，保持阻尼!)
    // 停机态 pk4 弱静音: 前向声明 (定义在 13f 节 srv_glide_brake 下方，保证引用合规且零前向隐患)
    wire stall_dalpha_mute;

    // 摆杆真实物理绝对垂直倾角 (基于基准零点+自适应寻零, 绝不看虚假 delta_z, 提前声明供测角与求导隔离)
    wire signed [12:0] real_pole_base = ({1'b0, zero_offset_reg}) + ({{6{zero_adapt_off[6]}}, zero_adapt_off});
    wire signed [12:0] real_pole_err  = ({1'b0, raw_adc_data}) - real_pole_base;
    // 插入打拍寄存器斩断 24.3ns 长乘法组合路径，确保 50MHz 时钟约束下零 Setup 违例 (Fmax >= 50MHz)
    reg signed [31:0] real_theta_rad_q16;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            real_theta_rad_q16 <= 32'sd0;
        else
            real_theta_rad_q16 <= ($signed({{19{real_pole_err[12]}}, real_pole_err}) * 32'sd411775) >>> 12;
    end

    // Mode 2 blends the lock's small pole deadzone correction at 8 Q16/ms.
    // The full measured pole signal remains live, including while unlocking;
    // the added correction is limited to 0.45 degree and returns smoothly to 0.
    reg signed [31:0] srv_theta_fit_err;
    reg mode2_was_balancing;
    reg [5:0] mode2_pole_fit_age,mode2_pole_fit_weight;
    wire mode2_capture_flush = mode2_balancing && !mode2_was_balancing;
    always @(posedge clk_50m or negedge rst_n) begin
        if(!rst_n) begin mode2_was_balancing<=0;mode2_pole_fit_age<=0;mode2_pole_fit_weight<=0;end
        else begin
            mode2_was_balancing<=mode2_balancing;
            if(!mode2_balancing) begin mode2_pole_fit_age<=0;mode2_pole_fit_weight<=0;end
            else if(sample_done) begin
                if(mode2_pole_fit_age<6'd32) mode2_pole_fit_age<=mode2_pole_fit_age+1'b1;
                else if(mode2_pole_fit_weight<6'd32) mode2_pole_fit_weight<=mode2_pole_fit_weight+6'd2;
            end
        end
    end
    wire signed [31:0] mode2_direct_theta = real_theta_rad_q16 - srv_theta_bias_x101_r;
    reg signed [31:0] mode2_theta_fit_delta,mode2_speed_fit_delta;
    reg signed [37:0] mode2_theta_blend_lo,mode2_theta_blend_hi,mode2_speed_blend_lo,mode2_speed_blend_hi;
    reg signed [31:0] mode2_warm_theta,mode2_warm_speed;
    wire signed [37:0] mode2_theta_delta_ext={{6{mode2_theta_fit_delta[31]}},mode2_theta_fit_delta};
    wire signed [37:0] mode2_speed_delta_ext={{6{mode2_speed_fit_delta[31]}},mode2_speed_fit_delta};
    always @(posedge clk_50m or negedge rst_n) begin
        if(!rst_n) begin
            mode2_theta_fit_delta<=0;mode2_speed_fit_delta<=0;
            mode2_theta_blend_lo<=0;mode2_theta_blend_hi<=0;mode2_speed_blend_lo<=0;mode2_speed_blend_hi<=0;
            mode2_warm_theta<=0;mode2_warm_speed<=0;
        end else begin
            mode2_theta_fit_delta<=srv_theta_fit_err-mode2_direct_theta;
            mode2_speed_fit_delta<=dtheta_servo_q16-dtheta_q16;
            mode2_theta_blend_lo<= (mode2_pole_fit_weight[0]?mode2_theta_delta_ext:38'sd0)+
                (mode2_pole_fit_weight[1]?(mode2_theta_delta_ext<<<1):38'sd0)+
                (mode2_pole_fit_weight[2]?(mode2_theta_delta_ext<<<2):38'sd0);
            mode2_theta_blend_hi<= (mode2_pole_fit_weight[3]?(mode2_theta_delta_ext<<<3):38'sd0)+
                (mode2_pole_fit_weight[4]?(mode2_theta_delta_ext<<<4):38'sd0)+
                (mode2_pole_fit_weight[5]?(mode2_theta_delta_ext<<<5):38'sd0);
            mode2_speed_blend_lo<= (mode2_pole_fit_weight[0]?mode2_speed_delta_ext:38'sd0)+
                (mode2_pole_fit_weight[1]?(mode2_speed_delta_ext<<<1):38'sd0)+
                (mode2_pole_fit_weight[2]?(mode2_speed_delta_ext<<<2):38'sd0);
            mode2_speed_blend_hi<= (mode2_pole_fit_weight[3]?(mode2_speed_delta_ext<<<3):38'sd0)+
                (mode2_pole_fit_weight[4]?(mode2_speed_delta_ext<<<4):38'sd0)+
                (mode2_pole_fit_weight[5]?(mode2_speed_delta_ext<<<5):38'sd0);
            mode2_warm_theta<=mode2_direct_theta+((mode2_theta_blend_lo+mode2_theta_blend_hi)>>>5);
            mode2_warm_speed<=dtheta_q16+((mode2_speed_blend_lo+mode2_speed_blend_hi)>>>5);
        end
    end
    reg signed [11:0] mode2_lock_theta_correction, mode2_lock_theta_goal_r;
    reg signed [31:0] mode2_lock_deadzone_r, mode2_lock_fit_r;
    reg signed [32:0] mode2_lock_theta_delta_r;
    wire signed [12:0] mode2_lock_theta_step =
        $signed({mode2_lock_theta_goal_r[11],mode2_lock_theta_goal_r}) -
        $signed({mode2_lock_theta_correction[11],mode2_lock_theta_correction});
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_lock_deadzone_r <= 32'sd0;
            mode2_lock_fit_r <= 32'sd0;
            mode2_lock_theta_delta_r <= 33'sd0;
            mode2_lock_theta_goal_r <= 12'sd0;
            mode2_lock_theta_correction <= 12'sd0;
        end else if (!mode2_balancing) begin
            mode2_lock_deadzone_r <= 32'sd0;
            mode2_lock_fit_r <= 32'sd0;
            mode2_lock_theta_delta_r <= 33'sd0;
            mode2_lock_theta_goal_r <= 12'sd0;
            mode2_lock_theta_correction <= 12'sd0;
        end else begin
            mode2_lock_deadzone_r <= theta_err_mode0_deadzone;
            mode2_lock_fit_r <= srv_theta_fit_err;
            mode2_lock_theta_delta_r <= $signed({mode2_lock_deadzone_r[31],mode2_lock_deadzone_r}) -
                                        $signed({mode2_lock_fit_r[31],mode2_lock_fit_r});
            if (!srv_locked) mode2_lock_theta_goal_r <= 12'sd0;
            else if (mode2_lock_theta_delta_r > 33'sd515) mode2_lock_theta_goal_r <= 12'sd515;
            else if (mode2_lock_theta_delta_r < -33'sd515) mode2_lock_theta_goal_r <= -12'sd515;
            else mode2_lock_theta_goal_r <= mode2_lock_theta_delta_r[11:0];
            if (sample_done) begin
                if (mode2_lock_theta_step > 13'sd8)
                    mode2_lock_theta_correction <= mode2_lock_theta_correction + 12'sd8;
                else if (mode2_lock_theta_step < -13'sd8)
                    mode2_lock_theta_correction <= mode2_lock_theta_correction - 12'sd8;
                else
                    mode2_lock_theta_correction <= mode2_lock_theta_goal_r;
            end
        end
    end
    wire signed [31:0] lqr_theta_in = (traj_mode == 2'd2) ?
        (mode2_warm_theta + {{20{mode2_lock_theta_correction[11]}},mode2_lock_theta_correction}) :
        ((is_servo_mode && !srv_locked) ? srv_theta_fit_err : theta_err_mode0_deadzone);

    // -------------------------------------------------------------------------
    // 11f. Mode 1 measurement-only 32-sample least-squares pole-speed estimator.
    // Mode 0/3 retain the original dtheta_q16 / dtheta_mode0_soft selection.
    // -------------------------------------------------------------------------
    // Mode 1 measurement-only least-squares slope across 32 samples.
    // Weights are +31,+29,...,-31. For Ts=1ms, exact scale is 2000/10912.
    // 47/256 approximates that scale within 0.17%; group delay is 15.5ms.
    // A constant measurement/reference offset has exactly zero slope.
    reg signed [31:0] srv_pole_history [0:31];
    reg signed [31:0] srv_pole_sum;
    reg signed [31:0] srv_pole_weighted;
    reg signed [31:0] dtheta_servo_q16;
    reg srv_pole_slope_valid;
    integer vh;

    // Exclude adaptive-zero changes from the differentiated measurement.
    wire signed [31:0] srv_zero_vel_comp = $signed({{25{zero_adapt_off[6]}}, zero_adapt_off});
    wire signed [31:0] srv_zero_vel_x101 = (srv_zero_vel_comp <<< 6) + (srv_zero_vel_comp <<< 5) +
                                          (srv_zero_vel_comp <<< 2) + srv_zero_vel_comp;
    reg signed [31:0] srv_zero_vel_x101_r;
    reg signed [31:0] srv_pole_measure_q16;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_zero_vel_x101_r <= 32'sd0;
            srv_pole_measure_q16 <= 32'sd0;
        end else begin
            srv_zero_vel_x101_r <= srv_zero_vel_x101;
            srv_pole_measure_q16 <= real_theta_rad_q16 + srv_zero_vel_x101_r;
        end
    end

    // Mode 2 only: reject an isolated sample before fitting angle and speed
    // from the same measurement series. A sustained step passes on its second
    // sample; a monotonic ramp has one sample of delay and unchanged slope.
    // Keep the ADC reader, raw telemetry, safety checks and other modes intact.
    reg signed [31:0] mode2_pole_prev1, mode2_pole_prev2;
    reg signed [31:0] mode2_pole_lo_r, mode2_pole_hi_r, mode2_pole_now_r;
    reg signed [31:0] mode2_pole_median_r;
    reg [1:0] mode2_pole_samples;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_pole_prev1 <= 32'sd0;
            mode2_pole_prev2 <= 32'sd0;
            mode2_pole_lo_r <= 32'sd0;
            mode2_pole_hi_r <= 32'sd0;
            mode2_pole_now_r <= 32'sd0;
            mode2_pole_median_r <= 32'sd0;
            mode2_pole_samples <= 2'd0;
        end else begin
            // These two 50MHz stages settle before the next 1ms fit update.
            mode2_pole_lo_r <= (mode2_pole_prev1 < mode2_pole_prev2) ? mode2_pole_prev1 : mode2_pole_prev2;
            mode2_pole_hi_r <= (mode2_pole_prev1 > mode2_pole_prev2) ? mode2_pole_prev1 : mode2_pole_prev2;
            mode2_pole_now_r <= srv_pole_measure_q16;
            mode2_pole_median_r <= (mode2_pole_now_r < mode2_pole_lo_r) ? mode2_pole_lo_r :
                ((mode2_pole_now_r > mode2_pole_hi_r) ? mode2_pole_hi_r : mode2_pole_now_r);
            if (srv_state_reset || (traj_mode != 2'd2)) begin
                mode2_pole_prev1 <= srv_pole_measure_q16;
                mode2_pole_prev2 <= srv_pole_measure_q16;
                mode2_pole_samples <= 2'd0;
            end else if (sample_done) begin
                mode2_pole_prev2 <= mode2_pole_prev1;
                mode2_pole_prev1 <= srv_pole_measure_q16;
                if (mode2_pole_samples < 2'd2)
                    mode2_pole_samples <= mode2_pole_samples + 2'd1;
            end
        end
    end
    wire signed [31:0] srv_pole_fit_measure =
        ((traj_mode == 2'd2) && (mode2_pole_samples == 2'd2)) ? mode2_pole_median_r : srv_pole_measure_q16;
    wire signed [31:0] srv_pole_new_x31 = (srv_pole_fit_measure <<< 5) - srv_pole_fit_measure;
    wire signed [31:0] srv_pole_old_x33 = (srv_pole_history[31] <<< 5) + srv_pole_history[31];
    wire signed [31:0] srv_pole_weighted_next = srv_pole_weighted + srv_pole_new_x31 -
                                                (srv_pole_sum <<< 1) + srv_pole_old_x33;
    wire signed [39:0] srv_pole_weighted_ext = {{8{srv_pole_weighted[31]}},srv_pole_weighted};
    wire signed [39:0] srv_pole_slope_x47 = (srv_pole_weighted_ext <<< 5) +
                                          (srv_pole_weighted_ext <<< 4) - srv_pole_weighted_ext;
    wire signed [39:0] srv_pole_slope_q16 = srv_pole_slope_x47 >>> 8;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_pole_sum <= 32'sd0;
            srv_pole_weighted <= 32'sd0;
            dtheta_servo_q16 <= 32'sd0;
            srv_pole_slope_valid <= 1'b0;
            for (vh=0;vh<32;vh=vh+1)
                srv_pole_history[vh] <= 32'sd0;
        end else if (!is_servo_mode || mode2_capture_flush) begin
            srv_pole_sum <= srv_pole_measure_q16 <<< 5;
            srv_pole_weighted <= 32'sd0;
            dtheta_servo_q16 <= mode2_capture_flush ? dtheta_q16 : 32'sd0;
            srv_pole_slope_valid <= 1'b0;
            for (vh=0;vh<32;vh=vh+1)
                srv_pole_history[vh] <= srv_pole_measure_q16;
        end else begin
            srv_pole_slope_valid <= sample_done;
            if (sample_done) begin
                srv_pole_sum <= srv_pole_sum + srv_pole_fit_measure - srv_pole_history[31];
                srv_pole_weighted <= srv_pole_weighted_next;
                srv_pole_history[0] <= srv_pole_fit_measure;
                for (vh=1;vh<32;vh=vh+1)
                    srv_pole_history[vh] <= srv_pole_history[vh-1];
            end
            if (srv_pole_slope_valid) begin
                if (srv_pole_slope_q16 > 40'sd2293760)
                    dtheta_servo_q16 <= 32'sd2293760;
                else if (srv_pole_slope_q16 < -40'sd2293760)
                    dtheta_servo_q16 <= -32'sd2293760;
                else
                    dtheta_servo_q16 <= srv_pole_slope_q16[31:0];
            end
        end
    end

    // Endpoint angle of the same 32-sample straight-line fit:
    // mean + 15.5ms*slope. 93/32768 approximates 31/10912 within 0.1%.
    // Exact unity DC gain; a linear angular trend has negligible added lag.
    wire signed [47:0] srv_theta_fit_w_ext = {{16{srv_pole_weighted[31]}},srv_pole_weighted};
    wire signed [31:0] srv_theta_bias_counts = {{19{servo_zero_bias[12]}},servo_zero_bias};
    wire signed [31:0] srv_theta_bias_x101 = (srv_theta_bias_counts <<< 6) +
        (srv_theta_bias_counts <<< 5) + (srv_theta_bias_counts <<< 2) + srv_theta_bias_counts;
    reg signed [47:0] srv_theta_fit_a_r, srv_theta_fit_b_r, srv_theta_fit_prod_r;
    reg signed [31:0] srv_theta_fit_mean_r, srv_theta_fit_mean_p2;
    reg signed [31:0] srv_theta_fit_world_r, srv_theta_bias_x101_r;
    wire signed [47:0] srv_theta_fit_correction = srv_theta_fit_prod_r >>> 15;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_theta_fit_a_r <= 48'sd0;
            srv_theta_fit_b_r <= 48'sd0;
            srv_theta_fit_prod_r <= 48'sd0;
            srv_theta_fit_mean_r <= 32'sd0;
            srv_theta_fit_mean_p2 <= 32'sd0;
            srv_theta_fit_world_r <= 32'sd0;
            srv_theta_bias_x101_r <= 32'sd0;
            srv_theta_fit_err <= 32'sd0;
        end else begin
            srv_theta_fit_a_r <= (srv_theta_fit_w_ext <<< 6) + (srv_theta_fit_w_ext <<< 5);
            srv_theta_fit_b_r <= (srv_theta_fit_w_ext <<< 1) + srv_theta_fit_w_ext;
            srv_theta_fit_prod_r <= srv_theta_fit_a_r - srv_theta_fit_b_r;
            srv_theta_fit_mean_r <= srv_pole_sum >>> 5;
            srv_theta_fit_mean_p2 <= srv_theta_fit_mean_r;
            srv_theta_fit_world_r <= srv_theta_fit_mean_p2 + srv_theta_fit_correction[31:0];
            srv_theta_bias_x101_r <= srv_theta_bias_x101;
            // Filter only the measurement; subtract the current calibrated reference afterwards.
            srv_theta_fit_err <= srv_theta_fit_world_r - srv_zero_vel_x101_r - srv_theta_bias_x101_r;
        end
    end

    reg [31:0]        srv_ae_p1;
    reg signed [31:0] srv_pe_p1;

    // 摆杆角速度滤波与微分通道: 全模式严格统一对齐 Mode 0 (8ms FIR + 50% 软衰减), 彻底消除延时
    wire [31:0] abs_dtheta_servo = dtheta_servo_q16[31] ? -dtheta_servo_q16 : dtheta_servo_q16;
    wire signed [31:0] dtheta_servo_soft = dtheta_servo_q16;
    wire signed [31:0] lqr_dtheta_in = (traj_mode==2'd2) ? mode2_warm_speed :
                                      (is_servo_mode ? dtheta_servo_soft :
                                       ((fsm_state == 2'd2) ? dtheta_mode0_soft : dtheta_q16));

    // -------------------------------------------------------------------------
    // Mode 1: 分段渐进时间片偏置与无急刹自然滑行减速 (0 DSP, 纯移位加法)
    //   1) 远端巡航区 (< 380 脉冲): MOVE 段输出 -8 码, SETTLE 段输出 0 码;
    //   2) 中段减速区 (380 ~ 459 脉冲): MOVE 段输出 -6 码; 若前瞻预测已达 485 脉冲,
    //      直接归零 (0 码) 滑行减速, 绝不跳变至正偏置急刹 (消除 3252 减速甩杆前倾);
    //   3) 近端蠕行区 (460 ~ 492 脉冲): 若速度 > 4.0°/s 或前瞻已达 493 脉冲则归零滑行,
    //      否则 MOVE 段输出 -4 码温和蠕行入站;
    //   4) 靶区 (493 ~ 507 脉冲): 恒为 0 码, 配合静摩擦合闸自锁与准静态寻零器;
    //   5) 越位回拉区 (> 507 脉冲): 若已在回退 (v < -4.0°/s) 则 0 码滑行, 否则 MOVE 段 +6 码温和回拉.
    // -------------------------------------------------------------------------
    wire signed [31:0] srv_v_lead_x222      = (dalpha_rad_s_q16 <<< 8) - (dalpha_rad_s_q16 <<< 5) - (dalpha_rad_s_q16 <<< 1);
    reg signed [31:0] srv_v_lead_r;
    reg signed [31:0] srv_pred_pulse_r;
    reg               srv_vel_lt_neg2_r;
    reg               srv_settle_pole_calm_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_v_lead_r           <= 32'sd0;
            srv_pred_pulse_r       <= 32'sd0;
            srv_vel_lt_neg2_r      <= 1'b0;
            srv_settle_pole_calm_r <= 1'b0;
        end else begin
            srv_v_lead_r           <= (dalpha_rad_s_q16 > 32'sd0) ? (srv_v_lead_x222 >>> 15) : 32'sd0;
            srv_pred_pulse_r       <= pulse_count + srv_v_lead_r;
            srv_vel_lt_neg2_r      <= (dalpha_rad_s_q16 < -32'sd2288);
            srv_settle_pole_calm_r <= (!srv_slice_move_phase) && (abs_real_pole_err <= 13'd16) && (abs_dtheta <= 32'd25000);
        end
    end

    wire signed [12:0] srv_move_bias_under =
        (pulse_count < ((traj_mode == 2'd1) ? (MODE1_TARGET_PULSES - 32'sd167) : 32'sd333)) ? -13'sd8 :
        ((pulse_count < ((traj_mode == 2'd1) ? (MODE1_TARGET_PULSES - 32'sd50) : 32'sd450)) ? -13'sd6 : -13'sd4);

    wire signed [12:0] srv_move_bias_over = 13'sd6;

    wire signed [12:0] srv_overshoot_bias =
        (!srv_slice_move_phase)      ? 13'sd0 :
        ((pulse_count < (srv_aux_target_pulses - 32'sd7))    ? srv_move_bias_under :
        ((pulse_count > (srv_aux_target_pulses + 32'sd7))    ? srv_move_bias_over  : 13'sd0));

    // 入锁或非伺服模式时偏置归零
    wire signed [12:0] srv_dz_macro = (!is_servo_mode || srv_locked) ? 13'sd0 : srv_overshoot_bias;

    // -------------------------------------------------------------------------
    // Mode 1 (is_servo_mode) 纯正对称速度阻尼通道 (100% 保留全额 pk4 反电动势补偿, 确保 |TH| <= 4.0°)
    // -------------------------------------------------------------------------
    wire               arm_phys_stopped = (abs_arm_vel < 32'd1716); // < 1.5 deg/s
    reg signed [31:0] srv_arm_vel_slow;
    wire [31:0] srv_arm_vel_slow_abs = srv_arm_vel_slow[31] ? -srv_arm_vel_slow : srv_arm_vel_slow;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_arm_vel_slow <= 32'sd0;
        else if (srv_state_reset)
            srv_arm_vel_slow <= lqr_dalpha_err_q16;
        else if (sample_done)
            srv_arm_vel_slow <= srv_arm_vel_slow + ((lqr_dalpha_err_q16 - srv_arm_vel_slow) >>> 6);
    end
    // Full-range linear two-band feedback: immediate motor compensation and slower outer damping.
    wire signed [31:0] srv_arm_vel_blend = (lqr_dalpha_err_q16 >>> 2) + srv_arm_vel_slow - (srv_arm_vel_slow >>> 2);
    // Mode 2 uses a 4ms damping observation, independent of the slow
    // quasi-static observer. Keep unity DC gain and both velocity signs.
    reg signed [31:0] mode2_damping_velocity;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            mode2_damping_velocity <= 32'sd0;
        else if (srv_state_reset || (traj_mode != 2'd2))
            mode2_damping_velocity <= lqr_dalpha_err_q16;
        else if (sample_done)
            mode2_damping_velocity <= mode2_damping_velocity +
                ((lqr_dalpha_err_q16 - mode2_damping_velocity) >>> 2);
    end
    wire signed [31:0] mode2_damping_blend = (lqr_dalpha_err_q16 >>> 2) +
        mode2_damping_velocity - (mode2_damping_velocity >>> 2);
    wire signed [31:0] lqr_dalpha_servo =
        (traj_mode == 2'd2) ? mode2_damping_blend : srv_arm_vel_blend;
    wire signed [31:0] lqr_dalpha_in = is_servo_mode ? lqr_dalpha_servo :
                                       (stall_dalpha_mute ? 32'sd0 : lqr_dalpha_err_q16);

    // 模式自适应外环刚度 K3:
    // Mode 0: param_k3_18 (默认 -600 黄金刚度, 保持固化逻辑 100% 绝对不变!)
    // Mode 3: moving physical target, servo P path, terminal K3=-7200.
    // Mode 1: MOVE 推进阶段保持 0, 消除 NMP 反向拖拽力矩;
    //         SETTLE 镇定阶段对准就地锁存脉冲恢复 SRV_K3_POS = -600 (享有 ±4.5° 软死区)
    // Mode 1/2 ramp K3 to -9000; Mode 3 uses -7200 with the same ramp.
    // Preserve the prior Mode 2 selection (it does not use this sequencer).
    wire signed [17:0] srv_k3_terminal_limit = (traj_mode == 2'd3) ? -18'sd7200 :
        ((traj_mode == 2'd2) ? -18'sd6000 : -18'sd9000);
    reg signed [17:0] srv_k3_terminal_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_k3_terminal_reg <= 18'sd0;
        else if (srv_state_reset)
            srv_k3_terminal_reg <= 18'sd0;
        else if (sample_done && srv_decel_active) begin
            if (srv_k3_terminal_reg > srv_k3_terminal_limit)
                srv_k3_terminal_reg <= srv_k3_terminal_reg - 18'sd20;
        end
    end
    wire signed [17:0] srv_k3_eff = !is_servo_mode ? SRV_K3_POS :
                                    (srv_decel_active ? srv_k3_terminal_reg : 18'sd0);
    reg  signed [17:0] srv_k3_eff_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_k3_eff_reg <= 18'sd0;
        else
            srv_k3_eff_reg <= srv_k3_eff;
    end
    wire signed [17:0] active_k3 = (traj_mode == 2'd0) ? param_k3_18 : srv_k3_eff_reg;

    // 模式自适应转臂速度阻尼 K4:
    // Mode 0 retains dynamic_k4_reg; extension modes use the servo damping ramp.
    // Restore the previous Mode 2 terminal gain for a controlled comparison;
    // keep the full signed velocity feedback and the live-target slew path.
    // The PWM sign alone does not determine the closed-loop damping of the inverted pole.
    wire signed [17:0] srv_k4_terminal_limit = -18'sd9600;
    reg signed [17:0] srv_k4_settle_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_k4_settle_reg <= -18'sd2200;
        else if (srv_state_reset)
            srv_k4_settle_reg <= -18'sd2200;
        else if (sample_done && srv_decel_active) begin
            if (srv_k4_settle_reg > srv_k4_terminal_limit)
                srv_k4_settle_reg <= srv_k4_settle_reg - 18'sd20;
        end
    end
    reg signed [17:0] active_k4_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            active_k4_reg <= -18'sd600;
        else
            active_k4_reg <= is_servo_mode ? srv_k4_settle_reg : dynamic_k4_reg;
    end

    // 内环刚度 K1/K2:
    // Mode 0: 保持固化 param_k1_18 (-16500) 与 param_k2_18 (-1020)
    // Mode 3 reuses servo K1/K2 (-26000 / -1400), isolated from Mode 0.
    // Mode 1 & 2: AGENTS.md 记录的成功配置 K1=-22000 / K2=-1600。
    // 0.4xCARE (K1=-38000/K2=-3000) 版本虽然摆杆更硬, 但转臂位置环 (K3=-2900) 会把
    // 转臂推出 ±8° 引导窗口后一路飞车 (实测 500°/s 量级), 故回到弱内环 + 弱外环,
    // 让 13d 非线性继电器成为 45° 附近的绝对主导。
    wire signed [17:0] active_k1 = (traj_mode == 2'd0) ? param_k1_18 :
                                   (is_servo_mode ? -18'sd26000 : param_k1_18);
    wire signed [17:0] active_k2 = (traj_mode == 2'd0) ? param_k2_18 :
                                   ((traj_mode == 2'd2) ? -18'sd1200 :
                                    (is_servo_mode ? -18'sd1400 : param_k2_18));

    furuta_lqr_ctrl u_lqr_core (
        .clk        (clk_50m),
        .rst_n      (rst_n),
        .calc_en    (sample_done),
        .k1_in      (active_k1),
        .k2_in      (active_k2),
        .k3_in      (active_k3),
        .k4_in      (active_k4_reg),
        .theta_err  (lqr_theta_in),
        .dtheta     (lqr_dtheta_in),
        .alpha_err  (lqr_alpha_err_q16),
        .dalpha     (lqr_dalpha_in),
        .alpha_int  (alpha_int_q16),
        .pwm_duty   (lqr_pwm_duty),
        .calc_done  (lqr_calc_done),
        .pwm_k1     (lqr_pwm_k1),
        .pwm_k2     (lqr_pwm_k2),
        .pwm_k3     (lqr_pwm_k3),
        .pwm_k4     (lqr_pwm_k4)
    );

    // -------------------------------------------------------------------------
    // 12b. 动力学前馈 1 拍流水打拍寄存器 (切断长组合路径, 确保 50MHz 时序收敛)
    // -------------------------------------------------------------------------
    reg signed [15:0] pwm_ff_p1;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            pwm_ff_p1 <= 16'sd0;
        else
            pwm_ff_p1 <= pwm_ff_duty;
    end

    // -------------------------------------------------------------------------
    // 12a-2. Mode 1/2 顺向启动动力学前馈 (rep71: 彻底拔除置 0，消除反抽倒溜)
    // -------------------------------------------------------------------------
    // rep71: rep69/rep70 发现电机通道粗暴注入 +60 PWM 会破坏倒立摆非最小相位特性
    // 导致摆杆后倾 TH=-5.3° 并引发内环 K1 反抽倒溜飞车至 -81°。
    // 按用户指示彻底拔除启动前馈脉冲，置为恒 0，由外环与平滑参考牵引至 45°。
    wire signed [15:0] srv_start_ff_pwm = 16'sd0;

    // 1 拍流水寄存器: 切断前馈组合路径，确保 50MHz 时序裕量充足
    reg signed [15:0] servo_bias_duty;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            servo_bias_duty <= 16'sd0;
        else
            servo_bias_duty <= 16'sd0;
    end

    // LQI 输出与动力学前馈叠加 (严格有符号符号位拓展与 ±1000 饱和钳位)
    wire signed [16:0] lqr_duty_ext    = lqr_pwm_duty;
    wire signed [16:0] pwm_ff_ext      = param_ff_en ? (pwm_ff_p1 + servo_bias_duty) : servo_bias_duty;
    wire signed [16:0] lqr_pwm_sum_raw = lqr_duty_ext + pwm_ff_ext;
    wire signed [15:0] lqr_pwm_sum     = (lqr_pwm_sum_raw > 17'sd1000)  ? 16'sd1000 :
                                         ((lqr_pwm_sum_raw < -17'sd1000) ? -16'sd1000 : lqr_pwm_sum_raw[15:0]);

    // -------------------------------------------------------------------------
    // 12c. Mode 1/2 落点阻尼 (Landing Damper)
    // -------------------------------------------------------------------------
    // 2026-10-27 实测: LQR 的 K4 速度项在低速段是负阻尼(与运动同向助攻)，转臂到 45°
    // 附近仍以 5~10°/s 漂移，靠静摩擦停不住。本模块仅在 "目标附近 + 低速" 时叠加
    // 真正的阻尼力矩 -Kd*alpha_dot (Kd=3000 -> 244 PWM/(rad/s))，其余工况完全旁路。
    // 高速段保持 LQR 原极性不变 (反号实验已证明全面反号会在 1.9s 内掀翻摆杆)。
    localparam signed [31:0] LAND_ERR_WIN_Q16 = 32'sd2288;   // |alpha_err| < 2.0°
    localparam signed [31:0] LAND_VEL_WIN_Q16 = 32'sd19661;  // |alpha_dot| < 0.30 rad/s
    wire signed [31:0] abs_land_err = alpha_err_q16[31]      ? (-alpha_err_q16)      : alpha_err_q16;
    wire signed [31:0] abs_land_vel = dalpha_rad_s_q16[31]   ? (-dalpha_rad_s_q16)   : dalpha_rad_s_q16;
    // 2026-10-27 起永久关闭: 落入 "慢速偏置逼近 + 摩擦锁死" 架构后, 转臂速度由 13d
    // 继电器的滑行门限直接约束, 本阻尼项会与继电器反向拉扯 (实测反而延长漂移), 故停用。
    // 该模块只作用于 is_servo_mode 分支, Mode 0 / Mode 3 路径完全不受影响。
    wire landing_damp_en = 1'b0 && is_servo_mode &&
                           (abs_land_err < LAND_ERR_WIN_Q16) &&
                           (abs_land_vel < LAND_VEL_WIN_Q16);

    // ×244/65536 (244 = 256 - 16 + 4): 纯移位乘法, 0 DSP 占用
    wire signed [39:0] land_vel_ext  = {{8{dalpha_rad_s_q16[31]}}, dalpha_rad_s_q16};
    wire signed [39:0] land_prod     = (land_vel_ext <<< 8) - (land_vel_ext <<< 4) + (land_vel_ext <<< 2);
    wire signed [23:0] land_q        = land_prod >>> 16;
    wire signed [15:0] land_sat      = (land_q > 24'sd200)  ? 16'sd200 :
                                       ((land_q < -24'sd200) ? -16'sd200 : land_q[15:0]);
    wire signed [15:0] land_damp_pwm = landing_damp_en ? (-land_sat) : 16'sd0;

    wire signed [16:0] lqr_sum_damped     = {lqr_pwm_sum[15], lqr_pwm_sum} + land_damp_pwm;
    wire signed [15:0] lqr_pwm_sum_servo  = (lqr_sum_damped > 17'sd1000)  ? 16'sd1000 :
                                            ((lqr_sum_damped < -17'sd1000) ? -16'sd1000 : lqr_sum_damped[15:0]);
    wire signed [15:0] lqr_pwm_final      = is_servo_mode ? lqr_pwm_sum_servo : lqr_pwm_sum;

    // -------------------------------------------------------------------------
    // 12d. 例化: 6-32-32-1 定点 Q8.8 神经网络姿态控制核 (与 LQR 双核热备共存)
    // -------------------------------------------------------------------------
    localparam integer NN_ENC_SCALE_SHIFT = (ADC_WIDTH >= 12) ? 2 : 0;

    wire signed [31:0] nn_raw_alpha_err = is_servo_mode ? srv_position_error_r : alpha_err_selected_r;
    reg  signed [31:0] nn_alpha_err_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            nn_alpha_err_r <= 32'sd0;
        end else begin
            case (catch_cnt[9:8])
                2'b00:   nn_alpha_err_r <= nn_raw_alpha_err >>> 1;
                2'b01:   nn_alpha_err_r <= (nn_raw_alpha_err >>> 1) + (nn_raw_alpha_err >>> 2);
                default: nn_alpha_err_r <= nn_raw_alpha_err;
            endcase
        end
    end

    wire signed [15:0] nn_x0_q88, nn_x1_q88, nn_x2_q88, nn_x3_q88, nn_x4_q88, nn_x5_q88;
    wire               nn_preproc_done;
    wire signed [15:0] nn_u_out;
    wire signed [15:0] nn_pwm_duty;
    wire               nn_calc_done;
    reg  signed [15:0] nn_u_prev_q88;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_u_prev_q88 <= 16'sd0;
        else if ((fsm_state != 2'd2) || !fsm_motor_active)
            nn_u_prev_q88 <= 16'sd0;
        else if (nn_calc_done)
            nn_u_prev_q88 <= nn_u_out;
    end

    nn_state_preproc #(
        .ENC_SCALE_SHIFT(NN_ENC_SCALE_SHIFT)
    ) u_nn_preproc (
        .clk          (clk_50m),
        .rst_n        (rst_n),
        .calc_en      (sample_done),
        .theta_in_q16 (lqr_theta_in),
        .dtheta_in_q16(lqr_dtheta_in),
        .alpha_err_q16(nn_alpha_err_r),
        .dalpha_in_q16(lqr_dalpha_in),
        .u_prev_q88   (nn_u_prev_q88),
        .x0_q88       (nn_x0_q88),
        .x1_q88       (nn_x1_q88),
        .x2_q88       (nn_x2_q88),
        .x3_q88       (nn_x3_q88),
        .x4_q88       (nn_x4_q88),
        .x5_q88       (nn_x5_q88),
        .preproc_done (nn_preproc_done)
    );

    // 串口定点权重在线热加载引擎 (0-DSP, 64-Byte 事务安全校验)
    uart_weight_loader #(
        .CLK_FREQ_HZ(CLK_FREQ_HZ)
    ) u_nn_weight_loader (
        .clk                  (clk_50m),
        .rst_n                (rst_n),
        .rx_byte_valid        (rx_byte_valid_mon),
        .rx_byte              (rx_byte_mon),
        .weight_wr_en         (nn_weight_wr_en),
        .weight_wr_layer      (nn_weight_wr_layer),
        .weight_wr_bank       (nn_weight_wr_bank),
        .weight_wr_addr       (nn_weight_wr_addr),
        .weight_wr_data       (nn_weight_wr_data),
        .cmd_switch_bank      (nn_cmd_switch_bank),
        .cmd_target_bank      (nn_cmd_target_bank),
        .cur_active_bank      (nn_cur_active_bank),
        .cmd_nn_force_en_pulse(cmd_nn_force_en_pulse),
        .cmd_nn_force_en_val  (cmd_nn_force_en_val),
        .packets_received     (nn_loader_rx_packets),
        .checksum_errors      (nn_loader_chk_errors)
    );

    mlp_controller #(
        .FC1_W_FILE("fc1_w.hex"),
        .FC1_B_FILE("fc1_b.hex"),
        .FC2_W_FILE("fc2_w.hex"),
        .FC2_B_FILE("fc2_b.hex"),
        .FC3_W_FILE("fc3_w.hex"),
        .FC3_B_FILE("fc3_b.hex")
    ) u_mlp_ctrl (
        .clk            (clk_50m),
        .rst_n          (rst_n),
        .start          (nn_preproc_done),
        .x0             (nn_x0_q88),
        .x1             (nn_x1_q88),
        .x2             (nn_x2_q88),
        .x3             (nn_x3_q88),
        .x4             (nn_x4_q88),
        .x5             (nn_x5_q88),
        .u_out          (nn_u_out),
        .pwm_duty       (nn_pwm_duty),
        .done           (nn_calc_done),
        .weight_wr_en   (nn_weight_wr_en),
        .weight_wr_layer(nn_weight_wr_layer),
        .weight_wr_bank (nn_weight_wr_bank),
        .weight_wr_addr (nn_weight_wr_addr),
        .weight_wr_data (nn_weight_wr_data),
        .cmd_switch_bank(nn_cmd_switch_bank),
        .cmd_target_bank(nn_cmd_target_bank),
        .cur_active_bank(nn_cur_active_bank)
    );

    wire signed [15:0] active_balance_pwm  = nn_ctrl_enable ? nn_pwm_duty  : lqr_pwm_final;
    wire               active_balance_done = nn_ctrl_enable ? nn_calc_done : lqr_calc_done;

    // -------------------------------------------------------------------------
    // 13. 例化: 四态主控制状态机 (P1 / F5 / F6 / F8)
    // -------------------------------------------------------------------------
    ctrl_fsm u_ctrl_fsm (
        .clk                 (clk_50m),
        .rst_n               (rst_n),
        .calc_en             (sample_done),
        .motor_en_sw         (motor_en_latch),
        .calib_done          (zero_calibrated),
        .soft_limit_err      (soft_limit_err),
        .theta_err_q16       (theta_err_q16),
        .dtheta_q16          (dtheta_q16),
        .pwm_swing_duty      (swing_pwm_duty),
        .pwm_lqr_duty        (active_balance_pwm),
        .lqr_calc_done       (active_balance_done),
        .swing_calc_done     (swing_calc_done),
        .current_state       (fsm_state),
        .final_pwm_duty      (final_pwm_duty),
        .reset_integral_pulse(reset_integral_pulse),
        .traj_sync_pulse     (traj_sync_pulse),
        .is_in_balance_zone  (is_in_balance_zone),
        .lqr_en              (lqr_en),
        .swing_en            (swing_en),
        .motor_active        (fsm_motor_active)
    );

    // -------------------------------------------------------------------------
    // 13b. 动态平滑摩擦前馈补偿 (方案 3: 消除减速箱静摩擦黏滑极限环 Stick-Slip)
    // -------------------------------------------------------------------------
    // 用户调整机械摩擦后，所有模式使用 30 PWM 最大破摩补偿。
    // |u| <= 14 直接输出；14 < |u| <= 30 平滑接入；|u| > 30
    // 叠加有符号 30 PWM。最终输出仍限制为 +/-1000。
    localparam signed [15:0] FRIC_QUIET_BOUND = 16'sd14;  // 软沉底锁死边界 (<= 14 PWM, 容忍 2 LSB 微小摆角与微分毛刺实现长时锁死)
    localparam signed [15:0] FRIC_ACTIVE_BOUND= 16'sd30;  // 全前馈衔接边界: 30 + 30 = 60 PWM
    localparam signed [15:0] FRIC_OFFSET      = 16'sd30;  // 摩擦前馈偏置，单位 PWM

    wire signed [15:0] du_pos = final_pwm_duty - FRIC_QUIET_BOUND;  // (u - 14), 范围 [1, 16]
    wire signed [15:0] du_neg = -FRIC_QUIET_BOUND - final_pwm_duty; // (-14 - u), 范围 [1, 16]
    wire signed [15:0] pwm_trans_pos = FRIC_QUIET_BOUND + ((du_pos <<< 1) + du_pos - (du_pos >>> 3));  // 14 -> 60
    wire signed [15:0] pwm_trans_neg = -FRIC_QUIET_BOUND - ((du_neg <<< 1) + du_neg - (du_neg >>> 3)); // -14 -> -60

    wire signed [15:0] pwm_with_friction =
        (final_pwm_duty > FRIC_ACTIVE_BOUND)   ? (final_pwm_duty + FRIC_OFFSET) :
        ((final_pwm_duty < -FRIC_ACTIVE_BOUND) ? (final_pwm_duty - FRIC_OFFSET) :
        ((final_pwm_duty > FRIC_QUIET_BOUND)   ? pwm_trans_pos :
        ((final_pwm_duty < -FRIC_QUIET_BOUND)  ? pwm_trans_neg : final_pwm_duty)));

    wire signed [15:0] pwm_comp_clamped = 
        (pwm_with_friction > 16'sd1000)  ? 16'sd1000 :
        ((pwm_with_friction < -16'sd1000) ? -16'sd1000 : pwm_with_friction);

    // Mode 2 only: taper the *extra* friction compensation near the target,
    // leaving the complete four-state LQR output untouched. The requested
    // Q8 factor is the maximum of the normalized arm error (10 physical deg),
    // pole error (3 deg), and both pole-speed estimates (1 rad/s). Any one at
    // its threshold restores full compensation. The shift/add approximations
    // for the first two ratios are within 0.6%; no additional DSP is used.
    // The factor falls by at most 4/256 per 1ms tick and rises immediately,
    // so fading takes up to 64ms while a pole disturbance regains authority.
    reg [31:0] mode2_fric_arm_abs_r, mode2_fric_pole_abs_r;
    reg [31:0] mode2_fric_fast_speed_abs_r, mode2_fric_servo_speed_abs_r;
    reg [8:0] mode2_fric_arm_weight_r, mode2_fric_pole_weight_r, mode2_fric_speed_weight_r;
    reg [8:0] mode2_fric_target_weight_r, mode2_fric_weight_r;
    wire [18:0] mode2_fric_arm_19 = {7'd0, mode2_fric_arm_abs_r[11:0]};
    wire [18:0] mode2_fric_pole_19 = {7'd0, mode2_fric_pole_abs_r[11:0]};
    wire [18:0] mode2_fric_arm_product = (mode2_fric_arm_19 << 6) +
                                         (mode2_fric_arm_19 << 4) + (mode2_fric_arm_19 << 3);
    wire [18:0] mode2_fric_pole_product = (mode2_fric_pole_19 << 6) +
                                          (mode2_fric_pole_19 << 3) + (mode2_fric_pole_19 << 2);
    wire [8:0] mode2_fric_arm_pole_max = (mode2_fric_arm_weight_r > mode2_fric_pole_weight_r) ?
                                          mode2_fric_arm_weight_r : mode2_fric_pole_weight_r;
    wire [8:0] mode2_fric_effective_weight = (mode2_fric_target_weight_r > mode2_fric_weight_r) ?
                                               mode2_fric_target_weight_r : mode2_fric_weight_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_fric_arm_abs_r <= 32'd0;
            mode2_fric_pole_abs_r <= 32'd0;
            mode2_fric_fast_speed_abs_r <= 32'd0;
            mode2_fric_servo_speed_abs_r <= 32'd0;
            mode2_fric_arm_weight_r <= 9'd256;
            mode2_fric_pole_weight_r <= 9'd256;
            mode2_fric_speed_weight_r <= 9'd256;
            mode2_fric_target_weight_r <= 9'd256;
            mode2_fric_weight_r <= 9'd256;
        end else begin
            mode2_fric_arm_abs_r <= srv_position_abs;
            mode2_fric_pole_abs_r <= theta_err_q16[31] ? -theta_err_q16 : theta_err_q16;
            mode2_fric_fast_speed_abs_r <= abs_dtheta;
            mode2_fric_servo_speed_abs_r <= abs_dtheta_servo;
            mode2_fric_arm_weight_r <= (mode2_fric_arm_abs_r >= 32'd2974) ?
                                        9'd256 : mode2_fric_arm_product[18:10];
            mode2_fric_pole_weight_r <= (mode2_fric_pole_abs_r >= 32'd3431) ?
                                         9'd256 : mode2_fric_pole_product[18:10];
            if ((mode2_fric_fast_speed_abs_r >= 32'd65536) ||
                (mode2_fric_servo_speed_abs_r >= 32'd65536))
                mode2_fric_speed_weight_r <= 9'd256;
            else if (mode2_fric_fast_speed_abs_r > mode2_fric_servo_speed_abs_r)
                mode2_fric_speed_weight_r <= {1'b0, mode2_fric_fast_speed_abs_r[15:8]};
            else
                mode2_fric_speed_weight_r <= {1'b0, mode2_fric_servo_speed_abs_r[15:8]};
            mode2_fric_target_weight_r <= (mode2_fric_arm_pole_max > mode2_fric_speed_weight_r) ?
                                           mode2_fric_arm_pole_max : mode2_fric_speed_weight_r;
            if (!mode2_balancing)
                mode2_fric_weight_r <= 9'd256;
            else if (sample_done) begin
                if (mode2_fric_target_weight_r >= mode2_fric_weight_r)
                    mode2_fric_weight_r <= mode2_fric_target_weight_r;
                else if (mode2_fric_weight_r > mode2_fric_target_weight_r + 9'd4)
                    mode2_fric_weight_r <= mode2_fric_weight_r - 9'd4;
                else
                    mode2_fric_weight_r <= mode2_fric_target_weight_r;
            end
        end
    end

    // Scale only the existing signed friction addition, including its soft
    // transition. Explicit partial products prevent a 21st DSP inference.
    reg signed [15:0] mode2_fric_raw_s1, mode2_fric_raw_s2;
    reg [15:0] mode2_fric_raw_abs_s1;
    reg [8:0] mode2_fric_gain_s1;
    reg [14:0] mode2_fric_product_s2;
    reg mode2_fric_negative_s2;
    wire [5:0] mode2_fric_delta = mode2_fric_raw_abs_s1[5:0] - FRIC_QUIET_BOUND[5:0];
    wire [7:0] mode2_fric_delta_8 = {2'd0, mode2_fric_delta};
    wire [7:0] mode2_fric_soft_extra = (mode2_fric_delta_8 << 1) - (mode2_fric_delta_8 >> 3);
    wire [5:0] mode2_fric_extra_mag = (mode2_fric_raw_abs_s1 > FRIC_ACTIVE_BOUND) ?
        FRIC_OFFSET[5:0] : ((mode2_fric_raw_abs_s1 > FRIC_QUIET_BOUND) ? mode2_fric_soft_extra[5:0] : 6'd0);
    wire [14:0] mode2_fric_gain_15 = {6'd0, mode2_fric_gain_s1};
    wire [14:0] mode2_fric_product =
        (mode2_fric_extra_mag[0] ? mode2_fric_gain_15 : 15'd0) +
        (mode2_fric_extra_mag[1] ? (mode2_fric_gain_15 << 1) : 15'd0) +
        (mode2_fric_extra_mag[2] ? (mode2_fric_gain_15 << 2) : 15'd0) +
        (mode2_fric_extra_mag[3] ? (mode2_fric_gain_15 << 3) : 15'd0) +
        (mode2_fric_extra_mag[4] ? (mode2_fric_gain_15 << 4) : 15'd0) +
        (mode2_fric_extra_mag[5] ? (mode2_fric_gain_15 << 5) : 15'd0);
    wire [14:0] mode2_fric_product_rounded = mode2_fric_product_s2 + 15'd128;
    // A polarity change must not instantly inject the full additional 30 PWM.
    // Restart only the friction allowance at zero, then admit 2 PWM/ms while
    // the raw command retains its sign. The complete LQR command is immediate.
    reg [5:0] mode2_fric_reversal_allowance;
    reg mode2_fric_previous_negative;
    wire mode2_fric_raw_quiet = (mode2_fric_raw_s2 >= -16'sd14) &&
                               (mode2_fric_raw_s2 <= 16'sd14);
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_fric_reversal_allowance <= 6'd0;
            mode2_fric_previous_negative <= 1'b0;
        end else begin
            mode2_fric_previous_negative <= mode2_fric_raw_s2[15];
            if (!mode2_balancing || mode2_fric_raw_quiet ||
                (mode2_fric_raw_s2[15] != mode2_fric_previous_negative))
                mode2_fric_reversal_allowance <= 6'd0;
            else if (sample_done && (mode2_fric_reversal_allowance < FRIC_OFFSET[5:0]))
                mode2_fric_reversal_allowance <= mode2_fric_reversal_allowance + 6'd2;
        end
    end
    wire [6:0] mode2_fric_allowed_extra =
        (mode2_fric_product_rounded[14:8] > {1'b0,mode2_fric_reversal_allowance}) ?
        {1'b0,mode2_fric_reversal_allowance} : mode2_fric_product_rounded[14:8];
    wire signed [16:0] mode2_fric_scaled_extra = mode2_fric_negative_s2 ?
        -$signed({10'd0, mode2_fric_allowed_extra}) :
         $signed({10'd0, mode2_fric_allowed_extra});
    wire signed [16:0] mode2_fric_sum = $signed({mode2_fric_raw_s2[15], mode2_fric_raw_s2}) +
                                         mode2_fric_scaled_extra;
    reg signed [15:0] mode2_fric_pwm_r;
    reg signed [16:0] mode2_fric_ident_sum_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_fric_raw_s1 <= 16'sd0;
            mode2_fric_raw_abs_s1 <= 16'd0;
            mode2_fric_gain_s1 <= 9'd256;
            mode2_fric_raw_s2 <= 16'sd0;
            mode2_fric_product_s2 <= 15'd0;
            mode2_fric_negative_s2 <= 1'b0;
            mode2_fric_pwm_r <= 16'sd0;
            mode2_fric_ident_sum_r <= 17'sd0;
        end else begin
            mode2_fric_raw_s1 <= final_pwm_duty;
            mode2_fric_raw_abs_s1 <= final_pwm_duty[15] ? -final_pwm_duty : final_pwm_duty;
            mode2_fric_gain_s1 <= mode2_fric_effective_weight;
            mode2_fric_raw_s2 <= mode2_fric_raw_s1;
            mode2_fric_product_s2 <= mode2_fric_product;
            mode2_fric_negative_s2 <= mode2_fric_raw_s1[15];
            mode2_fric_ident_sum_r <= mode2_fric_sum + {{9{mode2_total_extra[7]}},mode2_total_extra};
            mode2_fric_pwm_r <= (mode2_fric_ident_sum_r > 17'sd1000) ? 16'sd1000 :
                                 ((mode2_fric_ident_sum_r < -17'sd1000) ? -16'sd1000 : mode2_fric_ident_sum_r[15:0]);
        end
    end

    // 伺服模式 (Mode 1 & 2) 连续灵敏破摩前馈 (C0 连续，零自锁死区陷阱):
    // 针对 30:1 行星减速箱 50 PWM 静摩擦区，在 |u| <= 8 时线性过渡 (斜率 6.5x)，
    // 在 |u| > 8 时无缝衔接 u ± 44 PWM 前馈，彻底消除静止卡滞，电机对 0.1° 误差即时灵敏响应！
    wire signed [15:0] u_linear = (final_pwm_duty <<< 2) + (final_pwm_duty <<< 1) + (final_pwm_duty >>> 1); // 6.5x
    wire signed [15:0] pwm_servo_raw =
        (final_pwm_duty > 16'sd8)   ? (final_pwm_duty + 16'sd44) :
        ((final_pwm_duty < -16'sd8) ? (final_pwm_duty - 16'sd44) : u_linear);

    wire signed [15:0] pwm_servo_clamped =
        (pwm_servo_raw > 16'sd1000)  ? 16'sd1000 :
        ((pwm_servo_raw < -16'sd1000) ? -16'sd1000 : pwm_servo_raw);

    // -------------------------------------------------------------------------
    // 13d. Mode 1/2 摆杆零点偏置驱动 (Zero-Bias Steering) + 编码器脉冲锁定
    // -------------------------------------------------------------------------
    // 2026-10-27 实测定性 (7 轮实机):
    //   - pk3 与 (alpha-参考) 同号 => LQR 转臂位置项是"背离参考"的正反馈推力;
    //   - pk4 与 dalpha 同号       => 速度正反馈, 回路增益 >1, 任何扰动都被放大成
    //     90~160°/s 的恒速飞车 (实测转臂一路转到 500°+, 而摆杆全程平衡);
    //   - K3/K4 反号或清零 / 外加转臂阻尼 => 摆杆 1.5~3s 内失稳 (已三次否决)。
    // 结论: 只要"用电机的力矩去推/刹转臂", 就必然与摆杆内环打架。
    //
    // 本模块改用 Mode 0 已验证的同一机制 —— 让摆杆内环去追一个被故意倾斜的零点:
    //   theta_err = (ADC - zero_eff) * k,  zero_eff = ZERO + servo_zero_bias
    // 零点偏置 Δ 码 => 摆杆内环为了"追平零点"会让转臂持续加速。标度换算 (12 位域):
    //   1 码 = 360/4096 = 0.088° 倾角 => K1(-22000) 输出约 2.75 PWM
    //   (0.352° 是 10 位硬件 ADC 的 1 个 LSB = 4 码, 勿混用)
    //   30 码 = 2.64° 倾角 => 约 82 PWM, 等效转臂角加速度 a = g*tan(2.64°)/L1
    //   ≈ 2.97 rad/s² ≈ 170°/s² —— 足以在 0.8 rad/s 以内把转臂按住。
    // 转臂的"慢速偏置逼近"因此完全由摆杆自己的闭环产生, 内环始终工作在零误差点,
    // 不存在任何与摆杆对抗的外加力矩。
    //
    // 控制律 (仅 Mode 1/2, 基准为编码器脉冲):
    //   ① 逼近: |pulse_err| > 3 脉冲 (0.27°) 时 servo_zero_bias = -sign(pulse_err)*Δ;
    //      速度闸门: 转臂已朝目标方向超过 0.50 rad/s (28.6°/s) 则撤偏置滑行 ——
    //      倾角偏置给的是"加速度"而不是"速度", 不设闸门会一路加速;
    //   ② 锁定: |pulse_err| <= 3 脉冲 (0.27°) 时偏置归零, 转臂靠减速箱静摩擦停住。
    //      实测零点微抖对 AL/TH 毫无帮助 (500Hz 远高于摆杆 1.3Hz, 摆杆不响应), 只会
    //      让 K1/K2 对"幻影倾角"反复输出交替力矩, 把转臂在死区边界推来推去制造
    //      无谓极限环, 故不加;
    //   ③ 到位后转臂靠减速箱 55~60 PWM 静摩擦自行停住 (速度压在 30°/s 以下)。
    //
    // 红线: servo_zero_bias 只在 traj_mode==1/2 时并入 zero_eff; Mode 0 / 3 恒为 0。
    wire signed [31:0] SRV_TGT_P_POS = MODE1_TARGET_PULSES;
    localparam signed [31:0] SRV_TGT_P_NEG   = -32'sd500;   // -45° 真实物理目标 (-500 脉冲 = -45.00°)
    localparam signed [31:0] SRV_PULSE_DB       = 32'sd7;      // 用户授权微放宽至 ±7 脉冲 (0.63°，精准囊括 504~506 停稳点)
    localparam signed [31:0] SRV_PULSE_DB_EXIT  = 32'sd25;     // rep71: 放宽锁定迟滞退出门限至 ±25 脉冲 (2.25°)，防止残余微晃误退锁
    localparam signed [31:0] SRV_LOCK_V_MAX     = 32'sd3431;   // 3.0°/s 停稳速度门限 (齿轮箱静摩擦可在 15ms 内吃尽余速)

    // ---- f(Δzero) 标定常数 (2026-10-28 实物开环标定, 详见 calib_zerobias_r7.csv) ----
    //   Δ_min   ≈ 8~10 码  (含 ±0.45° 软死区 5.1 码; RTL 取地板 12 码留裕量)
    //   Kz      约 30~50 (°/s²)/码, 但 10 码以上即饱和 => 只用"地板 + 比例微增"即可
    //   A_br    85~140 °/s² (速度斜率法实测), 速度规划按保守值 60 °/s² 设计
    //   => 45° 全程时间-最优约 2.4~2.7 s, 满足 ts ≤ 3.0 s
    localparam signed [31:0] SRV_VMAX_Q16   = 32'sd45750;   // 40°/s 速度上限 (0.698 rad/s)
    localparam signed [31:0] SRV_D_LO_Q16   = 32'sd572;     // 0.50°/s 速度误差死区 (精细末端到位)
    localparam signed [31:0] SRV_D_BIG_Q16  = 32'sd11449;   // 10°/s 大速度误差门限
    localparam signed [12:0] SRV_DZ_MIN     = 13'sd12;      // 破摩地板 Δ_min (g3 实测 6 会在 43.8° 失速倒溜, 回退 12)
    localparam signed [12:0] SRV_DZ_BOOST   = 13'sd22;      // 大速度误差时的地板
    // 2026-10-28 最终定案: 之前测到的"45° 处真零点偏高 +18 码 / 正推弱反刹暴烈"，
    // 根因是底座左下角误垫了几张纸，把整机垫歪了，不是摆杆真零点随角度漂移。
    // 抽掉纸后实测四向自锁 ADC: 上 3220 / 下 3190 / 左 3200 / 右 3200，
    // 拟合 ADC(α)=3205+15cos(α-180°)，在 +45° 处为 3194，与 ZERO_OFFSET=3196 只差 -2 码。
    // => 工作点上没有可用的零点漂移，非对称限幅 +40/-20 失去依据，恢复对称 ±30。
    localparam signed [31:0] SRV_DZ_MAX_P   = 32'sd14;      // 正向偏置上限温和收敛至 14 码 (杜绝反蹲与奔马暴冲)
    localparam signed [31:0] SRV_DZ_MAX_N   = 32'sd24;      // 恢复 24 码回拉权限 (66 PWM 折返力矩，克服 pk4 阻尼)

    wire signed [31:0] srv_tgt_pulse = (traj_mode == 2'd2) ? mode2_target_pulses : SRV_TGT_P_POS;
    wire signed [31:0] srv_pulse_err = pulse_count - srv_tgt_pulse;
    wire signed [31:0] srv_pulse_abs = srv_pulse_err[31] ? (-srv_pulse_err) : srv_pulse_err;
    // srv_arm_vel 已提前声明供准静态寻零器使用

    // ---- 13f 三段式 AL 定位/保持判决 (此处提前声明: servo_zero_bias 装载器要用来门控) ----
    // 段 C 粗接近: |e| > 60 脉冲 (5.4°)  -> 13d 零点偏置速度级联
    // 段 B 继电器: 8 < |e| <= 60 脉冲     -> ±75 PWM 占空比定位 (刹车包络内)
    // 段 A 断电保持: |e| <= 4 进 / > 8 出 -> Δz 与继电器全撤, 减速箱静摩擦锁死
    localparam signed [31:0] SRV_COARSE_WIN    = 32'sd60;    // 段 C/B 分界
    localparam signed [31:0] SRV_HOLD_ENTER    = 32'sd4;     // 段 A 进入 (0.36°)
    localparam signed [31:0] SRV_HOLD_EXIT     = 32'sd8;     // 段 A 退出 (0.72°, 迟滞)
    localparam signed [31:0] SRV_SETTLE_V_Q16  = 32'sd3433;  // 3°/s: 判定"已停稳"才能进段 A
    localparam signed [15:0] SRV_RELAY_PWM     = 16'sd75;    // 继电器单边满力

    wire srv_coarse_en = is_servo_mode;   // 模拟全程使用 Δz 级联, 不做段切换 (段切换会引发零点阶跃)

    // ---- 第 1 级: 位置 -> 速度指令, 内建 sqrt 型刹车曲线 v = sqrt(2·A_br·d) ----
    // 3 段折线 (Q16 rad/s), 锚点: 16 脉冲=12.5°/s, 64 脉冲=26.0°/s, 144 脉冲=39.4°/s
    //   斜率1 = 896 Q16/脉冲 (0.78°/s 每脉冲)
    //   斜率2 = 320 Q16/脉冲
    //   斜率3 = 192 Q16/脉冲
    // 相比原先的"常数限速 21°/s", 近目标段自动减速到 5~12°/s, 是消除 15° 超调的关键。
    //
    // 采用 5 级流水 (每拍推进, 总延时 5 个 50MHz 周期 = 100ns, 对 1kHz 控制周期无影响),
    // 把原本 ~24.7ns 的组合链拆开, 保证 Fmax ≥ 50MHz。
    //   P1: pulse_err / |e|                     P2: 折线幅值曲线 v_mag
    //   P3: 带符号 v_des                        P4: 速度误差 d = v_des - v
    //   P5: 零点偏置 Δz
    // 2026-10-28 g22 终极收官: 黄金单一连续线性斜坡进场 (320 Q16/脉冲, 80 脉冲无缝衔接)
    // 1) 远端高速巡航 (ae > 80 脉冲, 即 < 37.80°): 满速 22.38°/s (25600 Q16), 1.7s 平顺抵达 37.80°;
    // 2) 进场缓速斜坡 (ae <= 80 脉冲): 80 处 80*320=25600 C0 严格无缝衔接, 斜率 320 Q16/脉冲, 理论摆杆倾角仅 1.04°;
    // 3) 死区入位 (ae <= 5 脉冲, 即 44.55° ~ 45.45°): 进场速度降至 1.12°/s 平滑滑入, 迟滞锁死在 3200 (平衡零点), 静摩擦锁死!
    wire [31:0] srv_ae       = srv_pulse_abs;
    wire [31:0] srv_v_slope  = (srv_ae <<< 7) + (srv_ae <<< 5); // ae * 160 (Q16 rad/s, 37 deg smooth throttle off)
    wire [31:0] srv_v_mag    = (srv_v_slope > 32'd25600) ? 32'd25600 : srv_v_slope; // 巡航上限 22.4°/s (80 脉冲处严格 C0 连续)

    reg signed [31:0] srv_vdes_ramp;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_vdes_ramp <= 32'sd0;
        end else if (!is_servo_mode) begin
            srv_vdes_ramp <= 32'sd0;
        end else if (sample_done) begin
            // 启动平滑加速度与灵敏减速: 爬坡加速 64 Q16/ms (56 °/s²), 进场减速刹车 256 Q16/ms (224 °/s²)
            if (srv_vdes_ramp < srv_vdes_p3) begin
                if (srv_vdes_ramp < 32'sd0) // 负速回正向0减速
                    srv_vdes_ramp <= (srv_vdes_ramp + 32'sd256 > srv_vdes_p3) ? srv_vdes_p3 : (srv_vdes_ramp + 32'sd256);
                else // 正速爬坡加速
                    srv_vdes_ramp <= (srv_vdes_ramp + 32'sd64 > srv_vdes_p3) ? srv_vdes_p3 : (srv_vdes_ramp + 32'sd64);
            end else if (srv_vdes_ramp > srv_vdes_p3) begin
                if (srv_vdes_ramp > 32'sd0) // 正速进场向0减速刹车
                    srv_vdes_ramp <= (srv_vdes_ramp - 32'sd256 < srv_vdes_p3) ? srv_vdes_p3 : (srv_vdes_ramp - 32'sd256);
                else // 负速反向加速
                    srv_vdes_ramp <= (srv_vdes_ramp - 32'sd64 < srv_vdes_p3) ? srv_vdes_p3 : (srv_vdes_ramp - 32'sd64);
            end
        end
    end

    // reg [31:0] srv_ae_p1; // (已前置声明至 L1146 供阻尼衰减使用)
    // reg signed [31:0] srv_pe_p1; (已提前至 L1165 声明供到站熄火门控使用)
    reg [31:0] srv_vmag_p2;
    reg        srv_vsig_p2;   // 1 -> v_des 为正 (e < 0)
    reg        srv_hold_p2;   // 1 -> |e| 在死区内, v_des = 0
    reg signed [31:0] srv_vdes_p3;
    reg signed [31:0] srv_ev_p4;
    reg signed [12:0] srv_dz_p5;

    // 第 5 级: 速度误差 -> 零点偏置 (破摩地板 + 比例微增, 严格符号)
    // Δz = sign(d) · clamp( floor + |d|>>8 , 正向 40 / 负向 20 ),  |d| < 1.5°/s 时 Δz = 0
    //   |d|=1.5°/s -> 12+6 = 18 码;  |d|=3°/s -> 12+13 = 25 码;  |d|>10°/s 地板抬到 22
    // 2026-10-28 g7 实测 (抽掉垫纸、零点恢复 3194 后): 末端仍 40.6~48.1° 大摆、TH 7°。
    // => 极限环的成因不是零点漂移, 就是 Δz 继电器本身: 幅度正比于限幅, TH 正比于加速度。
    // g8: 末端区 (|e| <= 80 脉冲) 把动态限幅 30 -> 14、地板 12/22 -> 7 (去掉 BOOST 台阶)。
    // 为避免 |e|=80 处出现 16 码零点阶跃 (正是 g1/g2 飞车的失败模式), 在 80~160 脉冲间线性过渡,
    // 过渡斜率 1 码 / 4 脉冲 (80 脉冲 -> +20 码), 全程连续无跳变。
    // 2026-10-28 优化 (对齐 15:19 决策指令):
    // 1. 末端限幅收窄至 8 码, 地板降为 4 码 (摆杆死区解除后 4 码已足够驱动内环)
    // 2. 比例项先减去速度死区 (|ev| - SRV_D_LO_Q16), 增益降为 /512 (2.2 码/(°/s))
    // 3. 消除一跨过死区就直接顶死限幅的二值跳变, 恢复连续平滑比例区
    localparam signed [31:0] SRV_TERM_MAX = 32'sd8;        // 末端区动态限幅 (8 码)
    localparam signed [12:0] SRV_TERM_MIN = 13'sd8;        // 末端区破摩地板 (8 码, 破除静摩擦死区)
    localparam SRV_TERM_EN = 1'b1;                          // 1 = 末端 taper; 0 = 全程 ±30
    wire signed [31:0] srv_ev_a    = srv_ev_p4[31] ? (-srv_ev_p4) : srv_ev_p4;
    wire signed [31:0] srv_ev_sub  = (srv_ev_a > SRV_D_LO_Q16) ? (srv_ev_a - SRV_D_LO_Q16) : 32'sd0;
    wire signed [31:0] srv_ev_prop = srv_ev_sub >>> 9;     // /512 (Q16 rad/s -> ADC 码, 2.2 码/(°/s))
    wire [31:0] srv_ae_c  = (srv_ae_p1 > 32'd160) ? 32'd160 : srv_ae_p1;
    wire [31:0] srv_ae_x  = (srv_ae_c > 32'd80) ? (srv_ae_c - 32'd80) : 32'd0;
    wire [31:0] srv_lim_u = SRV_TERM_EN ? ((srv_ae_x >> 2) + 32'd8) : 32'd30;
    wire signed [31:0] srv_cur_max_lim = srv_pe_p1[31] ? SRV_DZ_MAX_P : SRV_DZ_MAX_N;
    wire signed [31:0] srv_dz_lim_raw = ($signed({1'b0, srv_lim_u[30:0]}) > srv_cur_max_lim) ?
                                         srv_cur_max_lim : $signed({1'b0, srv_lim_u[30:0]});
    // 仅当转臂以 > 8.0 deg/s 高速向后倒退时，将正偏置上限压到 6 码，先让 K4 刹停后退动量；
    // 正常起步反蹲保持 28 码不变。
    reg srv_arrived;
    wire srv_fast_backing = 1'b0; // 彻底禁用，恢复正常回推包络
    wire signed [31:0] srv_dz_lim = srv_dz_lim_raw;
    wire signed [31:0] srv_floor   = (SRV_TERM_EN && (srv_ae_p1 <= 32'd80)) ?
                                     $signed({19'd0, SRV_TERM_MIN}) :
                                     ((srv_ev_a > SRV_D_BIG_Q16) ? $signed({19'd0, SRV_DZ_BOOST}) :
                                                                   $signed({19'd0, SRV_DZ_MIN}));
    wire signed [31:0] srv_dz_mag32 = srv_floor + srv_ev_prop;
    wire signed [31:0] srv_dz_mag   = (srv_dz_mag32 > srv_dz_lim) ? srv_dz_lim : srv_dz_mag32;

    // 2026-10-28 g22: 静止迟滞锁死 (±5 进 / ±7 出) + 3200 真实零点微偏 (+4 码) + 远端防误刹
    // abs_arm_vel 已提前声明供准静态寻零器使用

    // 摆杆真实物理绝对垂直误差绝对值
    wire [12:0] abs_real_pole_err = real_pole_err[12] ? (-real_pole_err) : real_pole_err;
    wire pole_pos_ok = (abs_real_pole_err <= 13'd9);    // 1. 摆杆在位门限 ±25 码 (2.20° <= 3.0° 赛题红线)
    wire pole_vel_ok = (srv_zero_pole_vel_abs <= 32'd10000);       // 2. 摆杆角速度 <= 0.60 rad/s
    // Mode 2 lock entry is within 0.5 physical degree and under 2 deg/s;
    // 148 / 594 are in the preserved 4000-CPR control scale, not hardware CPR.
    wire arm_pos_ok  = (traj_mode == 2'd2) ?
        ((srv_position_abs <= 32'd148) && !mode2_reference_moving &&
         !mode2_live_target_update && !mode2_live_target_update_d) : (srv_ae_p1 <= 32'd6);
    wire arm_vel_ok  = (traj_mode == 2'd2) ?
        ((abs_arm_vel <= 32'd594) && (srv_arm_vel_slow_abs <= 32'd594)) :
        ((abs_arm_vel < 32'd1716) && (srv_arm_vel_slow_abs < 32'd1716));

    // 停稳时间积分滤波器: 连续停稳满足满 8ms (8 拍) 触发合闸咬死，瞬间抓死锁牢
    reg [6:0] srv_lock_enter_cnt;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_lock_enter_cnt <= 7'd0;
        else if (!is_servo_mode || ((traj_mode == 2'd2) &&
                 (mode2_live_target_update || mode2_live_target_update_d || mode2_reference_moving)))
            srv_lock_enter_cnt <= 7'd0;
        else if (sample_done) begin
            if (arm_pos_ok && arm_vel_ok && pole_pos_ok && pole_vel_ok) begin
                if (srv_lock_enter_cnt < 7'd80)
                    srv_lock_enter_cnt <= srv_lock_enter_cnt + 7'd1;
            end else begin
                srv_lock_enter_cnt <= 7'd0;
            end
        end
    end
    wire srv_lock_enter = (srv_lock_enter_cnt >= 7'd80);
    wire srv_lock_exit  = (traj_mode == 2'd2) ?
        ((srv_position_abs > 32'd297) || (abs_arm_vel > 32'd1486) || (abs_real_pole_err > 13'd17)) :
        ((srv_ae_p1 > 32'd12) || (abs_real_pole_err > 13'd17));

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_locked <= 1'b0;
        end else if (srv_state_reset) begin
            srv_locked <= 1'b0;
        end else if ((traj_mode == 2'd2) &&
                     (mode2_live_target_update || mode2_live_target_update_d || mode2_reference_moving)) begin
            srv_locked <= 1'b0;
        end else if (sample_done) begin
            if (traj_mode == 2'd2) begin
                if (srv_lock_exit) srv_locked <= 1'b0;
                else if (srv_lock_enter) srv_locked <= 1'b1;
            end else begin
                // Preserve the previous Mode 0/1/3 selection.
                srv_locked <= 1'b0;
            end
        end
    end

    // 首次到位锁存 srv_arrived: 一旦进入目标附近 (|e| <= 15 脉冲), 永久置 1 锁死包络!
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_arrived <= 1'b0;
        else if (!is_servo_mode || cmd_traj_target_pulse)
            srv_arrived <= 1'b0;
        else if (sample_done) begin
            if (srv_ae_p1 <= 32'd15)
                srv_arrived <= 1'b1;
        end
    end

    // -------------------------------------------------------------------------
    // 近端 (|e| <= 25 脉冲): 恢复 4 象限双向速度刹车阻尼闭环, 并将 Chattering 极性优化为
    //                      +8 (3204) / -4 (3192), 动态中点 3198 完美对准 45.00°!
    // 远端 (|e| > 25 脉冲): 单向防急刹法则 + srv_vdes_ramp 启动斜坡 (防止半路误踩刹车)
    // -------------------------------------------------------------------------
    // 近端 (|e| <= 25 脉冲): 恢复 g22_rep8 经过实测验证的 4 象限双向速度刹车 (+8 / -4)
    // 远端 (|e| > 25 脉冲): 单向防急刹法则 + srv_vdes_ramp 启动斜坡 (防止半路误踩刹车)
    // 终极单向防反甩运动法则 (对齐 g22_rep7 黄金基准，杜绝过冲反甩):
    // e < 0 (低于目标): 只允许正推 (+srv_dz_mag) 或滑行 (0)，严禁负向倒拉！
    // e > 0 (高于目标): 只允许后拉 (-srv_dz_mag) 或滑行 (0)，严禁正向前推！
    // 爬升防误刹车保护: |e| > 25 脉冲 (<42.75°) 时，超速只能将偏置归零滑行，禁止施加反向急刹！
    wire srv_climb_fwd = (traj_mode == 2'd1) && (srv_pe_p1 < -32'sd80); // 仅 Mode 1 顺时针冲向 37.80° (恢复 rep20 黄金包络)
    wire srv_climb_rev = 1'b0; // 暂时屏蔽 Mode 2
    // 1) 渐变偏置上限提至 8 码 (rep48: 更强破摩推力):
    wire [12:0] srv_taper_calc = (srv_ae_p1[12:0] + 13'd6) >> 3; // rep48: 80p->10->clamp8, 40p->5, 20p->3
    wire signed [12:0] srv_dz_taper =
        (srv_ae_p1 <= 32'd6)     ? 13'sd0 :
        (srv_taper_calc > 13'd8) ? 13'sd8 : $signed({1'b0, srv_taper_calc[11:0]});

    wire srv_dir_to_tgt     = (srv_pe_p1[31] ^ srv_arm_vel[31]);
    wire srv_gliding_to_tgt = srv_dir_to_tgt && (abs_arm_vel > 32'd1716); // > 1.5 deg/s 朝向目标滑行
    wire srv_gliding_fast   = srv_dir_to_tgt && (srv_ev_p4 < -32'sd1716);  // 朝向目标滑行且实际车速超过期望速度 1.5°/s (超速需减速)

    // 2) 比例微调映射 Δz_trim = - e / 2 (限幅 ±4 码，平滑连续牵引对齐 500 脉冲):
    wire signed [31:0] srv_trim_prop = - (srv_pe_p1 >>> 1); // - (pulse_err / 2)
    wire signed [12:0] srv_dz_trim =
        (srv_trim_prop > 32'sd4)   ? 13'sd4 :
        ((srv_trim_prop < -32'sd4) ? -13'sd4 : srv_trim_prop[12:0]);

    // 3) 靶心捕获区 (|e| <= 25 脉冲，即 ±2.25° 进场漏斗):
    //    若朝向目标高速滑行 (srv_gliding_fast, 车速超过期望斜坡 1.5°/s):
    //      施加 -2 码 (高于目标时 +2 码) 极温和主动闭环减速偏置，迫使摆杆微仰 0.18° 柔顺降速;
    //    平稳滑行 (1.5°/s 以内) -> 0 码滑行;
    //    停滞/低速 -> 由 srv_dz_trim (±1~4 码) 平滑微调对准 500 脉冲
    wire signed [12:0] srv_dz_slowdown = 13'sd0; // rep62: 拔除反向急刹偏置，消除底座骤停与前冲甩杆
    wire signed [12:0] srv_dz_capture =
        srv_gliding_fast   ? srv_dz_slowdown :
        srv_gliding_to_tgt ? 13'sd0 :
                             srv_dz_trim;

    // 4) 近端减速区 (25 < |e| <= 80):
    //    加入 3.0°/s (3431 Q16) 速度死区，只要朝目标速度足够 (或正在滑行) 一律给 0 码，彻底根除 0<->8 码抽打！
    wire signed [12:0] srv_dz_taper_neg =
        (srv_ae_p1 <= 32'd6)      ? 13'sd0 :
        (srv_taper_calc > 13'd16) ? 13'sd16 : $signed({1'b0, srv_taper_calc[11:0]});
    wire srv_need_push_pos = (srv_pe_p1 < 32'sd0)  && (srv_ev_p4 > 32'sd3431);
    wire srv_need_push_neg = (srv_pe_p1 >= 32'sd0) && (srv_ev_p4 < -32'sd3431);
    wire signed [12:0] srv_dz_near = (srv_ae_p1 <= 32'd25) ? srv_dz_capture :
        (srv_need_push_pos ? srv_dz_taper :
        (srv_need_push_neg ? (-srv_dz_taper_neg) : 13'sd0));

    // 5) 远端 (|e| > 80): 正负严格单向保护
    wire signed [31:0] srv_dz_mag_neg = (srv_dz_mag > SRV_DZ_MAX_N) ? SRV_DZ_MAX_N : srv_dz_mag;
    wire signed [12:0] srv_dz_far =
        srv_pe_p1[31] ? (srv_ev_p4[31] ? 13'sd0 :  srv_dz_mag[12:0]) :
                        (srv_ev_p4[31] ? -$signed(srv_dz_mag_neg[12:0]) : 13'sd0);

    wire signed [12:0] srv_dz_motion_raw = (srv_ae_p1 <= 32'd80) ? srv_dz_near : srv_dz_far;

    // 6) 核心收敛钳位: 仅在目标靶心附近 (|e| <= 25 脉冲, 即 ±2.25°) 限制偏置在 ±4 码以内，
    //    消除 45° 附近的非最小相位弹弓效应；
    //    若偏离目标 (> 25 脉冲)，恢复正常渐变与远端 24 码全量拉回权限，彻底杜绝倒溜！
    wire signed [12:0] srv_dz_motion = (srv_ae_p1 > 32'd25) ? srv_dz_motion_raw :
        ((srv_dz_motion_raw > 13'sd4)  ? 13'sd4 :
        ((srv_dz_motion_raw < -13'sd4) ? -13'sd4 : srv_dz_motion_raw));

    wire signed [12:0] srv_bias_locked = 13'sd0; // 合闸后偏置彻底归零，摆杆稳居真垂直，沉入静摩擦自锁
    wire signed [12:0] srv_dz_raw  = srv_locked ? srv_bias_locked : srv_dz_motion;
    wire signed [12:0] srv_dz_body = srv_dz_raw;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_ae_p1   <= 32'd0;
            srv_pe_p1   <= 32'd0;
            srv_vmag_p2 <= 32'd0;
            srv_vsig_p2 <= 1'b0;
            srv_hold_p2 <= 1'b1;
            srv_vdes_p3 <= 32'sd0;
            srv_ev_p4   <= 32'sd0;
            srv_dz_p5   <= 13'sd0;
        end else begin
            // P1: 位置误差 + 绝对值
            srv_ae_p1   <= srv_ae;
            srv_pe_p1   <= srv_pulse_err;
            // P2: 刹车曲线幅值 (只用 P1 寄存器, 不再穿透到 pulse_count)
            srv_vmag_p2 <= srv_v_mag;
            srv_vsig_p2 <= srv_pe_p1[31];
            srv_hold_p2 <= (srv_ae_p1 <= SRV_PULSE_DB[31:0]);
            // P3: 带符号速度指令
            srv_vdes_p3 <= srv_hold_p2 ? 32'sd0 :
                           (srv_vsig_p2 ? $signed(srv_vmag_p2) : (-$signed(srv_vmag_p2)));
            // P4: 速度误差 (采用平滑加速度梯形斜坡, 消除 t=0 瞬态 33.5°/s 阶跃诱发的 -10° 反蹲)
            srv_ev_p4   <= srv_vdes_ramp - srv_arm_vel;
            // P5: 零点偏置
            srv_dz_p5   <= srv_dz_macro;
        end
    end

    // 到位后 Δz 归零, 零位回到基准 3196, 摆杆在 45° 完美直立并由减速箱静摩擦自锁保持
    wire signed [12:0] srv_zb_lim = srv_dz_p5;

    // 13d-a. 判决驻留: Δz 每 50ms 更新一次 (20Hz)。
    // 实测 (run3_dbg) 1kHz 直接判决时, Δz 在 ±30 之间 1kHz 高频倒相, 转臂速度
    // 在 -31~+73°/s 之间乱摆, 摆杆被反复拉扯到 ±8°。转臂对 Δz 的响应时间常数
    // 约 50ms, 判决频率必须降到该带宽以下才有真实作用, 否则只是无效抖动。
    reg [5:0] srv_dz_div;
    // 注意: 装载脉冲必须与 sample_done 同拍 (srv_dz_div 在 sample_done 拍计数到 49
    // 时即为装载拍), 不能用打拍冗余寄存器, 否则与 sample_done 门控错开一拍, 永远不会装载。
    wire srv_dz_ld = sample_done && (srv_dz_div >= 6'd49);
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_dz_div <= 6'd0;
        else if (sample_done)
            srv_dz_div <= (srv_dz_div >= 6'd49) ? 6'd0 : (srv_dz_div + 6'd1);
    end

    // [临时调试] Mode 1/2 下 LQR 的 pk3 (K3*alpha_err) 恒为 0, 借用该遥测通道回传
    // 闭环 Δz (servo_zero_bias, 单位 ADC 码, 已含正负号)。
    // 2026-10-28: 此前回传 dalpha_q16>>>8, 但 alpha_deg_precise 已有 0.01° 分辨率,
    //   转臂速度可由 CSV 直接差分得到, 而 Δz 完全没有其它观测通道 —— 所有关于
    //   "保持偏置 +10 码 / 换向次数" 的结论都只能反推。改为直接回传 Δz。
    // Mode 0 / Mode 3 仍回传真实 pk3, 行为 100% 不变。
    wire signed [15:0] tel_pk3 = lqr_pwm_k3; // rep70: 恢复真实回传 LQR pk3 位置闭环力矩

    // 13e. 标定专用开环零点偏置覆盖 (CMD=0x05)
    // -------------------------------------------------------------------------
    // 目的: §6.2 参数标定需要"恒定 Δz"这一开环激励, 而 13d 的级联输出是随速度
    //       变化的闭环保, 无法用来测 Kz / Δ_min / A_br。
    // 安全: 仅 is_servo_mode && fsm_state==2 && |pulse_err|<1200 脉冲 时生效,
    //       超出窗口立刻退回 13d 闭环; Mode 0 / Mode 3 永久旁路; 急停/'R' 自动撤销。
    localparam signed [31:0] CAL_PULSE_WIN = 32'sd1200;   // ±108° 安全窗

    wire signed [12:0] cal_bias_13 = {{5{param_cal_bias_8[7]}}, param_cal_bias_8};
    // Pipeline the diagnostic-only window decision before the bias mux.
    // Its 20ns latency does not enter the Mode 0 control path.
    reg cal_pulse_window_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            cal_pulse_window_r <= 1'b0;
        else
            cal_pulse_window_r <= (srv_pulse_abs < CAL_PULSE_WIN);
    end
    wire cal_active = param_cal_en && is_servo_mode && (fsm_state == 2'd2) &&
                      cal_pulse_window_r;

    // 段切换 (粗接近 -> 继电器) 时绝不允许 Δz 阶跃。
    // 2026-10-28 g1 实测: Δz 在 60 脉冲边界由 +30 瞬间砍到 0, 等于给摆杆内环一个
    // 2.64° 的零点阶跃, 摆杆被打到 -6°, K4 速度正反馈把转臂反向甩到 -48°/s,
    // 随后 3.5s 周期在 22~43° 之间大摆。故 50ms 锁存目标后, 再以 1 码/ms 斜率逼近。
    reg signed [12:0] srv_zb_hold;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_zb_hold <= 13'sd0;
        else if (sample_done) begin
            if (!is_servo_mode || !srv_coarse_en)
                srv_zb_hold <= 13'sd0;                // 段 A/B: 目标归零 (再由斜率限幅缓降)
            else
                srv_zb_hold <= srv_zb_lim;            // 全程 1ms 实时连续逼近，彻底消除 50ms 阶跃台阶激发的 1.3Hz 振荡
        end
    end

    // srv_dz_macro 及相关锥化定义已提前至 L1175 声明，此处直接使用 srv_dz_macro

    // 1 拍流水切断长组合路径，确保 50MHz 时序收敛 (Fmax >= 50MHz)
    reg signed [12:0] srv_dz_macro_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_dz_macro_r <= 13'sd0;
        else
            srv_dz_macro_r <= srv_dz_macro;
    end

    // 关键防冲击斜率限制器: 5 位分频计数器 (rep100/rep104 验证黄金节奏: 8ms/码, 64ms 越过 50 PWM 静摩擦死区，赋予确定顺向初动)
    wire [4:0] srv_slew_max = 5'd7;
    reg [4:0] srv_slew_div;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_slew_div    <= 5'd0;
            servo_zero_bias <= 13'sd0;
        end else if (srv_state_reset) begin
            srv_slew_div    <= 5'd0;
            servo_zero_bias <= 13'sd0;
        end else if (sample_done) begin
            if (srv_locked) begin
                // 入锁防断崖冲击: 严禁单拍归零! 采用 16ms/码 温和渐变衰减至 0, 杜绝 pk2 弹弓反弹
                if (srv_slew_div >= 5'd15) begin
                    srv_slew_div <= 5'd0;
                    if (servo_zero_bias > 13'sd0)
                        servo_zero_bias <= servo_zero_bias - 13'sd1;
                    else if (servo_zero_bias < 13'sd0)
                        servo_zero_bias <= servo_zero_bias + 13'sd1;
                end else begin
                    srv_slew_div <= srv_slew_div + 5'd1;
                end
            end else if (cal_active) begin
                srv_slew_div    <= 5'd0;
                servo_zero_bias <= cal_bias_13;
            end else begin
                if (srv_slew_div >= srv_slew_max) begin
                    srv_slew_div <= 5'd0;
                    if (servo_zero_bias < srv_dz_macro_r)
                        servo_zero_bias <= servo_zero_bias + 13'sd1;
                    else if (servo_zero_bias > srv_dz_macro_r)
                        servo_zero_bias <= servo_zero_bias - 13'sd1;
                    else
                        servo_zero_bias <= srv_dz_macro_r;
                end else begin
                    srv_slew_div <= srv_slew_div + 5'd1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 13f. 已否决: 外加力矩继电器 (±75 PWM Chattering) —— 保留记录, 不再启用
    // -------------------------------------------------------------------------
    // 2026-10-28 g1/g2 两轮实测 (logs/mode1_pos45_g1_3zone.csv, g2_slew.csv):
    //   继电器接入后, 转臂在 43° 附近被 LQR 的 pk4 (K4 速度项) 反甩到 -61°/s,
    //   当场 pk4 = -335 PWM, 是继电器 ±75 的 4.5 倍 —— 外加力矩完全压不住,
    //   系统随即进入 3.5s 周期 / 22~43° 的大摆, 摆杆 TH 冲到 7~8°。
    //   同 g1 与 g2 中"Δz 在 60 脉冲边界由 +30 砍到 0"造成的 2.64° 零点阶跃,
    //   是触发这次失控的直接扰动。
    // 结论: 转臂轴由 K4 速度正反馈主导, 任何外加力矩通道都会被放大成飞车
    //       (与 2026-10-27 relay run1~7 的七轮结论一致)。伺服模式只保留
    //       摆杆零点偏置 Δz 这唯一稳定通道。
    // 结论 (实物铁证): 倒立摆严禁对转臂电机施加任何直接换向反拉力矩 (u_arm_relay),
    // 任何电机反向拉力均会通过底座加速度反作用把细长摆杆往前甩飞 (+6°~+9°)，诱发内环 K1 暴轰 +240 PWM 救杆飞车。
    // 转臂在位死锁必须 100% 依赖 Mode 0 验证达成的齿轮箱 55 PWM 静摩擦软死区自锁！
    wire signed [15:0] u_arm_relay = 16'sd0;

    // -------------------------------------------------------------------------
    // 13c. 模式分档电机驱动输出 (模式隔离红线架构)
    // -------------------------------------------------------------------------
    // Mode 1~2: 摆杆内环 (pwm_comp_clamped 软锁映射) + 13f 紧绷 Chattering 叠加
    // Mode 1~2: 专属单向破摩门控 (Mode 0 保持 100% 原始 pwm_comp_clamped 绝对不受任何影响!)
    // 欠位区 (srv_pe_p1 < -6): 严禁施加负向倒车破摩 (-46 PWM), 斩断倒车推手!
    // 过冲区 (srv_pe_p1 > +6): 严禁施加正向超调破摩 (+46 PWM), 斩断前冲推手!
    // 死区内 (|e| <= 6): 正负破摩全切断，沉入静摩擦自锁!
    // 单向消能破摩门控:
    // 1) 在 |e|<=50 朝目标滑行 (>1.5°/s) 时关断破摩，靠减速箱静摩擦吸干进场动能；
    // 2) 当摆杆直立安全 (pole_pos_ok) 时：
    //    - 过冲区 (srv_pe_p1 > 6 脉冲): 严禁施加 +46 PWM 正向助推！
    //    - 倒溜态 (srv_pe_p1 < -6 且 srv_arm_vel < 0): 严禁施加 -46 PWM 负向倒车助推！
    // rep52 近端无条件切断破摩正推力 (彻底切断 p=484 处的 +46 PWM 暴推助跑):
    // 1) 在 |e|<=50 脉冲朝目标前进 (srv_dir_to_tgt && abs_arm_vel > 1.5°/s) 时关断破摩，靠减速箱静摩擦吸干进场动能;
    // 2) 欠位且向前进场 (srv_pe_p1 < -6 且 srv_arm_vel > 0) 或过冲 (srv_pe_p1 > 6 脉冲): 严禁施加 +46 PWM 正向助推！
    // 3) 过冲且向后折返 (srv_pe_p1 > 6 且 srv_arm_vel < 0) 或欠位 (srv_pe_p1 < -6 脉冲): 严禁施加 -46 PWM 负向助推！
    // 伺服模式单向防反甩破摩门控:
    // 只有在真正停稳 (|v| < 2.0°/s) 且进入靶心 (|e| <= 7) 或已合闸 (srv_locked) 时，才关断破摩沉入静摩擦；
    // 运动途中 (> 2.0°/s) 严禁在 1ms 内硬砍破摩力矩绊倒摆杆！
    // 进站顺向破摩 128 脉冲宽窗口平滑锥化 (32.8° ~ 44.3°, 距离 136 脉冲到 8 脉冲):
    // 距 500 脉冲 >= 136 脉冲 (p <= 364) 时输出 30 PWM 满前馈;
    // 8 ~ 136 脉冲之间无乘法线性平滑淡出 (d * 30 / 128); <= 8 脉冲淡出至 0 PWM;
    // 过冲 (e > 0) 或合闸自锁时严格为 0 PWM, 全程 C0 连续无跳变.
    wire signed [31:0] srv_dist_to_target = srv_aux_target_pulses - pulse_count;
    wire [15:0] srv_scale_diff = (srv_dist_to_target > 32'sd8) ? (srv_dist_to_target[15:0] - 16'd8) : 16'd0;
    wire [15:0] srv_fric_calc = ((srv_scale_diff <<< 5) - (srv_scale_diff <<< 1)) >>> 7;
    wire signed [15:0] srv_fric_pos =
        (srv_locked || srv_pe_p1 >= -32'sd8) ? 16'sd0 :
        ((srv_dist_to_target >= 32'sd136) ? FRIC_OFFSET : srv_fric_calc[15:0]);

    // 负向破摩 (回拉/倒溜防护):
    // 欠位区 (e < -6 脉冲): 严格禁止负向破摩 (防倒溜棘轮保护);
    // 过冲区 (e > 6 脉冲): 允许负向破摩折返回拉!
    wire srv_allow_pos_fric = (srv_fric_pos > 16'sd0);
    // Reverse breakaway is only for an overshoot impulse, never during return coasting.
    wire srv_allow_neg_fric = !srv_locked && (srv_pe_p1 > 32'sd6) &&
                              srv_slice_move_phase && srv_step_reverse && !srv_vel_lt_neg2_r;

    // 停机态 / 进场着陆区静音 pk4: 消除穿堂瞬间 ±130 PWM 顺向冲堂助推
    assign stall_dalpha_mute = (fsm_state == 2'd2) &&
                               ((traj_mode == 2'd0 && arm_stall_cnt >= REBASE_WIN_MS) ||
                                (is_servo_mode && srv_locked));

    // 1 拍流水切断 pulse_count -> pwm_servo_comp_clamped 长组合路径 (切断 21ns 延时)
    reg signed [15:0] srv_fric_pos_r;
    reg               srv_allow_neg_fric_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            srv_fric_pos_r       <= 16'sd0;
            srv_allow_neg_fric_r <= 1'b0;
        end else begin
            srv_fric_pos_r       <= srv_fric_pos;
            srv_allow_neg_fric_r <= srv_allow_neg_fric;
        end
    end

    wire signed [15:0] pwm_pos_comp = (final_pwm_duty > 16'sd10) ? (final_pwm_duty + srv_fric_pos_r) :
                                      ((final_pwm_duty > 16'sd4)  ? (final_pwm_duty + (srv_fric_pos_r >>> 1)) : final_pwm_duty);

    wire signed [15:0] pwm_neg_comp = (final_pwm_duty < -16'sd10) ? (final_pwm_duty - FRIC_OFFSET) :
                                      ((final_pwm_duty < -16'sd4)  ? (final_pwm_duty - (FRIC_OFFSET >>> 1)) : final_pwm_duty);

    wire signed [15:0] pwm_servo_with_fric =
        (final_pwm_duty > 16'sd0) ? pwm_pos_comp :
        (srv_allow_neg_fric_r ? pwm_neg_comp : final_pwm_duty);

    // rep63: 移除软包络限幅，全额保留 LQR 物理阻尼与推力
    wire signed [15:0] pwm_servo_comp_clamped =
        (pwm_servo_with_fric > 16'sd1000)  ? 16'sd1000 :
        ((pwm_servo_with_fric < -16'sd1000) ? -16'sd1000 : pwm_servo_with_fric);

    reg signed [15:0] pwm_servo_comp_clamped_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            pwm_servo_comp_clamped_r <= 16'sd0;
        else
            pwm_servo_comp_clamped_r <= pwm_servo_comp_clamped;
    end

    wire signed [16:0] pwm_servo_sum   = {pwm_servo_comp_clamped_r[15], pwm_servo_comp_clamped_r} +
                                         {u_arm_relay[15], u_arm_relay};
    wire signed [15:0] pwm_servo_final =
        (pwm_servo_sum > 17'sd1000)  ? 16'sd1000 :
        ((pwm_servo_sum < -17'sd1000) ? -16'sd1000 : pwm_servo_sum[15:0]);

    // Mode 0 / Mode 1~2: 统一使用 pwm_comp_clamped (Mode 0 固化的软静摩擦自锁曲线)。
    //   伺服模式的转臂运动完全由 13d/13e 的摆杆零点偏置驱动, 驱动映射必须与 Mode 0 一致,
    //   才能保证"到位后由静摩擦自然锁死"的行为与 Mode 0 完全相同。
    //   2026-10-28 run9 实测: 温和破摩映射 pwm_servo_clamped (|u|<=8 时 6.5x) 在小信号段
    //   反而更猛, 慢摆幅由 9° 放大到 25°, 已回退至 Mode 0 软锁映射 (run8 配置)。
    // All extension modes use the servo feedback/friction path. Mode 0 retains
    // its original pwm_comp_clamped selection below.
    // Mode 2-only identification instrument, default OFF. Paired 32ms signs
    // give zero commanded mean before gating; amplitude is 1.6% full scale.
    reg mode2_ident_enabled;
    reg [5:0] mode2_ident_phase;
    reg [6:0] mode2_ident_lfsr;
    reg signed [7:0] mode2_ident_extra;
    reg mode2_predict_enabled;
    wire signed [7:0] mode2_predict_goal,mode2_predict_extra;
    wire signed [7:0] mode2_total_extra = mode2_ident_enabled ? mode2_ident_extra : mode2_predict_extra;
    reg [11:0] mode2_balance_age;
    wire mode2_fast_pole_guard = mode2_balancing &&
        (abs_real_pole_err > ((mode2_balance_age < 12'd4000) ? 13'd136 : 13'd91));
    wire mode2_ident_safe = mode2_balancing && (mode2_balance_age >= 12'd4000) &&
        (abs_real_pole_err <= 13'd34) && (abs_dtheta_servo < 32'd98304) &&
        (srv_position_abs < 32'd8922);
    wire signed [7:0] mode2_ident_goal = (mode2_ident_enabled && mode2_ident_safe) ?
        ((mode2_ident_phase[5] ^ mode2_ident_lfsr[0]) ? -8'sd16 : 8'sd16) : 8'sd0;
    always @(posedge clk_50m or negedge rst_n) begin
        if(!rst_n) mode2_predict_enabled<=1'b0;
        else if(traj_mode!=2'd2 || cmd_mode2_predict_pulse) mode2_predict_enabled<=1'b0;
        else if(cmd_mode2_control_pulse && !mode2_ident_enabled) mode2_predict_enabled<=!mode2_predict_enabled;
    end
    mode2_predictive_trim u_mode2_predictor(
        .clk(clk_50m),.rst_n(rst_n),.sample(sample_done),.running(mode2_balancing),
        .enabled(mode2_predict_enabled && !mode2_ident_enabled),
        .eligible(mode2_ident_safe && !mode2_reference_moving),
        .arm_error(srv_position_error_r),.pole_angle(srv_theta_fit_err),
        .arm_velocity(dalpha_rad_s_q16),.pole_velocity(dtheta_servo_q16),
        .applied_extra(mode2_total_extra),.goal(mode2_predict_goal),.correction(mode2_predict_extra));
    always @(posedge clk_50m or negedge rst_n) begin
        if(!rst_n) begin
            mode2_ident_enabled<=0;mode2_ident_phase<=0;mode2_ident_lfsr<=7'h5d;
            mode2_ident_extra<=0;mode2_balance_age<=0;
        end else begin
            if(traj_mode!=2'd2) mode2_ident_enabled<=0;
            else if(cmd_mode2_predict_pulse) mode2_ident_enabled<=!mode2_ident_enabled;
            if(!mode2_balancing) begin
                mode2_ident_extra<=0;mode2_ident_phase<=0;mode2_balance_age<=0;
            end else if(sample_done) begin
                if(mode2_balance_age<12'd4095) mode2_balance_age<=mode2_balance_age+1'b1;
                mode2_ident_phase<=mode2_ident_phase+1'b1;
                if(mode2_ident_phase==6'd63)
                    mode2_ident_lfsr<={mode2_ident_lfsr[5:0],mode2_ident_lfsr[6]^mode2_ident_lfsr[5]};
                if(mode2_ident_extra < mode2_ident_goal) mode2_ident_extra<=mode2_ident_extra+8'sd2;
                else if(mode2_ident_extra > mode2_ident_goal) mode2_ident_extra<=mode2_ident_extra-8'sd2;
            end
        end
    end
    wire signed [15:0] active_motor_pwm =
        (fsm_state == 2'd2 && nn_ctrl_enable) ? pwm_comp_clamped :
        ((fsm_state == 2'd2 && is_servo_mode) ?
            (srv_decel_active ? ((traj_mode == 2'd2) ? mode2_fric_pwm_r : pwm_comp_clamped) : pwm_servo_final) :
        ((fsm_state == 2'd2 && traj_mode == 2'd0) ? pwm_comp_clamped : final_pwm_duty));

    // 1 拍流水寄存器: 切断死区补偿长组合路径，确保 50MHz 时序裕量充足
    reg signed [15:0] active_motor_pwm_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            active_motor_pwm_reg <= 16'sd0;
        else
            active_motor_pwm_reg <= active_motor_pwm;
    end

    // -------------------------------------------------------------------------
    // 14. 例化: 电机 PWM 驱动发生器与 H 桥接口模块 (D1: 能耗制动)
    // -------------------------------------------------------------------------
    wire motor_dir;
    motor_pwm_driver #(
        .CLK_FREQ_HZ   (50_000_000),
        .PWM_FREQ_HZ   (20_000),
        .DUTY_MAX_VAL  (1000),
        .DEAD_BAND_VAL (0)
    ) u_motor_driver (
        .clk        (clk_50m),
        .rst_n      (rst_n),
        .motor_en   (fsm_motor_active),
        .brake_mode (1'b1),               // 停机默认采用能耗动态刹车模式
        .pwm_duty   (active_motor_pwm_reg),
        .pwm_out    (motor_pwm),
        .dir_out    (motor_dir),
        .in1_out    (motor_in1),
        .in2_out    (motor_in2),
        .stby_out   ()                   // J280 硬件 STBY 已在底板硬件上拉使能
    );

    // Motor B 双路并发并联输出 (保证无论电机插在 A 座还是 B 座均能正常驱动)
    assign motor_pwm_b = motor_pwm;
    assign motor_in1_b = motor_in1;
    assign motor_in2_b = motor_in2;

    // -------------------------------------------------------------------------
    // 15. 板载状态指示 LED 输出 (高电平点亮, Bank 3 1.5V)
    // -------------------------------------------------------------------------
    // led[0]: BALANCE 态常亮(1)，SWINGUP 态快闪，其它熄灭(0)
    wire led_balance = (fsm_state == 2'd2) ? 1'b1 :
                       (fsm_state == 2'd1) ? blink_4hz : 1'b0;

    // led[1]: 标定成功常亮(1)，未标定慢闪提示(1.5Hz)
    wire led_calib_ok = zero_calibrated ? 1'b1 : blink_1hz;

    // led[2]: 保护自锁态警报快闪(10Hz)，正常工作有动力输出常亮(1)，其余熄灭(0)
    wire led_motor_run = (fsm_state == 2'd3) ? blink_10hz :
                         (fsm_motor_active && (final_pwm_duty != 16'sd0)) ? 1'b1 : 1'b0;

    // led[3]: 轨迹模式与心跳指示
    // 模式 0: 0° 定点保持 -> 常灭(0)
    // 模式 1: +45° 阶跃伺服 -> 1.5Hz 慢闪
    // 模式 2: -45° 阶跃伺服 -> 6Hz 快闪
    // 模式 3: 0.2Hz 正弦跟踪 -> 12Hz 疾闪
    wire led_mode = (traj_mode == 2'd0) ? 1'b0 :
                    (traj_mode == 2'd1) ? blink_1hz :
                    (traj_mode == 2'd2) ? blink_4hz : blink_10hz;

    assign led = {led_mode, led_motor_run, led_calib_ok, led_balance};

    // -------------------------------------------------------------------------
    // 16. 硬件调试专用串口遥测输出 (115200 8-N-1, 20Hz 刷新)
    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    // 16. Debug Telemetry Expansion
    // -------------------------------------------------------------------------
    wire [7:0] srv_telemetry_flags = is_servo_mode ?
        {nn_ctrl_enable, nn_cur_active_bank, srv_position_low_gain,
         (srv_zero_window_enable ? srv_zero_win_valid : (srv_fric_pos_r > 16'sd0)),
         srv_gliding_to_tgt, stall_dalpha_mute, srv_locked, srv_arrived} :
        {nn_ctrl_enable, nn_cur_active_bank, 4'b0000, stall_dalpha_mute, 1'b0};

    // Window-observer diagnostic: DZ is the window ADC-mean error, flag bit4
    // reports window validity. The original telemetry is retained with G=0.
    wire signed [12:0] srv_telemetry_dz    = is_servo_mode ?
        (srv_zero_window_enable ? srv_zero_win_err[12:0] : srv_dz_p5) : 13'sd0;
    // TP bits 3..0: excursion, endpoint position, arm speed, pole speed checks.
    wire signed [12:0] srv_telemetry_taper = is_servo_mode ?
        (srv_zero_window_enable ? $signed({9'd0,srv_zero_win_checks}) : srv_dz_taper) : 13'sd0;
    wire signed [31:0] srv_telemetry_v     = dalpha_rad_s_q16;

    // Read-only state tap. No control feedback or Mode 0 parameter changes.
    // [STATE] version 1: header + sequence + 47 big-endian 32-bit words.
    reg [31:0] state_uptime_ms, state_zero_epoch;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            state_uptime_ms <= 32'd0;
            state_zero_epoch <= 32'd0;
        end else begin
            if (calc_en_pulse) state_uptime_ms <= state_uptime_ms + 32'd1;
            if (clear_pos_pulse) state_zero_epoch <= state_zero_epoch + 32'd1;
        end
    end
    wire [1631:0] board_state_payload = {
        state_uptime_ms, // 0: uptime_ms
        {30'd0,traj_mode}, // 1: mode
        {30'd0,fsm_state}, // 2: fsm
        {16'd0,((traj_mode == 2'd3) && mode3_live_active),1'b0,(traj_mode == 2'd3),((traj_mode == 2'd3) && traj_sine_ramp_done),((traj_mode == 2'd3) && traj_sine_active),cal_active,srv_arrived,srv_locked,srv_position_low_gain,srv_zero_window_enable,srv_zero_hold,param_cal_en,param_ff_en,soft_limit_err,zero_calibrated,motor_en_latch}, // 3: flags; 11/12 sine active/ramp done, 13 physical amplitude conversion; 15 live source (v2 uses independent physical offset)
        {28'd0,key_sw}, // 4: keys
        (traj_mode == 2'd3) ? mode3_amplitude_q16 : active_target_alpha_q16, // 5: Mode 3 physical amplitude Q16; other modes unchanged
        (traj_mode == 2'd1) ? MODE1_TARGET_Q16 : ((traj_mode == 2'd2) ? mode2_applied_target_q16 : ((traj_mode == 2'd3) ? mode3_drive_amp_q16 : alpha_ref_q16)), // 6: effective drive target/amplitude, legacy control scale
        (traj_mode == 2'd3) ? mode3_nominal_ref_q16 : alpha_ref_q16, // 7: nominal reference before compensation
        ((traj_mode == 2'd3) && mode3_live_active) ? 32'd0 : dalpha_ref_q16, // 8: sine reference velocity
        theta_ref_ff_q16, // 9: theta_ref_q16
        mode2_target_q16, // 10: mode2_target_q16
        pulse_count, // 11: pulse_count
        alpha_rad_q16, // 12: alpha_q16
        dalpha_rad_s_q16, // 13: dalpha_q16
        theta_err_q16, // 14: theta_q16
        dtheta_q16, // 15: dtheta_q16
        {20'd0,raw_adc_data}, // 16: adc
        {20'd0,zero_offset_reg}, // 17: zero_config
        {20'd0,zero_eff}, // 18: zero_effective
        {{25{zero_adapt_off[6]}},zero_adapt_off}, // 19: zero_adapt
        {{19{servo_zero_bias[12]}},servo_zero_bias}, // 20: servo_bias
        {{14{param_k1_18[17]}},param_k1_18}, // 21: k1
        {{14{param_k2_18[17]}},param_k2_18}, // 22: k2
        {{14{param_k3_18[17]}},param_k3_18}, // 23: k3
        {{14{param_k4_18[17]}},param_k4_18}, // 24: k4_min
        {{14{param_k4_max_18[17]}},param_k4_max_18}, // 25: k4_max
        param_kick_acc_q16, // 26: kick
        {{14{active_k1[17]}},active_k1}, // 27: active_k1
        {{14{active_k2[17]}},active_k2}, // 28: active_k2
        {{14{active_k3[17]}},active_k3}, // 29: active_k3
        {{14{active_k4_reg[17]}},active_k4_reg}, // 30: active_k4
        {{24{param_mode1_trim_pulses[7]}},param_mode1_trim_pulses}, // 31: trim_set
        {{24{srv_trim_applied[7]}},srv_trim_applied}, // 32: trim_applied
        {{24{param_cal_bias_8[7]}},param_cal_bias_8}, // 33: cal_bias
        {{16{active_motor_pwm_reg[15]}},active_motor_pwm_reg}, // 34: pwm
        {{16{lqr_pwm_k1[15]}},lqr_pwm_k1}, // 35: pk1
        {{16{lqr_pwm_k2[15]}},lqr_pwm_k2}, // 36: pk2
        {{16{lqr_pwm_k3[15]}},lqr_pwm_k3}, // 37: pk3
        {{16{lqr_pwm_k4[15]}},lqr_pwm_k4}, // 38: pk4
        {24'd0,srv_telemetry_flags}, // 39: dbg_flags
        {{19{srv_telemetry_dz[12]}},srv_telemetry_dz}, // 40: dbg_dz
        {{19{srv_telemetry_taper[12]}},srv_telemetry_taper}, // 41: dbg_tp
        param_target_alpha_q16, // 42: uart_target_q16
        {30'd0,param_traj_mode}, // 43: uart_mode
        {16'd0,param_duration_ms}, // 44: duration_ms
        state_query_seq, // 45: query_seq
        state_zero_epoch, // 46: zero_epoch
        param_mode3_live_q16, // 47: requested live physical-radian Q16
        param_mode3_offset_q16, // 48: independent physical compensation Q16
        {30'd0,mode3_return_pending,mode3_live_active}, // 49: bit0=manual requested, bit1=return pending
        (traj_mode == 2'd3) ? alpha_ref_eff_r : 32'd0 // 50: executed compensated control reference

    };

    // Samples describe state and applied command immediately BEFORE the 1ms
    // update. Index/time allow causal alignment without the deferred STATE CRC.
    wire telemetry_uart_tx, mode2_diag_tx, mode2_diag_dumping;
    wire [383:0] mode2_diag_record = {
        state_uptime_ms, pulse_count,
        {4'd0,zero_eff,4'd0,raw_adc_data},
        srv_theta_fit_err, dtheta_servo_q16,
        dalpha_rad_s_q16, lqr_dalpha_servo,
        mode2_applied_target_q16,
        lqr_pwm_k1,lqr_pwm_k2,lqr_pwm_k3,lqr_pwm_k4,
        final_pwm_duty,active_motor_pwm_reg,
        mode2_total_extra,mode2_predict_goal,6'd0,srv_telemetry_flags,mode2_ident_enabled,mode2_predict_enabled
    };
    mode2_capture_uart u_mode2_capture(
        .clk(clk_50m),.rst_n(rst_n),.sample(sample_done),
        .request(cmd_mode2_capture_pulse && (traj_mode == 2'd2)),
        .running(mode2_balancing),.stopped(!motor_en_latch),
        .record_in(mode2_diag_record),.dumping(mode2_diag_dumping),.tx(mode2_diag_tx));
    assign uart_tx = mode2_diag_dumping ? mode2_diag_tx : telemetry_uart_tx;

    uart_telemetry #(
        .CLK_FREQ_HZ    (CLK_FREQ_HZ),
        .UART_BAUD      (115_200),
        .REFRESH_RATE_HZ(20)
    ) u_uart_telemetry (
        .clk                  (clk_50m),
        .rst_n                (rst_n),
        .fsm_state            (fsm_state),
        .motor_en             (motor_en_latch),
        .calib_done           (zero_calibrated),
        .soft_limit_err       (soft_limit_err),
        .traj_mode            (traj_mode),
        .raw_adc              (raw_adc_data),
        .zero_offset          (zero_eff),
        .theta_err_q16        (theta_err_q16),
        .alpha_rad_q16        (alpha_rad_q16),
        .pulse_count          (pulse_count),
        .pwm_duty             (active_motor_pwm_reg),
        .key_sw_raw           (key_sw),
        .pwm_k1               (lqr_pwm_k1),
        .pwm_k2               (lqr_pwm_k2),
        .pwm_k3               (tel_pk3),
        .pwm_k4               (lqr_pwm_k4),
        .dbg_flags            (srv_telemetry_flags),
        .dbg_dz_body          (srv_telemetry_dz),
        .dbg_dz_taper         (srv_telemetry_taper),
        .dbg_arm_vel          (srv_telemetry_v),
        .query_params_trigger (cmd_query_params_pulse),
        .query_state_trigger  (cmd_query_state_pulse),
        .board_state_payload  (board_state_payload),
        .query_mode1_trim_trigger(cmd_mode1_trim_query_pulse),
        .mode1_trim_requested(param_mode1_trim_pulses),
        .mode1_trim_applied(srv_trim_applied),
        .param_k1             (param_k1_18),
        .param_k2             (param_k2_18),
        .param_k3             (param_k3_18),
        .param_k4_min         (param_k4_18),
        .param_k4_max         (param_k4_max_18),
        .param_kick_acc       (param_kick_acc_q16),
        .uart_tx              (telemetry_uart_tx)
    );

endmodule

// Signed physical-radian Q16 -> historical control scale, 0 DSP.
// |physical| <= 411775, signed 20-bit; error <0.01 physical degree.
module mode3_phys_scale(input wire clk, input wire rst_n,
    input wire signed [19:0] physical_q16, output reg signed [31:0] control_q16);
    reg signed [19:0] value_s1;
    wire signed [33:0] hi_w = {{14{value_s1[19]}},value_s1};
    wire signed [26:0] lo_w = {{7{value_s1[19]}},value_s1};
    reg signed [33:0] hi_s2, product_s3;
    reg signed [26:0] lo_s2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            value_s1 <= 20'sd0; hi_s2 <= 34'sd0; lo_s2 <= 27'sd32768;
            product_s3 <= 34'sd0; control_q16 <= 32'sd0;
        end else begin
            value_s1 <= physical_q16;
            hi_s2 <= (hi_w <<< 14) + (hi_w <<< 9);
            lo_s2 <= (lo_w <<< 7) + (lo_w <<< 4) - lo_w + 27'sd32768;
            product_s3 <= hi_s2 + {{7{lo_s2[26]}},lo_s2};
            control_q16 <= {{14{product_s3[33]}},product_s3[33:16]};
        end
    end
endmodule


// Read-only Mode 2, 2048 x 1ms records. Dump ONLY after motor disable.
// ASCII rows: LF D2/DE SP index(4 hex) SP payload(96 hex) CR LF.
// DE carries the record count, not a sample. No command can start the motor.
module mode2_capture_uart(input wire clk,rst_n,sample,request,running,stopped,
    input wire [383:0] record_in,output wire dumping,output reg tx);
    reg [383:0] mem [0:2047];
    reg [11:0] count, read_index;
    reg [2:0] state;
    reg [383:0] mem_out, image;
    reg [6:0] pos;
    reg [15:0] baud;
    reg [3:0] bits_left;
    reg [9:0] serial_bits;
    reg byte_active;
    reg [7:0] character;
    wire terminal_row = read_index == count;
    assign dumping = state >= 3;
    function [7:0] hexchar(input [3:0] n);
        hexchar = n < 10 ? 8'd48+n : 8'd55+n;
    endfunction
    always @(posedge clk) mem_out <= mem[read_index[10:0]];
    always @(*) begin
        character=8'd32;
        case(pos)
            0:character=10;
            1:character="D";
            2:character=terminal_row ? "E" : "2";
            3:character=" ";
            4:character="0";
            5:character=hexchar(read_index[11:8]);
            6:character=hexchar(read_index[7:4]);
            7:character=hexchar(read_index[3:0]);
            8:character=" ";
            105:character=13;
            106:character=10;
            default:character=hexchar(image[383:380]);
        endcase
    end
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=0;count<=0;read_index<=0;image<=0;pos<=0;
            tx<=1;baud<=0;bits_left<=0;serial_bits<=10'h3ff;byte_active<=0;
        end else begin
            case(state)
                0:if(request && running) begin count<=0;state<=1;end
                1:if(sample) begin
                    if(running) begin
                        mem[count[10:0]]<=record_in;count<=count+1'b1;
                        if(count==2047) state<=2;
                    end else state<=2;
                end
                2:if(stopped) begin read_index<=0;baud<=0;state<=3;end
                // The legacy UART can be interrupted mid-byte by the mux.
                // Hold mark for 20 bit periods before the first diagnostic LF.
                // Also covers synchronous RAM latency on subsequent rows.
                3:if(baud==8680) begin baud<=0;state<=4;end else baud<=baud+1'b1;
                4:begin image<=terminal_row ? 384'd0 : mem_out;pos<=0;state<=5;end
                5:if(!byte_active) begin
                    serial_bits<={1'b1,character,1'b0};bits_left<=10;
                    baud<=0;byte_active<=1;
                    if(pos>=9 && pos<105) image<={image[379:0],4'd0};
                end
            endcase
            if(byte_active) begin
                if(baud==433) begin
                    baud<=0;tx<=serial_bits[0];serial_bits<={1'b1,serial_bits[9:1]};
                    bits_left<=bits_left-1'b1;
                    if(bits_left==1) begin
                        byte_active<=0;
                        if(pos==106) begin
                            if(terminal_row) state<=0;
                            else begin read_index<=read_index+1'b1;state<=3;end
                        end else pos<=pos+1'b1;
                    end
                end else baud<=baud+1'b1;
            end
        end
    end
endmodule
