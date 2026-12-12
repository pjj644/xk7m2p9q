// =============================================================================
// 模块名称: j280_hw_top (精简 Mode 2 定点 + 神经网络主控 + 对比/看门狗 LQR 顶层)
// 目标芯片: 高云 GW2A-LV55PG484C8/I7 (GW2A-55C)
// 功能描述:
//   J280 旋转倒立摆定点姿态控制系统硬件顶层模块，精简聚焦于：
//   1. 1ms (1000Hz) 硬件实时控制流水线与 3PA1030 并行 ADC / 编码器同步采样
//   2. 非线性能量泵自主起摆 (swing_up_ctrl) + 四态安全监控 FSM (ctrl_fsm)
//   3. 单一 Mode 2 任意定点目标保持 + 平滑斜坡跟踪 (traj_gen) + 'Z'/'R' 归零复位
//   4. 6-32-32-1 Q8.8 零 DSP 神经网络默认主控 (DEFAULT_NN_EN=1)，支持 Ping-Pong
//      BSRAM 串口在线热更新 (0xEA 0xAE) 与 [-14, +14] PWM 静摩擦自锁死区
//   5. 精简固化 Mode 2 对比/托底 LQR 核：支持串口 'N' 热切换与 6.0° 硬件单拍脱扣接管
// =============================================================================

module j280_hw_top #(
    parameter integer       CLK_FREQ_HZ           = 50_000_000,         // 系统时钟频率
    parameter integer       TIMER_1MS_LIMIT       = 50_000_000 / 1000,  // 1ms 控制节拍分频上限
    parameter integer       CALIB_DEBOUNCE_CYCLES = 1_000_000,          // 按键消抖阈值 (20ms)
    parameter signed [31:0] ARM_SOFT_LIMIT_Q16    = 32'sd1647096,       // 转臂软限位阈值 (±4 圈)
    parameter integer       ADC_WIDTH             = 10,                 // ADC 输入位宽 (硬件 10 位; TB 可配 12 位)
    parameter integer       DEFAULT_NN_EN         = 1,                  // 上电默认启用 NN (1: NN 主控, 0: 对比 LQR)
    parameter integer       UART_BAUD             = 3_000_000,          // 串口波特率 (实测 CH340 物理极限无误码 3Mbps)
    parameter integer       TELEM_RATE_HZ         = 1000                // 遥测流帧率 (Hz)
)(
    // 系统时钟与复位
    input  wire                   clk_50m,        // 板载 50MHz 有源晶振 (M19)
    input  wire                   rst_n,          // 硬件复位按键 (AB3, 低有效)

    // 用户交互点动按键 (Bank 3 1.5V, 低有效)
    // key_sw[0]: SW1 (启停/急停), key_sw[1]: SW2 (编码器及目标归零),
    // key_sw[2]: SW3 (倒立零位标定), key_sw[3]: SW4 (保留)
    input  wire [3:0]             key_sw,

    // 直流电机驱动接口引脚 (TB6612FNG, Motor A & Motor B, Bank 4 3.3V)
    output wire                   motor_pwm,      // PWMA 脉冲引脚 (Y18)
    output wire                   motor_in1,      // AIN1 转向引脚 (Y17)
    output wire                   motor_in2,      // AIN2 转向引脚 (Y19)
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
    // led[0]: U18 (平衡), led[1]: U19 (标定), led[2]: U17 (运行/报警), led[3]: T17 (NN/LQR状态)
    output wire [3:0]             led,

    // 硬件调试串口接口引脚
    output wire                   uart_tx,        // K20 (遥测发送)
    input  wire                   uart_rx         // J20 (指令与权重热更新接收)
);

    // -------------------------------------------------------------------------
    // 1. 1ms (1000Hz) 控制主时钟节拍发生器与运行时间计数
    // -------------------------------------------------------------------------
    reg [23:0] timer_1ms_cnt;
    reg        calc_en_pulse;
    reg [31:0] state_uptime_ms;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            timer_1ms_cnt   <= 24'd0;
            calc_en_pulse   <= 1'b0;
            state_uptime_ms <= 32'd0;
        end else begin
            if (timer_1ms_cnt >= TIMER_1MS_LIMIT - 1) begin
                timer_1ms_cnt   <= 24'd0;
                calc_en_pulse   <= 1'b1;
                state_uptime_ms <= state_uptime_ms + 32'd1;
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

    reg [ADC_WIDTH-1:0] adc_data_sync;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            adc_data_sync <= {ADC_WIDTH{1'b0}};
        else
            adc_data_sync <= adc_data_in;
    end

    // 硬件为 10 位 (ADC_WIDTH=10) 时左移 2 位对齐 12 位标准量程 (0~4095)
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
                        key_pulse[k]     <= 1'b1;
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
    // 4. 串口指令解析器 (严格对齐冻结端口契约)
    // -------------------------------------------------------------------------
    localparam [11:0] DEF_ZERO_OFFSET = 12'd3196;

    wire [11:0]       raw_adc_data;
    reg               adc_has_sampled;
    reg  [11:0]       zero_offset_reg;
    reg               zero_calibrated;
    reg               motor_en_latch;

    wire              cmd_sw1_pulse;
    wire              cmd_sw2_pulse;
    wire              cmd_sw3_pulse;
    wire              cmd_reset_pulse;
    wire              cmd_motor_start_pulse;
    wire              cmd_motor_stop_pulse;
    wire              cmd_nn_toggle_pulse;
    wire              cmd_query_state_pulse;
    wire signed [31:0] param_target_alpha_q16;
    wire              cmd_traj_target_pulse;
    wire [11:0]       param_zero_offset_12;
    wire              param_zero_updated_pulse;
    wire [7:0]        rx_byte_mon;
    wire              rx_byte_valid_mon;

    wire sw3_trigger = key_pulse[2] | cmd_sw3_pulse;
    wire [11:0] sw3_calib_val = ((raw_adc_data < 12'd1800) || (raw_adc_data > 12'd3900)) ?
                                (raw_adc_data + 12'd2280) : raw_adc_data;

    uart_cmd_rx #(
        .CLK_FREQ_HZ    (CLK_FREQ_HZ),
        .UART_BAUD      (UART_BAUD),
        .DEF_ZERO_OFFSET(DEF_ZERO_OFFSET)
    ) u_cmd_rx (
        .clk                     (clk_50m),
        .rst_n                   (rst_n),
        .uart_rx                 (uart_rx),
        .hw_calib_zero_in        (sw3_calib_val),
        .hw_calib_pulse_in       (sw3_trigger && adc_has_sampled),
        .cmd_sw1_pulse           (cmd_sw1_pulse),
        .cmd_sw2_pulse           (cmd_sw2_pulse),
        .cmd_sw3_pulse           (cmd_sw3_pulse),
        .cmd_reset_pulse         (cmd_reset_pulse),
        .cmd_motor_start_pulse   (cmd_motor_start_pulse),
        .cmd_motor_stop_pulse    (cmd_motor_stop_pulse),
        .cmd_nn_toggle_pulse     (cmd_nn_toggle_pulse),
        .cmd_query_state_pulse   (cmd_query_state_pulse),
        .param_target_alpha_q16  (param_target_alpha_q16),
        .cmd_traj_target_pulse   (cmd_traj_target_pulse),
        .param_zero_offset_12    (param_zero_offset_12),
        .param_zero_updated_pulse(param_zero_updated_pulse),
        .rx_byte_mon             (rx_byte_mon),
        .rx_byte_valid_mon       (rx_byte_valid_mon)
    );

    // -------------------------------------------------------------------------
    // 4b. 启停仲裁、编码器/'Z'/'R' 归零与 Mode 2 目标位置寄存器
    // -------------------------------------------------------------------------
    // 无论电机使能与否，'Z' (cmd_sw2_pulse) 与 SW2 (key_pulse[1]) 均清零编码器并复位目标至 0°
    wire clear_pos_pulse = key_pulse[1] | cmd_sw2_pulse;

    wire motor_stop_event  = (key_pulse[0] && motor_en_latch) ||
                             (cmd_sw1_pulse && motor_en_latch) ||
                             cmd_motor_stop_pulse;

    wire motor_start_event = (key_pulse[0] && !motor_en_latch) ||
                             (cmd_sw1_pulse && !motor_en_latch) ||
                             cmd_motor_start_pulse;

    wire [1:0] fsm_state;
    wire       sample_done;
    wire       fsm_motor_active;
    wire       reset_integral_pulse;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            motor_en_latch <= 1'b0;
        end else if (motor_stop_event) begin
            motor_en_latch <= 1'b0;
        end else if (motor_start_event) begin
            if (zero_calibrated)
                motor_en_latch <= 1'b1;
        end
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            adc_has_sampled <= 1'b0;
        else if (sample_done)
            adc_has_sampled <= 1'b1;
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            zero_offset_reg <= DEF_ZERO_OFFSET;
            zero_calibrated <= 1'b1;
        end else if (param_zero_updated_pulse) begin
            zero_offset_reg <= param_zero_offset_12;
            zero_calibrated <= 1'b1;
        end else if (sw3_trigger && adc_has_sampled) begin
            zero_offset_reg <= sw3_calib_val;
            zero_calibrated <= 1'b1;
        end
    end

    // 1 拍流水寄存 zero_eff，切断零位寄存器到 ADC 差分链的组合路径
    reg [11:0] zero_eff_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            zero_eff_r <= DEF_ZERO_OFFSET;
        else
            zero_eff_r <= zero_offset_reg;
    end
    wire [11:0] zero_eff = zero_eff_r;

    // Mode 2 设定目标角与编码器清零纪元
    reg signed [31:0] mode2_target_q16;
    reg [7:0]         state_zero_epoch;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            mode2_target_q16 <= 32'sd0;
            state_zero_epoch <= 8'd0;
        end else begin
            if (clear_pos_pulse) begin
                mode2_target_q16 <= 32'sd0;
                state_zero_epoch <= state_zero_epoch + 8'd1;
            end else if (cmd_reset_pulse) begin
                mode2_target_q16 <= 32'sd0;
            end else if (cmd_traj_target_pulse) begin
                mode2_target_q16 <= param_target_alpha_q16;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 5. 例化: 摆杆角度传感器采集解算模块
    // -------------------------------------------------------------------------
    wire signed [31:0] theta_err_q16;
    wire signed [31:0] dtheta_q16;

    angle_sensor_reader #(
        .CLK_FREQ_HZ   (50_000_000),
        .SPI_SCLK_HZ   (2_500_000),
        .ADC_RESOLUTION(12),
        .INVERT_DIR    (0)
    ) u_angle_sensor (
        .clk            (clk_50m),
        .rst_n          (rst_n),
        .calc_en        (calc_en_pulse),
        .spi_cs_n       (),
        .spi_sclk       (),
        .spi_miso       (1'b0),
        .zero_offset_raw(zero_eff),
        .ext_raw_valid  (calc_en_pulse),
        .ext_raw_data   (par_raw_adc_12bit),
        .raw_adc_data   (raw_adc_data),
        .theta_err_q16  (theta_err_q16),
        .dtheta_q16     (dtheta_q16),
        .sample_done    (sample_done)
    );

    // -------------------------------------------------------------------------
    // 6. 神经网络控制尺度参数与强制使能线声明 (入衡武装与看门狗实现于 Section 12)
    // -------------------------------------------------------------------------
    localparam integer NN_ENC_SCALE_SHIFT = (ADC_WIDTH >= 12) ? 2 : 0;

    wire       cmd_nn_force_en_pulse;
    wire       cmd_nn_force_en_val;

    // -------------------------------------------------------------------------
    // 7. 例化: 电机编码器 4 倍频与数字滤波测速测角模块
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
        .clk             (clk_50m),
        .rst_n           (rst_n),
        .enc_a_raw       (enc_a),
        .enc_b_raw       (enc_b),
        .enc_z_raw       (1'b0),
        .clear_pos       (clear_pos_pulse),
        .calc_en         (sample_done),
        .pulse_count     (pulse_count),
        .alpha_rad_q16   (alpha_rad_q16),
        .dalpha_rad_s_q16(dalpha_rad_s_q16),
        .speed_pps       (),
        .dir_flag        ()
    );

    // 转臂软限位保护判定 (±4 圈)
    wire soft_limit_err = (alpha_rad_q16 > ARM_SOFT_LIMIT_Q16) || (alpha_rad_q16 < -ARM_SOFT_LIMIT_Q16);

    // -------------------------------------------------------------------------
    // 8. 例化: 精简 Mode 2 目标斜坡轨迹发生器 (0 DSP)
    // -------------------------------------------------------------------------
    wire               mode2_balancing = (fsm_state == 2'd2) && fsm_motor_active;
    wire signed [31:0] mode2_applied_target_q16;
    wire               mode2_reference_moving;

    traj_gen #(
        .CLK_FREQ_HZ  (CLK_FREQ_HZ),
        .UPDATE_HZ    (1000),
        .SLEW_STEP_Q16(32'sd6)
    ) u_traj_gen (
        .clk               (clk_50m),
        .rst_n             (rst_n),
        .calc_en           (sample_done),
        .clear_pos         (clear_pos_pulse),
        .balancing         (mode2_balancing),
        .target_alpha_q16  (mode2_target_q16),
        .applied_target_q16(mode2_applied_target_q16),
        .reference_moving  (mode2_reference_moving)
    );

    // -------------------------------------------------------------------------
    // 9. 例化: 非线性能量泵自主起摆控制器
    // -------------------------------------------------------------------------
    wire signed [15:0] swing_pwm_duty;
    wire               swing_energy_deficit;
    wire               swing_calc_done;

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
        .kick_acc_q16_in (32'sd857222),
        .pwm_swing_duty  (swing_pwm_duty),
        .energy_deficit  (swing_energy_deficit),
        .calc_done       (swing_calc_done)
    );

    // -------------------------------------------------------------------------
    // 10. 平衡捕获软接入与硬件对齐传感器调理流水线 (对齐 simulation/nn_env.py)
    // -------------------------------------------------------------------------
    wire               traj_sync_pulse;
    wire               is_in_balance_zone;
    wire               lqr_en;
    wire               swing_en;
    wire signed [15:0] final_pwm_duty;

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

    // 10a. 摆杆 4 点滑动均值 + ±0.450° (515 Q16) 1-LSB 软死区
    reg signed [31:0] theta_pipe_mode0 [0:3];
    wire signed [33:0] theta_sum_4tap = theta_pipe_mode0[0] + theta_pipe_mode0[1] +
                                        theta_pipe_mode0[2] + theta_pipe_mode0[3];
    wire signed [31:0] theta_filtered_mode0 = theta_sum_4tap >>> 2;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            theta_pipe_mode0[0] <= 32'sd0;
            theta_pipe_mode0[1] <= 32'sd0;
            theta_pipe_mode0[2] <= 32'sd0;
            theta_pipe_mode0[3] <= 32'sd0;
        end else if (sample_done) begin
            theta_pipe_mode0[0] <= theta_err_q16;
            theta_pipe_mode0[1] <= theta_pipe_mode0[0];
            theta_pipe_mode0[2] <= theta_pipe_mode0[1];
            theta_pipe_mode0[3] <= theta_pipe_mode0[2];
        end
    end

    wire signed [31:0] theta_smooth_curr = (fsm_state == 2'd2) ? theta_filtered_mode0 : theta_err_q16;

    localparam signed [31:0] THETA_DEADZONE_1LSB_Q16 = 32'sd515; // ±0.450° 软死区
    wire signed [31:0] theta_err_deadzone =
        (theta_smooth_curr > THETA_DEADZONE_1LSB_Q16)  ? (theta_smooth_curr - THETA_DEADZONE_1LSB_Q16) :
        ((theta_smooth_curr < -THETA_DEADZONE_1LSB_Q16) ? (theta_smooth_curr + THETA_DEADZONE_1LSB_Q16) : 32'sd0);

    // 10b. 摆杆微动角速度 C0 连续软衰减 (|dtheta| <= 0.45 rad/s 时衰减 50%)
    wire [31:0] abs_dtheta = dtheta_q16[31] ? (-dtheta_q16) : dtheta_q16;
    wire signed [31:0] dtheta_soft =
        (abs_dtheta <= 32'sd29491) ? (dtheta_q16 >>> 1) :
        (dtheta_q16[31] ? (dtheta_q16 + 32'sd14745) : (dtheta_q16 - 32'sd14745));

    // 10c. 转臂位置误差 (无非物理 ±4.5° 外死区，完整保留靶心分辨率) 与速度混合阻尼通道
    localparam signed [31:0] ARM_ERR_SAT_Q16 = 32'sd34314;   // ±30.0° 控制尺度限幅
    localparam signed [31:0] ARM_VEL_SAT_Q16 = 32'sd229376;  // ±3.5 rad/s 速度限幅

    reg signed [31:0] srv_position_error_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            srv_position_error_r <= 32'sd0;
        else if (clear_pos_pulse)
            srv_position_error_r <= 32'sd0;
        else
            srv_position_error_r <= alpha_rad_q16 - mode2_applied_target_q16;
    end

    wire signed [31:0] alpha_err_clamped =
        (srv_position_error_r > ARM_ERR_SAT_Q16)  ? ARM_ERR_SAT_Q16 :
        ((srv_position_error_r < -ARM_ERR_SAT_Q16) ? -ARM_ERR_SAT_Q16 : srv_position_error_r);

    wire signed [31:0] dalpha_err_clamped =
        (dalpha_rad_s_q16 > ARM_VEL_SAT_Q16)  ? ARM_VEL_SAT_Q16 :
        ((dalpha_rad_s_q16 < -ARM_VEL_SAT_Q16) ? -ARM_VEL_SAT_Q16 : dalpha_rad_s_q16);

    reg signed [31:0] lqr_alpha_err_q16;
    reg signed [31:0] lqr_dalpha_err_q16;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            lqr_alpha_err_q16  <= 32'sd0;
            lqr_dalpha_err_q16 <= 32'sd0;
        end else begin
            lqr_dalpha_err_q16 <= dalpha_err_clamped;
            case (catch_cnt[9:8])
                2'b00:   lqr_alpha_err_q16 <= alpha_err_clamped >>> 1;
                2'b01:   lqr_alpha_err_q16 <= (alpha_err_clamped >>> 1) + (alpha_err_clamped >>> 2);
                default: lqr_alpha_err_q16 <= alpha_err_clamped;
            endcase
        end
    end

    reg signed [31:0] mode2_damping_velocity;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            mode2_damping_velocity <= 32'sd0;
        else if (!fsm_motor_active || (fsm_state != 2'd2) || clear_pos_pulse)
            mode2_damping_velocity <= lqr_dalpha_err_q16;
        else if (sample_done)
            mode2_damping_velocity <= mode2_damping_velocity +
                ((lqr_dalpha_err_q16 - mode2_damping_velocity) >>> 2);
    end
    wire signed [31:0] mode2_damping_blend = (lqr_dalpha_err_q16 >>> 2) +
        mode2_damping_velocity - (mode2_damping_velocity >>> 2);

    // -------------------------------------------------------------------------
    // 11. 精简对比 / 硬件脱扣托底 LQR 姿态控制核 (固定 Mode 2 localparam 增益)
    // -------------------------------------------------------------------------
    localparam signed [17:0] LQR_MODE2_K1      = -18'sd26000;
    localparam signed [17:0] LQR_MODE2_K2      = -18'sd1200;
    localparam signed [17:0] LQR_MODE2_K3_TERM = -18'sd6000;
    localparam signed [17:0] LQR_MODE2_K4_INIT = -18'sd2200;
    localparam signed [17:0] LQR_MODE2_K4_TERM = -18'sd9600;

    reg signed [17:0] lqr_k3_reg;
    reg signed [17:0] lqr_k4_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            lqr_k3_reg <= 18'sd0;
            lqr_k4_reg <= LQR_MODE2_K4_INIT;
        end else if (reset_integral_pulse || !fsm_motor_active || (fsm_state != 2'd2) || clear_pos_pulse) begin
            lqr_k3_reg <= 18'sd0;
            lqr_k4_reg <= LQR_MODE2_K4_INIT;
        end else if (sample_done) begin
            if (lqr_k3_reg > LQR_MODE2_K3_TERM)
                lqr_k3_reg <= lqr_k3_reg - 18'sd20;
            if (lqr_k4_reg > LQR_MODE2_K4_TERM)
                lqr_k4_reg <= lqr_k4_reg - 18'sd20;
        end
    end

    wire signed [15:0] lqr_pwm_duty;
    wire               lqr_calc_done;

    furuta_lqr_ctrl u_lqr_core (
        .clk       (clk_50m),
        .rst_n     (rst_n),
        .calc_en   (sample_done),
        .k1_in     (LQR_MODE2_K1),
        .k2_in     (LQR_MODE2_K2),
        .k3_in     (lqr_k3_reg),
        .k4_in     (lqr_k4_reg),
        .theta_err (theta_err_deadzone),
        .dtheta    (dtheta_soft),
        .alpha_err (lqr_alpha_err_q16),
        .dalpha    (mode2_damping_blend),
        .alpha_int (32'sd0),
        .pwm_duty  (lqr_pwm_duty),
        .calc_done (lqr_calc_done),
        .pwm_k1    (),
        .pwm_k2    (),
        .pwm_k3    (),
        .pwm_k4    ()
    );

    // -------------------------------------------------------------------------
    // 12. 6-32-32-1 定点 Q8.8 神经网络姿态控制核 + Phase 2 (0-DSP 16.55Hz 陷波 / 0-Lag / 安全武装看门狗)
    // -------------------------------------------------------------------------
    reg [8:0] sample_done_d;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            sample_done_d <= 9'd0;
        else
            sample_done_d <= {sample_done_d[7:0], sample_done};
    end

    // 12a. 0-DSP Q24 CSD 16.55 Hz (Q=1.81) 柔性模态双二阶陷波器 (仅 NN 支路, LQR 保持原样)
    // b0 = 1 - 2^-5 + 2^-8 - 2^-11 = 0.972168; na1 = 2 - 2^-4 - 2^-8 + 2^-12 = 1.933838
    wire signed [39:0] nn_notch_x_q24 = $signed({theta_err_q16, 8'd0});
    reg  signed [39:0] nn_notch_x_cur_q24;
    reg  signed [39:0] nn_notch_x1_q24;
    reg  signed [39:0] nn_notch_x2_q24;
    reg  signed [39:0] nn_notch_y1_q24;
    reg  signed [39:0] nn_notch_y2_q24;
    reg  signed [39:0] nn_notch_a_q24;
    reg  signed [39:0] nn_notch_b_q24;
    reg                nn_notch_bypass_r;
    reg  signed [31:0] nn_notch_out_q16;

    wire signed [39:0] nn_notch_y_next_q24 =
        nn_notch_y2_q24 +
        nn_notch_a_q24 - (nn_notch_a_q24 >>> 5) + (nn_notch_a_q24 >>> 8) - (nn_notch_a_q24 >>> 11) +
        (nn_notch_b_q24 <<< 1) - (nn_notch_b_q24 >>> 4) - (nn_notch_b_q24 >>> 8) + (nn_notch_b_q24 >>> 12);

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            nn_notch_x_cur_q24 <= 40'sd0;
            nn_notch_x1_q24    <= 40'sd0;
            nn_notch_x2_q24    <= 40'sd0;
            nn_notch_y1_q24    <= 40'sd0;
            nn_notch_y2_q24    <= 40'sd0;
            nn_notch_a_q24     <= 40'sd0;
            nn_notch_b_q24     <= 40'sd0;
            nn_notch_bypass_r  <= 1'b1;
            nn_notch_out_q16   <= 32'sd0;
        end else begin
            if (sample_done) begin
                nn_notch_x_cur_q24 <= nn_notch_x_q24;
                nn_notch_a_q24     <= nn_notch_x_q24 + nn_notch_x2_q24 - (nn_notch_y2_q24 <<< 1);
                nn_notch_b_q24     <= nn_notch_y1_q24 - nn_notch_x1_q24;
                nn_notch_bypass_r  <= (fsm_state != 2'd2) || !fsm_motor_active || reset_integral_pulse;
            end
            if (sample_done_d[0]) begin
                if (nn_notch_bypass_r) begin
                    // 非平衡态与刚入衡首拍直接跟踪 theta_err_q16 并预装载 DC 稳态, 避免起摆大阶跃激起陷波振铃
                    nn_notch_x2_q24  <= nn_notch_x_cur_q24;
                    nn_notch_x1_q24  <= nn_notch_x_cur_q24;
                    nn_notch_y2_q24  <= nn_notch_x_cur_q24;
                    nn_notch_y1_q24  <= nn_notch_x_cur_q24;
                    nn_notch_out_q16 <= nn_notch_x_cur_q24[39:8];
                end else begin
                    nn_notch_x2_q24  <= nn_notch_x1_q24;
                    nn_notch_x1_q24  <= nn_notch_x_cur_q24;
                    nn_notch_y2_q24  <= nn_notch_y1_q24;
                    nn_notch_y1_q24  <= nn_notch_y_next_q24;
                    nn_notch_out_q16 <= nn_notch_y_next_q24[39:8];
                end
            end
        end
    end

    // 12b. NN 专属 4-Tap MA + ±0.450° (515 Q16) 软死区 + 0-DSP 8-Tap*125 + 7872/65536 IIR 角速度 (与 ma4 同拍对齐)
    reg signed [31:0] nn_theta_pipe [0:3];
    reg signed [31:0] nn_theta_hist [0:7];
    reg signed [31:0] nn_dtheta_diff_r;
    reg signed [31:0] nn_dtheta_raw_r;
    reg signed [47:0] nn_dtheta_err_r;
    reg signed [31:0] nn_dtheta_q16;

    wire signed [33:0] nn_theta_sum_4tap = nn_theta_pipe[0] + nn_theta_pipe[1] +
                                           nn_theta_pipe[2] + nn_theta_pipe[3];
    wire signed [31:0] nn_theta_ma4_q16  = nn_theta_sum_4tap >>> 2;
    wire signed [31:0] nn_theta_smooth_curr = (fsm_state == 2'd2) ? nn_theta_ma4_q16 : nn_notch_out_q16;
    wire signed [31:0] nn_theta_deadzone =
        (nn_theta_smooth_curr > THETA_DEADZONE_1LSB_Q16)  ? (nn_theta_smooth_curr - THETA_DEADZONE_1LSB_Q16) :
        ((nn_theta_smooth_curr < -THETA_DEADZONE_1LSB_Q16) ? (nn_theta_smooth_curr + THETA_DEADZONE_1LSB_Q16) : 32'sd0);

    wire signed [47:0] nn_dtheta_step_ext =
        ((nn_dtheta_err_r <<< 13) - (nn_dtheta_err_r <<< 8) - (nn_dtheta_err_r <<< 6)) >>> 16;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            nn_theta_pipe[0] <= 32'sd0;
            nn_theta_pipe[1] <= 32'sd0;
            nn_theta_pipe[2] <= 32'sd0;
            nn_theta_pipe[3] <= 32'sd0;
            nn_theta_hist[0] <= 32'sd0;
            nn_theta_hist[1] <= 32'sd0;
            nn_theta_hist[2] <= 32'sd0;
            nn_theta_hist[3] <= 32'sd0;
            nn_theta_hist[4] <= 32'sd0;
            nn_theta_hist[5] <= 32'sd0;
            nn_theta_hist[6] <= 32'sd0;
            nn_theta_hist[7] <= 32'sd0;
            nn_dtheta_diff_r <= 32'sd0;
            nn_dtheta_raw_r  <= 32'sd0;
            nn_dtheta_err_r  <= 48'sd0;
            nn_dtheta_q16    <= 32'sd0;
        end else begin
            if (sample_done_d[1]) begin
                nn_theta_pipe[0] <= nn_notch_out_q16;
                nn_theta_pipe[1] <= nn_theta_pipe[0];
                nn_theta_pipe[2] <= nn_theta_pipe[1];
                nn_theta_pipe[3] <= nn_theta_pipe[2];
                nn_dtheta_diff_r <= nn_notch_out_q16 - nn_theta_hist[7];
                nn_theta_hist[0] <= nn_notch_out_q16;
                nn_theta_hist[1] <= nn_theta_hist[0];
                nn_theta_hist[2] <= nn_theta_hist[1];
                nn_theta_hist[3] <= nn_theta_hist[2];
                nn_theta_hist[4] <= nn_theta_hist[3];
                nn_theta_hist[5] <= nn_theta_hist[4];
                nn_theta_hist[6] <= nn_theta_hist[5];
                nn_theta_hist[7] <= nn_theta_hist[6];
            end
            if (sample_done_d[2]) begin
                nn_dtheta_raw_r <= (nn_dtheta_diff_r <<< 7) - (nn_dtheta_diff_r <<< 2) + nn_dtheta_diff_r;
            end
            if (sample_done_d[3]) begin
                nn_dtheta_err_r <= {{16{nn_dtheta_raw_r[31]}}, nn_dtheta_raw_r} -
                                   {{16{nn_dtheta_q16[31]}}, nn_dtheta_q16};
            end
            if (sample_done_d[4]) begin
                nn_dtheta_q16 <= nn_dtheta_q16 + nn_dtheta_step_ext[31:0];
            end
        end
    end

    wire [31:0] nn_abs_dtheta_raw = nn_dtheta_q16[31] ? (-nn_dtheta_q16) : nn_dtheta_q16;
    wire signed [31:0] nn_dtheta_soft =
        (nn_abs_dtheta_raw <= 32'sd29491) ? (nn_dtheta_q16 >>> 1) :
        (nn_dtheta_q16[31] ? (nn_dtheta_q16 + 32'sd14745) : (nn_dtheta_q16 - 32'sd14745));

    // 12c. NN 专属转臂误差与 0-Lag 编码器速度混合阻尼 (于 sample_done_d[7] 同拍采样 lqr_dalpha_err_q16)
    reg signed [31:0] nn_alpha_err_r;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            nn_alpha_err_r <= 32'sd0;
        end else begin
            case (catch_cnt[9:8])
                2'b00:   nn_alpha_err_r <= srv_position_error_r >>> 1;
                2'b01:   nn_alpha_err_r <= (srv_position_error_r >>> 1) + (srv_position_error_r >>> 2);
                default: nn_alpha_err_r <= srv_position_error_r;
            endcase
        end
    end

    reg signed [31:0] nn_damping_velocity;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_damping_velocity <= 32'sd0;
        else if (!fsm_motor_active || (fsm_state != 2'd2) || clear_pos_pulse)
            nn_damping_velocity <= lqr_dalpha_err_q16;
        else if (sample_done_d[7])
            nn_damping_velocity <= nn_damping_velocity +
                ((lqr_dalpha_err_q16 - nn_damping_velocity) >>> 2);
    end

    wire signed [31:0] nn_damping_blend = (lqr_dalpha_err_q16 >>> 2) +
        nn_damping_velocity - (nn_damping_velocity >>> 2);

    // 12d. 安全入衡武装 (|theta|<=4.0°, |nn_dtheta|<=1.60 rad/s, |alpha_err|<=45° 持续 16ms) 与确认式看门狗
    localparam signed [31:0] NN_ARM_ANG_THRESH_Q16  = 32'sd4575;   // ±4.0° 入衡倾角门限
    localparam signed [31:0] NN_ARM_DTH_THRESH_Q16  = 32'sd104858; // ±1.60 rad/s 入衡角速度门限
    localparam signed [31:0] NN_ARM_POS_THRESH_Q16  = (32'sd13383 <<< NN_ENC_SCALE_SHIFT); // ±45.0° 臂角门限
    localparam signed [31:0] NN_WD_ANG_THRESH_Q16   = 32'sd7436;   // ±6.5° (2ms 确认脱扣)
    localparam signed [31:0] NN_WD_EMERG_THRESH_Q16 = 32'sd9724;   // ±8.5° (1ms 紧急脱扣)

    reg       nn_ctrl_enable;
    reg       nn_entry_armed;
    reg [4:0] nn_bal_settle_cnt;
    reg [1:0] nn_wd_cnt;
    reg       nn_safety_trip_r;
    reg       nn_safety_trip_stat;

    wire signed [31:0] nn_mon_abs_theta   = theta_err_q16[31]        ? (-theta_err_q16)        : theta_err_q16;
    wire signed [31:0] nn_mon_abs_dtheta  = dtheta_q16[31]           ? (-dtheta_q16)           : dtheta_q16;
    wire signed [31:0] nn_mon_abs_pos_err = srv_position_error_r[31] ? (-srv_position_error_r) : srv_position_error_r;
    wire               nn_balance_active  = nn_ctrl_enable && nn_entry_armed;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            nn_bal_settle_cnt <= 5'd0;
            nn_entry_armed    <= 1'b0;
        end else if ((fsm_state != 2'd2) || !fsm_motor_active || reset_integral_pulse || nn_safety_trip_r) begin
            nn_bal_settle_cnt <= 5'd0;
            nn_entry_armed    <= 1'b0;
        end else if (((cmd_nn_force_en_pulse && cmd_nn_force_en_val) ||
                      (cmd_nn_toggle_pulse && !nn_ctrl_enable)) &&
                     (nn_mon_abs_theta <= NN_WD_ANG_THRESH_Q16)) begin
            nn_bal_settle_cnt <= 5'd15;
            nn_entry_armed    <= 1'b1;
        end else if (sample_done_d[6] && !nn_entry_armed) begin
            if ((nn_mon_abs_theta   <= NN_ARM_ANG_THRESH_Q16) &&
                (nn_mon_abs_dtheta  <= NN_ARM_DTH_THRESH_Q16) &&
                (nn_mon_abs_pos_err <= NN_ARM_POS_THRESH_Q16)) begin
                if (nn_bal_settle_cnt >= 5'd15)
                    nn_entry_armed <= 1'b1;
                else
                    nn_bal_settle_cnt <= nn_bal_settle_cnt + 5'd1;
            end else begin
                nn_bal_settle_cnt <= 5'd0;
            end
        end
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            nn_wd_cnt        <= 2'd0;
            nn_safety_trip_r <= 1'b0;
        end else begin
            nn_safety_trip_r <= 1'b0;
            if (!nn_ctrl_enable || !nn_entry_armed || (fsm_state != 2'd2) ||
                !fsm_motor_active || reset_integral_pulse) begin
                nn_wd_cnt <= 2'd0;
            end else if (sample_done_d[6]) begin
                if (nn_mon_abs_theta > NN_WD_EMERG_THRESH_Q16) begin
                    nn_wd_cnt        <= 2'd0;
                    nn_safety_trip_r <= 1'b1;
                end else if (nn_mon_abs_theta > NN_WD_ANG_THRESH_Q16) begin
                    if (nn_wd_cnt >= 2'd1) begin
                        nn_wd_cnt        <= 2'd0;
                        nn_safety_trip_r <= 1'b1;
                    end else begin
                        nn_wd_cnt <= nn_wd_cnt + 2'd1;
                    end
                end else begin
                    nn_wd_cnt <= 2'd0;
                end
            end
        end
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_ctrl_enable <= (DEFAULT_NN_EN != 0);
        else if (nn_safety_trip_r)
            nn_ctrl_enable <= 1'b0;
        else if (cmd_nn_force_en_pulse)
            nn_ctrl_enable <= cmd_nn_force_en_val;
        else if (cmd_nn_toggle_pulse)
            nn_ctrl_enable <= ~nn_ctrl_enable;
        else if (motor_start_event && nn_safety_trip_stat && (DEFAULT_NN_EN != 0))
            nn_ctrl_enable <= 1'b1;
    end

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_safety_trip_stat <= 1'b0;
        else if (nn_safety_trip_r)
            nn_safety_trip_stat <= 1'b1;
        else if (cmd_nn_toggle_pulse || motor_start_event || cmd_nn_force_en_pulse)
            nn_safety_trip_stat <= 1'b0;
    end

    wire signed [15:0] nn_x0_q88, nn_x1_q88, nn_x2_q88, nn_x3_q88, nn_x4_q88, nn_x5_q88;
    wire signed [15:0] nn_x6_q88, nn_x7_q88, nn_x8_q88, nn_x9_q88, nn_x10_q88, nn_x11_q88;
    wire               nn_preproc_done;
    wire signed [15:0] nn_u_out;
    wire signed [15:0] nn_pwm_duty;
    wire               nn_calc_done;
    reg  signed [15:0] nn_u_prev_q88;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            nn_u_prev_q88 <= 16'sd0;
        else if ((fsm_state != 2'd2) || !fsm_motor_active || !nn_balance_active)
            nn_u_prev_q88 <= 16'sd0;
        else if (nn_calc_done)
            nn_u_prev_q88 <= nn_u_out;
    end

    wire nn_state_clear = !nn_balance_active || (fsm_state != 2'd2) || !fsm_motor_active || reset_integral_pulse;

    nn_state_preproc #(
        .ENC_SCALE_SHIFT(NN_ENC_SCALE_SHIFT)
    ) u_nn_preproc (
        .clk          (clk_50m),
        .rst_n        (rst_n),
        .calc_en      (sample_done_d[8]),
        .state_clear  (nn_state_clear),
        .theta_in_q16 (theta_err_q16),
        .dtheta_in_q16(dtheta_q16),
        .alpha_err_q16(nn_alpha_err_r),
        .dalpha_in_q16(nn_damping_blend),
        .u_prev_q88   (nn_u_prev_q88),
        .x0_q88       (nn_x0_q88),
        .x1_q88       (nn_x1_q88),
        .x2_q88       (nn_x2_q88),
        .x3_q88       (nn_x3_q88),
        .x4_q88       (nn_x4_q88),
        .x5_q88       (nn_x5_q88),
        .x6_q88       (nn_x6_q88),
        .x7_q88       (nn_x7_q88),
        .x8_q88       (nn_x8_q88),
        .x9_q88       (nn_x9_q88),
        .x10_q88      (nn_x10_q88),
        .x11_q88      (nn_x11_q88),
        .preproc_done (nn_preproc_done)
    );

    wire               nn_weight_wr_en;
    wire [2:0]         nn_weight_wr_layer;
    wire               nn_weight_wr_bank;
    wire [12:0]        nn_weight_wr_addr;
    wire signed [15:0] nn_weight_wr_data;
    wire               nn_cmd_switch_bank;
    wire               nn_cmd_target_bank;
    wire               nn_cur_active_bank;
    wire [15:0]        nn_loader_rx_packets;
    wire [15:0]        nn_loader_chk_errors;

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
        .WEIGHTS_FILE("nn_v2_weights.hex")
    ) u_mlp_ctrl (
        .clk            (clk_50m),
        .rst_n          (rst_n),
        .start          (nn_preproc_done),
        .state_clear    (nn_state_clear),
        .x0             (nn_x0_q88),
        .x1             (nn_x1_q88),
        .x2             (nn_x2_q88),
        .x3             (nn_x3_q88),
        .x4             (nn_x4_q88),
        .x5             (nn_x5_q88),
        .x6             (nn_x6_q88),
        .x7             (nn_x7_q88),
        .x8             (nn_x8_q88),
        .x9             (nn_x9_q88),
        .x10            (nn_x10_q88),
        .x11            (nn_x11_q88),
        .u_out          (nn_u_out),
        .pwm_duty       (nn_pwm_duty),
        .done           (nn_calc_done),
        .weight_wr_en   (nn_weight_wr_en),
        .weight_wr_bank (nn_weight_wr_bank),
        .weight_wr_addr (nn_weight_wr_addr),
        .weight_wr_data (nn_weight_wr_data),
        .cmd_switch_bank(nn_cmd_switch_bank),
        .cmd_target_bank(nn_cmd_target_bank),
        .cur_active_bank(nn_cur_active_bank)
    );

    wire signed [15:0] active_balance_pwm  = nn_balance_active ? nn_pwm_duty  : lqr_pwm_duty;
    wire               active_balance_done = nn_balance_active ? nn_calc_done : lqr_calc_done;

    // -------------------------------------------------------------------------
    // 13. 例化: 四态主控制状态机与静摩擦死区/破摩补偿驱动输出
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
    // 13b. 静摩擦自锁死区: 消融胜出的 mute_only 策略 (|PWM| <= 14 静音为 0，|PWM| > 14 原样输出)
    // -------------------------------------------------------------------------
    localparam signed [15:0] FRIC_QUIET_BOUND = 16'sd14;

    wire signed [15:0] pwm_mute_only =
        ((final_pwm_duty >= -FRIC_QUIET_BOUND) && (final_pwm_duty <= FRIC_QUIET_BOUND)) ? 16'sd0 : final_pwm_duty;

    wire signed [15:0] active_motor_pwm =
        (fsm_state == 2'd2) ? pwm_mute_only : final_pwm_duty;

    reg signed [15:0] active_motor_pwm_reg;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            active_motor_pwm_reg <= 16'sd0;
        else
            active_motor_pwm_reg <= active_motor_pwm;
    end

    // -------------------------------------------------------------------------
    // 14. 例化: 电机 PWM 驱动发生器与 H 桥接口模块
    // -------------------------------------------------------------------------
    wire motor_dir;
    motor_pwm_driver #(
        .CLK_FREQ_HZ   (50_000_000),
        .PWM_FREQ_HZ   (20_000),
        .DUTY_MAX_VAL  (1000),
        .DEAD_BAND_VAL (0)
    ) u_motor_driver (
        .clk       (clk_50m),
        .rst_n     (rst_n),
        .motor_en  (fsm_motor_active),
        .brake_mode(1'b1),
        .pwm_duty  (active_motor_pwm_reg),
        .pwm_out   (motor_pwm),
        .dir_out   (motor_dir),
        .in1_out   (motor_in1),
        .in2_out   (motor_in2),
        .stby_out  ()
    );

    assign motor_pwm_b = motor_pwm;
    assign motor_in1_b = motor_in1;
    assign motor_in2_b = motor_in2;

    // -------------------------------------------------------------------------
    // 15. 板载状态指示 LED 输出 (高电平点亮)
    // -------------------------------------------------------------------------
    wire led_balance   = (fsm_state == 2'd2) ? 1'b1 :
                         ((fsm_state == 2'd1) ? blink_4hz : 1'b0);
    wire led_calib_ok  = zero_calibrated ? 1'b1 : blink_1hz;
    wire led_motor_run = (fsm_state == 2'd3) ? blink_10hz :
                         ((fsm_motor_active && (final_pwm_duty != 16'sd0)) ? 1'b1 : 1'b0);
    wire nn_telem_en   = (fsm_state == 2'd2) ? nn_balance_active : nn_ctrl_enable;
    wire led_mode      = nn_safety_trip_stat ? blink_10hz :
                         (nn_telem_en ? 1'b1 : blink_1hz);

    assign led = {led_mode, led_motor_run, led_calib_ok, led_balance};

    // -------------------------------------------------------------------------
    // 16. 高速串口状态遥测发送器 (严格对齐冻结端口契约)
    // -------------------------------------------------------------------------
    uart_telemetry #(
        .CLK_FREQ_HZ    (CLK_FREQ_HZ),
        .UART_BAUD      (UART_BAUD),
        .REFRESH_RATE_HZ(TELEM_RATE_HZ)
    ) u_uart_telemetry (
        .clk                 (clk_50m),
        .rst_n               (rst_n),
        .fsm_state           (fsm_state),
        .motor_en            (motor_en_latch),
        .calib_done          (zero_calibrated),
        .soft_limit_err      (soft_limit_err),
        .nn_ctrl_enable      (nn_telem_en),
        .nn_active_bank      (nn_cur_active_bank),
        .nn_safety_trip      (nn_safety_trip_stat),
        .key_sw_raw          (key_sw),
        .uptime_ms           (state_uptime_ms),
        .raw_adc             (raw_adc_data),
        .zero_eff            (zero_eff),
        .theta_err_q16       (theta_err_q16),
        .dtheta_q16          (dtheta_q16),
        .pulse_count         (pulse_count),
        .dalpha_q16          (dalpha_rad_s_q16),
        .target_alpha_q16    (mode2_target_q16),
        .pwm_duty            (active_motor_pwm_reg),
        .nn_loader_rx_packets(nn_loader_rx_packets[7:0]),
        .nn_loader_chk_errors(nn_loader_chk_errors[7:0]),
        .zero_epoch_lo       (state_zero_epoch),
        .query_state_trigger (cmd_query_state_pulse),
        .uart_tx             (uart_tx)
    );

endmodule
