// =============================================================================
// 模块名称: j280_hw_top_tb
// 功能描述:
//   精简 Mode 2 定点 + 神经网络主控 (DEFAULT_NN_EN=1) + 对比/看门狗 LQR 自动化验证平台。
//   覆盖:
//     T1. 上电默认状态 (NN 默认使能, Mode 2 目标=0, 初始标定就绪)
//     T2. SW3 倒立零位标定
//     T3. 起摆 -> 平衡捕获 (NN 默认激活输出与静态 [-14,+14] 死区直通验证)
//     T4. Mode 2 串口下发目标位置与 traj_gen 平滑斜坡 + 'R' 复位归零
//     T5. 'Z' 串口与 SW2 按键强制归零 (pulse_count=0, target=0, zero_epoch 递增)
//     T6. 'N' 在线无扰切换 NN <-> 精简对比 LQR
//     T7. 6.0° 硬件安全脱扣看门狗回退 LQR + nn_safety_trip_stat 锁存 + 0xEA 0xAE 0x12 恢复
//     T8. 'V' 遥测触发检测 + ±4 圈转臂软限位 PROTECT 状态锁定
// =============================================================================
`timescale 1ns / 1ps

module j280_hw_top_tb;

    localparam integer CLK_FREQ_HZ   = 50_000_000;
    localparam integer TIMER_1MS_SIM = 5_000;      // 仿真加速: 100us 代表 1 个控制节拍
    localparam integer DEB_SIM       = 100;        // 仿真加速: 按键消抖 2us
    localparam integer UART_BAUD_SIM = 3_000_000;  // 3Mbps: (50M/3M 舍入 17 周期 = 340ns/bit)
    localparam integer BIT_NS        = 340;

    reg         clk_50m;
    reg         rst_n;
    reg  [3:0]  key_sw;
    wire        motor_pwm;
    wire        motor_in1;
    wire        motor_in2;
    wire        motor_pwm_b;
    wire        motor_in1_b;
    wire        motor_in2_b;
    reg         enc_a;
    reg         enc_b;
    wire        adc_clk;
    wire        adc_oe_n;
    reg  [11:0] sim_adc_data;
    wire [3:0]  led;
    wire        uart_tx;
    reg         uart_rx;

    integer err_cnt;
    integer step_i;
    integer tx_edges;
    reg signed [31:0] prev_applied_tgt;

    initial clk_50m = 1'b0;
    always #10 clk_50m = ~clk_50m;

    j280_hw_top #(
        .CLK_FREQ_HZ          (CLK_FREQ_HZ),
        .TIMER_1MS_LIMIT      (TIMER_1MS_SIM),
        .CALIB_DEBOUNCE_CYCLES(DEB_SIM),
        .ARM_SOFT_LIMIT_Q16   (32'sd1647096),
        .ADC_WIDTH            (12),
        .DEFAULT_NN_EN        (1),
        .UART_BAUD            (UART_BAUD_SIM),
        .TELEM_RATE_HZ        (1000)
    ) u_dut (
        .clk_50m    (clk_50m),
        .rst_n      (rst_n),
        .key_sw     (key_sw),
        .motor_pwm  (motor_pwm),
        .motor_in1  (motor_in1),
        .motor_in2  (motor_in2),
        .motor_pwm_b(motor_pwm_b),
        .motor_in1_b(motor_in1_b),
        .motor_in2_b(motor_in2_b),
        .enc_a      (enc_a),
        .enc_b      (enc_b),
        .adc_clk    (adc_clk),
        .adc_oe_n   (adc_oe_n),
        .adc_data_in(sim_adc_data),
        .led        (led),
        .uart_tx    (uart_tx),
        .uart_rx    (uart_rx)
    );

    // 监视串口 TX 活动
    always @(posedge clk_50m) begin
        if (!rst_n)
            tx_edges <= 0;
        else if (uart_tx == 1'b0)
            tx_edges <= tx_edges + 1;
    end

    // 发送单字节 UART (8-N-1, LSB first)
    task send_uart_byte;
        input [7:0] data_b;
        integer b;
        begin
            uart_rx = 1'b0; // Start bit
            #BIT_NS;
            for (b = 0; b < 8; b = b + 1) begin
                uart_rx = data_b[b];
                #BIT_NS;
            end
            uart_rx = 1'b1; // Stop bit
            #(BIT_NS * 2);
        end
    endtask

    // 发送 Mode 2 目标位置二进制帧 (0xAA 0x55 0x04 + 8B payload + chk)
    task send_mode2_target;
        input signed [31:0] tgt_q16;
        reg [7:0] b0, b1, b2, b3, chk;
        begin
            b0  = tgt_q16[31:24];
            b1  = tgt_q16[23:16];
            b2  = tgt_q16[15:8];
            b3  = tgt_q16[7:0];
            chk = (8'h04 + b0 + b1 + b2 + b3 + 8'h00 + 8'h00 + 8'h02 + 8'h01) & 8'hFF;
            send_uart_byte(8'hAA);
            send_uart_byte(8'h55);
            send_uart_byte(8'h04);
            send_uart_byte(b0);
            send_uart_byte(b1);
            send_uart_byte(b2);
            send_uart_byte(b3);
            send_uart_byte(8'h00);
            send_uart_byte(8'h00);
            send_uart_byte(8'h02);
            send_uart_byte(8'h01);
            send_uart_byte(chk);
            #5000;
        end
    endtask

    // 发送 NN Force Enable 帧 (0xEA 0xAE 0x12 <val> <chk>)
    task send_nn_force_en;
        input enable_val;
        reg [7:0] vbyte, chk;
        begin
            vbyte = {7'd0, enable_val};
            chk   = (8'h12 + vbyte) & 8'hFF;
            send_uart_byte(8'hEA);
            send_uart_byte(8'hAE);
            send_uart_byte(8'h12);
            send_uart_byte(vbyte);
            send_uart_byte(chk);
            #5000;
        end
    endtask

    // 正交编码器单步递增 (+1 pulse per edge)
    task step_encoder_cw;
        input integer steps;
        integer idx;
        reg [1:0] qstate;
        begin
            qstate = {enc_a, enc_b};
            for (idx = 0; idx < steps; idx = idx + 1) begin
                case (qstate)
                    2'b00: qstate = 2'b10;
                    2'b10: qstate = 2'b11;
                    2'b11: qstate = 2'b01;
                    2'b01: qstate = 2'b00;
                endcase
                {enc_a, enc_b} = qstate;
                #500;
            end
        end
    endtask

    // 等待 N 个控制节拍 (每个 100us)
    task wait_ticks;
        input integer n;
        integer t;
        begin
            for (t = 0; t < n; t = t + 1)
                #(TIMER_1MS_SIM * 20);
        end
    endtask

    initial begin
        err_cnt      = 0;
        rst_n        = 1'b0;
        key_sw       = 4'b1111;
        enc_a        = 1'b0;
        enc_b        = 1'b0;
        sim_adc_data = 12'd2048;
        uart_rx      = 1'b1;

        #2000;
        rst_n = 1'b1;
        wait_ticks(5);

        // ---------------------------------------------------------------------
        // T1: 上电默认状态 (DEFAULT_NN_EN=1, 目标=0, fsm=HANGING)
        // ---------------------------------------------------------------------
        $display("[T1] 检查上电默认状态...");
        if (u_dut.nn_ctrl_enable !== 1'b1 || u_dut.mode2_target_q16 !== 32'sd0 ||
            u_dut.zero_calibrated !== 1'b1 || u_dut.fsm_state !== 2'd0) begin
            $display("  [FAIL] T1: nn_en=%b, tgt=%0d, cal=%b, fsm=%0d",
                     u_dut.nn_ctrl_enable, u_dut.mode2_target_q16, u_dut.zero_calibrated, u_dut.fsm_state);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T1: 默认启用 NN (nn_en=1, Mode 2 目标=0)");
        end

        // ---------------------------------------------------------------------
        // T2: SW3 按键倒立零位标定 (ADC = 2048)
        // ---------------------------------------------------------------------
        $display("[T2] 执行 SW3 零位标定 (sim_adc=2048)...");
        key_sw[2] = 1'b0;
        #10000;
        key_sw[2] = 1'b1;
        wait_ticks(2);
        if (u_dut.zero_offset_reg !== 12'd2048 || u_dut.theta_err_q16 !== 32'sd0) begin
            $display("  [FAIL] T2: zero_offset_reg=%0d, theta_err_q16=%0d",
                     u_dut.zero_offset_reg, u_dut.theta_err_q16);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T2: SW3 标定成功 (zero=2048, theta_err=0)");
        end

        // ---------------------------------------------------------------------
        // T3: 起摆 -> 平衡捕获 (NN 默认输出激活 + 静态 [-14,+14] 死区直通)
        // ---------------------------------------------------------------------
        $display("[T3] 启动起摆并切入平衡态 (NN 主控)...");
        sim_adc_data = 12'd0; // 自然下垂
        wait_ticks(20);
        send_uart_byte(8'h31); // '1' 启动电机
        wait_ticks(5);
        if (u_dut.motor_en_latch !== 1'b1 || u_dut.fsm_state !== 2'd1) begin
            $display("  [FAIL] T3a: motor_en=%b, fsm=%0d (期望 SWINGUP=1)",
                     u_dut.motor_en_latch, u_dut.fsm_state);
            err_cnt = err_cnt + 1;
        end

        // 连续摆入平衡捕获窗口 (+5° -> 0°), 待 8-tap FIR 与 IIR 角速度收敛进入 BALANCE
        for (step_i = 0; step_i < 30; step_i = step_i + 1) begin
            sim_adc_data = 12'd2108 - (step_i * 2);
            wait_ticks(1);
        end
        sim_adc_data = 12'd2048;
        wait_ticks(45);
        if (u_dut.fsm_state !== 2'd2 || u_dut.nn_ctrl_enable !== 1'b1 || u_dut.nn_calc_done === 1'bx) begin
            $display("  [FAIL] T3b: 未在 NN 主控下稳入 BALANCE (fsm=%0d, nn_en=%b, dth=%0d)",
                     u_dut.fsm_state, u_dut.nn_ctrl_enable, u_dut.dtheta_q16);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T3: 起摆切入 BALANCE 成功, NN 激活 (nn_pwm=%0d, out_pwm=%0d)",
                     u_dut.nn_pwm_duty, u_dut.active_motor_pwm_reg);
        end

        // 验证静摩擦自锁死区 mute_only 属性: 若 |final_pwm_duty| <= 14 则 pwm_mute_only == 0
        if (((u_dut.final_pwm_duty >= -16'sd14) && (u_dut.final_pwm_duty <= 16'sd14)) &&
            (u_dut.pwm_mute_only !== 16'sd0)) begin
            $display("  [FAIL] T3c: 静音死区策略破坏 [-14, +14] 归零! final=%0d, mute=%0d",
                     u_dut.final_pwm_duty, u_dut.pwm_mute_only);
            err_cnt = err_cnt + 1;
        end

        // ---------------------------------------------------------------------
        // T4: Mode 2 目标角度下发与平滑斜坡跟踪 + 'R' 复位归零
        // ---------------------------------------------------------------------
        $display("[T4] 下发 Mode 2 目标 (+51472 Q16) 并验证斜坡跟踪及 'R' 归零...");
        prev_applied_tgt = u_dut.mode2_applied_target_q16;
        send_mode2_target(32'sd51472);
        wait_ticks(15);
        if (u_dut.mode2_target_q16 !== 32'sd51472 ||
            !(u_dut.mode2_applied_target_q16 > prev_applied_tgt &&
              u_dut.mode2_applied_target_q16 < 32'sd51472)) begin
            $display("  [FAIL] T4a: Mode 2 目标斜坡异常 tgt=%0d, applied=%0d",
                     u_dut.mode2_target_q16, u_dut.mode2_applied_target_q16);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T4a: Mode 2 平滑斜坡追踪正常 (tgt=%0d, applied=%0d)",
                     u_dut.mode2_target_q16, u_dut.mode2_applied_target_q16);
        end

        // 测试 'R' 复位目标至 0
        send_uart_byte(8'h52); // 'R'
        wait_ticks(2);
        if (u_dut.mode2_target_q16 !== 32'sd0 || u_dut.zero_offset_reg !== 12'd3196) begin
            $display("  [FAIL] T4b: 'R' 未将目标归零 (tgt=%0d, zero=%0d)",
                     u_dut.mode2_target_q16, u_dut.zero_offset_reg);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T4b: 'R' 复位 Mode 2 目标=0");
        end
        // 恢复仿真标定零位 2048 并等待角速度重收敛进入 BALANCE
        key_sw[2] = 1'b0;
        #10000;
        key_sw[2] = 1'b1;
        wait_ticks(45);
        // 清零之前可能因 'R' 重置零偏引发的一过性安全脱扣，确保以 NN 激活态进入 T5/T6
        if (!u_dut.nn_ctrl_enable)
            send_nn_force_en(1'b1);

        // ---------------------------------------------------------------------
        // T5: 临界修复验证 — 'Z' 串口及 SW2 按键清零编码器+目标+递增 zero_epoch
        // ---------------------------------------------------------------------
        $display("[T5] 验证 'Z' 与 SW2 清零编码器及 Mode 2 目标 (绝不自增 +5°)...");
        step_encoder_cw(40);
        send_mode2_target(32'sd12345);
        wait_ticks(5);
        if (u_dut.pulse_count !== 32'sd40 || u_dut.mode2_target_q16 !== 32'sd12345) begin
            $display("  [FAIL] T5a: 前置编码器或目标建立失败 pls=%0d, tgt=%0d",
                     u_dut.pulse_count, u_dut.mode2_target_q16);
            err_cnt = err_cnt + 1;
        end

        send_uart_byte(8'h5A); // 'Z'
        wait_ticks(2);
        if (u_dut.pulse_count !== 32'sd0 || u_dut.mode2_target_q16 !== 32'sd0 ||
            u_dut.mode2_applied_target_q16 !== 32'sd0 || u_dut.state_zero_epoch !== 8'd1) begin
            $display("  [FAIL] T5b: 'Z' 归零失败 pls=%0d, tgt=%0d, app=%0d, epoch=%0d",
                     u_dut.pulse_count, u_dut.mode2_target_q16,
                     u_dut.mode2_applied_target_q16, u_dut.state_zero_epoch);
            err_cnt = err_cnt + 1;
        end

        step_encoder_cw(16);
        key_sw[1] = 1'b0;
        #10000;
        key_sw[1] = 1'b1;
        wait_ticks(2);
        if (u_dut.pulse_count !== 32'sd0 || u_dut.state_zero_epoch !== 8'd2) begin
            $display("  [FAIL] T5c: SW2 物理按键归零失败 pls=%0d, epoch=%0d",
                     u_dut.pulse_count, u_dut.state_zero_epoch);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T5: 'Z' 与 SW2 严格清零 pls=0, tgt=0, epoch=%0d", u_dut.state_zero_epoch);
        end

        // ---------------------------------------------------------------------
        // T6: 'N' 在线切换 NN <-> 精简对比 LQR
        // ---------------------------------------------------------------------
        $display("[T6] 验证 'N' 在线无扰切换 NN <-> 对比 LQR...");
        send_uart_byte(8'h4E); // 'N' -> LQR
        wait_ticks(15);
        if (u_dut.nn_ctrl_enable !== 1'b0 || u_dut.fsm_state !== 2'd2) begin
            $display("  [FAIL] T6a: 'N' 未切换到 LQR (nn_en=%b, fsm=%0d)",
                     u_dut.nn_ctrl_enable, u_dut.fsm_state);
            err_cnt = err_cnt + 1;
        end
        send_uart_byte(8'h6E); // 'n' -> NN
        wait_ticks(5);
        if (u_dut.nn_ctrl_enable !== 1'b1 || u_dut.fsm_state !== 2'd2) begin
            $display("  [FAIL] T6b: 'n' 未切回 NN (nn_en=%b, fsm=%0d)",
                     u_dut.nn_ctrl_enable, u_dut.fsm_state);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T6: 'N'/'n' 双核无扰热切换成功");
        end

        // ---------------------------------------------------------------------
        // T7: 6.0° 硬件安全看门狗脱扣回退 + 0xEA 0xAE 0x12 强制重新使能
        // ---------------------------------------------------------------------
        $display("[T7] 验证 >6.0° 硬件脱扣回退 LQR 与 0x12 恢复...");
        sim_adc_data = 12'd2134; // +86 码 ≈ +7.56° > 6.0°
        wait_ticks(3);
        if (u_dut.nn_ctrl_enable !== 1'b0 || u_dut.nn_safety_trip_stat !== 1'b1) begin
            $display("  [FAIL] T7a: >6.0° 未触发硬件脱扣! nn_en=%b, trip_stat=%b, th=%0d",
                     u_dut.nn_ctrl_enable, u_dut.nn_safety_trip_stat, u_dut.theta_err_q16);
            err_cnt = err_cnt + 1;
        end
        sim_adc_data = 12'd2048; // 恢复直立
        wait_ticks(5);
        send_nn_force_en(1'b1);  // 0xEA 0xAE 0x12 0x01
        wait_ticks(2);
        if (u_dut.nn_ctrl_enable !== 1'b1 || u_dut.nn_safety_trip_stat !== 1'b0) begin
            $display("  [FAIL] T7b: 0xEA 0xAE 0x12 未清除脱扣标志或重开 NN (nn_en=%b, trip=%b)",
                     u_dut.nn_ctrl_enable, u_dut.nn_safety_trip_stat);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T7: 6.0° 看门狗脱扣及 0xEA 0xAE 0x12 清除恢复通过");
        end

        // ---------------------------------------------------------------------
        // T8: 单拍 ADC 接触毛刺抑制 (1ms +176 LSB 跳变绝不误触发 6.0° 看门狗)
        // ---------------------------------------------------------------------
        $display("[T8] 验证零滞后单拍 ADC 毛刺抑制 (2048 -> 2224 -> 2048)...");
        @(posedge u_dut.sample_done); #100;
        sim_adc_data = 12'd2224; // +176 LSB ≈ +15.5° (模拟 hw_test5 1ms 滑片毛刺)
        @(posedge u_dut.sample_done); #100;
        sim_adc_data = 12'd2048; // 次拍恢复正常基线
        @(posedge u_dut.sample_done); #100;
        wait_ticks(2);
        if (u_dut.nn_ctrl_enable !== 1'b1 || u_dut.nn_entry_armed !== 1'b1 ||
            u_dut.nn_safety_trip_stat !== 1'b0) begin
            $display("  [FAIL] T8: 单拍 ADC 毛刺误触发看门狗! nn_en=%b, armed=%b, trip=%b, raw=%0d",
                     u_dut.nn_ctrl_enable, u_dut.nn_entry_armed, u_dut.nn_safety_trip_stat, u_dut.raw_adc_data);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T8: 1ms ADC 接触毛刺零误脱扣 (nn_en=1, armed=1, trip=0)");
        end

        // ---------------------------------------------------------------------
        // T9: SWINGUP -> BALANCE 大倾角 (+9.5°) 入衡迟滞 (LQR 过渡 -> <=4.0° 持续 16ms 武装 NN)
        // ---------------------------------------------------------------------
        $display("[T9] 验证起摆切入 BALANCE (+9.5°) 迟滞武装 (不锁死, 稳态自动交棒 NN)...");
        send_uart_byte(8'h45); // 'E' 停机复位至 HANGING
        sim_adc_data = 12'd0;  // 下垂位
        wait_ticks(20);
        send_uart_byte(8'h31); // '1' 启动起摆
        wait_ticks(5);
        // 平滑摆入 12° 捕获窗口但故意停留在 +9.5° (+108 LSB > 6.0° 看门狗阈值)
        for (step_i = 0; step_i < 25; step_i = step_i + 1) begin
            sim_adc_data = 12'd2156; // +108 LSB ≈ +9.49° (<12° FSM捕获窗, >6°看门狗)
            wait_ticks(1);
        end
        if (u_dut.fsm_state !== 2'd2 || u_dut.nn_entry_armed !== 1'b0 ||
            u_dut.nn_safety_trip_stat !== 1'b0 || u_dut.nn_ctrl_enable !== 1'b1) begin
            $display("  [FAIL] T9a: +9.5° 入衡过渡状态异常! fsm=%0d, armed=%b, trip=%b, nn_en=%b, dth=%0d",
                     u_dut.fsm_state, u_dut.nn_entry_armed, u_dut.nn_safety_trip_stat,
                     u_dut.nn_ctrl_enable, u_dut.dtheta_q16);
            err_cnt = err_cnt + 1;
        end
        // LQR 拉入 <=4.0° (+2.8° = 2080): 前 20 拍因刚经历阶跃突变 (|nn_dtheta|>1.60 rad/s),
        // 速度保护锁应阻止过早武装 NN; 待角速度平滑衰减并保持 <=4.0° 满 16ms 后再无扰武装 NN
        sim_adc_data = 12'd2080;
        wait_ticks(20);
        if (u_dut.nn_entry_armed !== 1'b0) begin
            $display("  [FAIL] T9b: 高角速度阶段提前武装 NN! (armed=%b, cnt=%0d, nn_dth=%0d)",
                     u_dut.nn_entry_armed, u_dut.nn_bal_settle_cnt, u_dut.nn_dtheta_q16);
            err_cnt = err_cnt + 1;
        end
        wait_ticks(35);
        if (u_dut.nn_entry_armed !== 1'b1 || u_dut.nn_balance_active !== 1'b1 ||
            u_dut.nn_safety_trip_stat !== 1'b0) begin
            $display("  [FAIL] T9c: 稳态低速 <=4.0° 持续 16ms 后未能自动激活 NN! armed=%b, active=%b, trip=%b, cnt=%0d, nn_dth=%0d",
                     u_dut.nn_entry_armed, u_dut.nn_balance_active, u_dut.nn_safety_trip_stat,
                     u_dut.nn_bal_settle_cnt, u_dut.nn_dtheta_q16);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T9: +9.5° 入衡与高角速度保持抑制生效, 稳态平滑武装 NN");
        end
        sim_adc_data = 12'd2048;
        wait_ticks(45);

        // ---------------------------------------------------------------------
        // T11: Phase 2 0-Lag 对齐 + 16.55 Hz 陷波抑制 + >6.5° 确认式看门狗 验证
        // ---------------------------------------------------------------------
        $display("[T11] 验证 Phase 2 0-Lag 对齐、16.55Hz 陷波器衰减及大臂角入衡锁...");
        begin : t11_blk
            integer k_sine, adc_s, peak_raw_th, peak_notch_th, cur_raw, cur_notch;
            reg signed [15:0] x3_before, x3_same_tick;

            // T11a: 0-Lag 验证 — 施加单步编码器速度后同一 sample_done 拍内 u_nn_preproc 即采获新 dalpha
            x3_before = u_dut.nn_x3_q88;
            step_encoder_cw(24);
            @(posedge u_dut.nn_preproc_done); #10;
            x3_same_tick = u_dut.nn_x3_q88;
            if (x3_same_tick === x3_before) begin
                $display("  [FAIL] T11a: u_nn_preproc 未在同拍采获最新 dalpha (x3=%0d)!", x3_same_tick);
                err_cnt = err_cnt + 1;
            end
            send_uart_byte(8'h5A); // 'Z' 归零编码器并恢复平衡初态
            wait_ticks(20);

            // T11b: 16.55 Hz ±2.6° 柔性共振正弦刺激 (±30 LSB 12-bit, 单步 <40 不触毛刺滤除)
            // 等待 biquad Q=1.81 (tau=35 ticks) 进入正弦稳态后统计 k_sine >= 160 的陷波抑制比
            peak_raw_th   = 0;
            peak_notch_th = 0;
            for (k_sine = 0; k_sine < 230; k_sine = k_sine + 1) begin
                adc_s = 2048 + $rtoi(30.0 * $sin(2.0 * 3.1415926535 * 16.55 * k_sine / 1000.0));
                sim_adc_data = adc_s[11:0];
                @(posedge u_dut.sample_done_d[2]); #10;
                if (k_sine >= 160) begin
                    cur_raw   = (u_dut.theta_err_q16 < 0) ? -u_dut.theta_err_q16 : u_dut.theta_err_q16;
                    cur_notch = (u_dut.nn_notch_out_q16 < 0) ? -u_dut.nn_notch_out_q16 : u_dut.nn_notch_out_q16;
                    if (cur_raw   > peak_raw_th)   peak_raw_th   = cur_raw;
                    if (cur_notch > peak_notch_th) peak_notch_th = cur_notch;
                end
            end
            sim_adc_data = 12'd2048;
            wait_ticks(20);
            if ((peak_raw_th < 2000) || (peak_notch_th * 12 > peak_raw_th) || (u_dut.nn_safety_trip_stat !== 1'b0)) begin
                $display("  [FAIL] T11b: 16.55Hz 陷波衰减不足! raw=%0d, notch=%0d, trip=%b",
                         peak_raw_th, peak_notch_th, u_dut.nn_safety_trip_stat);
                err_cnt = err_cnt + 1;
            end else begin
                $display("  [PASS] T11: 0-Lag x3(%0d->%0d), 16.55Hz 陷波 %0d->%0d (>20dB)",
                         x3_before, x3_same_tick, peak_raw_th, peak_notch_th);
            end
        end

        // ---------------------------------------------------------------------
        // T10: 'V' 状态遥测触发与 ±4 圈转臂软限位 PROTECT 验证
        // ---------------------------------------------------------------------
        $display("[T10] 验证 'V' 遥测输出及转臂软限位 PROTECT...");
        tx_edges = 0;
        send_uart_byte(8'h56); // 'V'
        wait_ticks(5);
        if (tx_edges == 0) begin
            $display("  [FAIL] T10a: 发送 'V' 后 uart_tx 未产生输出翻转!");
            err_cnt = err_cnt + 1;
        end

        step_encoder_cw(16100); // > ±4 圈 (1647096 Q16)
        wait_ticks(4);
        if (u_dut.soft_limit_err !== 1'b1 || u_dut.fsm_state !== 2'd3 ||
            motor_pwm !== 1'b0 || (^led === 1'bx)) begin
            $display("  [FAIL] T10b: 软限位未触发 PROTECT! lim=%b, fsm=%0d, pwm=%b, led=%b",
                     u_dut.soft_limit_err, u_dut.fsm_state, motor_pwm, led);
            err_cnt = err_cnt + 1;
        end else begin
            $display("  [PASS] T10: 'V' 遥测与软限位 PROTECT 保护验收通过 (tx_edges=%0d)", tx_edges);
        end

        $display("=================================================================");
        if (err_cnt == 0)
            $display("ALL TESTS PASSED: j280_hw_top_tb (Mode 2 + NN + Watchdog LQR) 0 errors!");
        else
            $display("FAILED: j280_hw_top_tb detected %0d error(s)!", err_cnt);
        $display("=================================================================");
        $finish;
    end

endmodule
