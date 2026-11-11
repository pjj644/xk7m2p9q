// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一 (J280 姿态控制系统竞赛套件)
// 模块名称: j280_hw_top_tb
// 功能描述: J280 硬件顶层模块完整闭环仿真测试平台 (Testbench)
//           测试内容:
//           1. 50MHz 系统时钟与异步复位释放
//           2. 3PA1030 并行 ADC 数据采集与一键垂直零点标定验证 (TEST 1)
//           3. 电机正交编码器 A/B 相正向旋转信号注入与 4 倍频硬件计数验证 (TEST 2)
//           4. 纯点动按键 SW1 启停锁存与起摆能量泵主状态机转换 (HANGING -> SWINGUP -> BALANCE) (TEST 3)
//           5. 跌落超限 (>45度) 硬件安全自锁与平滑回退保护验证 (TEST 4)
//           6. 点动按键 SW4 模式轮换 (0° -> +45° -> -45° -> 0.2Hz正弦跟踪) 验证 (TEST 5)
//           7. 转臂多圈旋转软限位保护动作验证 (D3 / TEST 6)
// =============================================================================

`timescale 1ns / 1ps

module j280_hw_top_tb;

    // 信号声明
    reg        clk_50m;
    reg        rst_n;
    reg  [3:0] key_sw;

    wire       motor_pwm;
    wire       motor_in1;
    wire       motor_in2;

    reg        enc_a;
    reg        enc_b;

    wire       adc_clk;
    wire       adc_oe_n;
    wire [9:0] adc_data_in;

    wire [3:0] led;
    wire       led_balance   = led[0];
    wire       led_calib_ok  = led[1];
    wire       led_motor_run = led[2];
    wire       led_mode      = led[3];

    reg [11:0] simulated_adc_data;

    wire       uart_tx_mon;
    reg        uart_rx_stim;

    // 例化待测顶层模块 (DUT)
    j280_hw_top #(
        .CLK_FREQ_HZ          (50_000_000),
        .TIMER_1MS_LIMIT      (500),         // 仿真加速: 10us 一个控制周期
        .CALIB_DEBOUNCE_CYCLES(10),          // 仿真加速: 10 拍按键消抖
        .ADC_WIDTH            (12),          // 仿真激励直接注入 12 位满位宽码值
        .ARM_SOFT_LIMIT_Q16   (32'sd823548)  // 仿真软限位: ±2 圈 (8000 脉冲)，匹配 TEST 6 旋转激励
    ) u_dut (
        .clk_50m       (clk_50m),
        .rst_n         (rst_n),
        .key_sw        (key_sw),
        .motor_pwm     (motor_pwm),
        .motor_in1     (motor_in1),
        .motor_in2     (motor_in2),
        .motor_pwm_b   (),
        .motor_in1_b   (),
        .motor_in2_b   (),
        .enc_a         (enc_a),
        .enc_b         (enc_b),
        .adc_clk       (adc_clk),
        .adc_oe_n      (adc_oe_n),
        .adc_data_in   (simulated_adc_data),
        .led           (led),
        .uart_tx       (uart_tx_mon),
        .uart_rx       (uart_rx_stim)
    );

    // 产生 50MHz 系统时钟 (周期 20ns)
    initial begin
        clk_50m = 1'b0;
        forever #10 clk_50m = ~clk_50m;
    end

    task send_uart_byte;
        input [7:0] data;
        integer b;
        begin
            uart_rx_stim = 1'b0; // start bit
            #8680;
            for (b = 0; b < 8; b = b + 1) begin
                uart_rx_stim = data[b];
                #8680;
            end
            uart_rx_stim = 1'b1; // stop bit
            #8680;
        end
    endtask

    integer test_pass = 1;
    integer ramp_guard;

    // 主测试激励
    initial begin
        $display("=================================================================");
        $display("   全国大学生嵌入式芯片竞赛 - J280 硬件顶层闭环测试开始          ");
        $display("=================================================================");

        // 1. 初始化输入
        rst_n          = 1'b0;
        key_sw         = 4'b1111; // 全部按键释放 (高电平)
        enc_a          = 1'b0;
        enc_b          = 1'b0;
        uart_rx_stim   = 1'b1;
        simulated_adc_data = 12'd2048; // 模拟当前摆杆正好处于 2048 (垂直中位)

        // 复位释放
        #100;
        rst_n = 1'b1;
        #200;

        // ---------------------------------------------------------------------
        // TEST 1: 一键硬件零点自适应标定测试 (SW3: key_sw[2])
        // ---------------------------------------------------------------------
        $display("\n[TEST 1] 测试一键垂直零点标定按键 (SW3)...");
        #20000;
        // 点按 SW3 (持续 400ns > 10 拍消抖时间)
        key_sw[2] = 1'b0;
        #400;
        key_sw[2] = 1'b1;
        #200;

        $display("  零位标定锁存值 zero_offset_reg: %0d (期望: 2048)", u_dut.zero_offset_reg);
        if (led_calib_ok == 1'b1 && u_dut.zero_offset_reg == 2048) begin
            $display("  [PASS] 垂直零点成功标定并锁存 (2048)! 指示灯 led_calib_ok 已点亮");
        end else begin
            $display("  [FAIL] 垂直零点标定指示灯未点亮或数值错误!");
            test_pass = 0;
        end

        // ---------------------------------------------------------------------
        // TEST 2: 正交编码器 4 倍频鉴相计数测试 (正转注入)
        // ---------------------------------------------------------------------
        $display("\n[TEST 2] 模拟电机光电编码器 A/B 相正向旋转 (A 超前 B)...");
        repeat (4) begin
            #200 enc_a = 1'b1;
            #200 enc_b = 1'b1;
            #200 enc_a = 1'b0;
            #200 enc_b = 1'b0;
        end
        #500;
        $display("  当前编码器脉冲计数值: %0d", u_dut.u_encoder.pulse_count);
        if (u_dut.u_encoder.pulse_count == 16) begin
            $display("  [PASS] 编码器 4 倍频正转计数严格正确 (16 counts)!");
        end else begin
            $display("  [FAIL] 编码器计数异常! 期望 16，实际: %0d", u_dut.u_encoder.pulse_count);
            test_pass = 0;
        end

        // ---------------------------------------------------------------------
        // TEST 3: 状态机起摆与直立平衡捕获闭环响应测试 (SW1 启动)
        // ---------------------------------------------------------------------
        $display("\n[TEST 3] 点按 SW1 开启电机使能，测试起摆到自平衡状态切换...");
        simulated_adc_data = 12'd0;
        #250000;
        // 点按 SW1 (key_sw[0]) 启动
        key_sw[0] = 1'b0;
        #400;
        key_sw[0] = 1'b1;
        @(posedge u_dut.sample_done);
        #100;
        $display("  FSM 切入首拍 current_state: %0d (期望: 1=STATE_SWINGUP)", u_dut.fsm_state);
        $display("  切入首拍初始扰动脉冲 PWM: %0d (期望严格等于 250 对应 3.0V F6)", u_dut.final_pwm_duty);

        if (u_dut.fsm_state == 2'd1 && u_dut.final_pwm_duty == 16'sd250) begin
            $display("  [PASS] FSM 切入 SWINGUP 成功注入 3.0V(250) 起动死区突破脉冲 (F6 修复成功)!");
        end else begin
            $display("  [FAIL] 初始扰动脉冲异常! 实际 PWM: %0d", u_dut.final_pwm_duty);
            test_pass = 0;
        end

        #20000;
        $display("  连续起摆态主状态机 current_state: %0d, 能量泵输出 PWM: %0d", u_dut.fsm_state, u_dut.final_pwm_duty);
        $display("  相对机械能亏损指示 energy_deficit: %b (期望: 1, 机械能亏损需要泵能 F2)", u_dut.u_swing_ctrl.energy_deficit);
        
        if (u_dut.fsm_state == 2'd1 && u_dut.final_pwm_duty != 0 && u_dut.u_swing_ctrl.energy_deficit == 1'b1) begin
            $display("  [PASS] 能量泵持续放行动力，机械能亏损判据有效 (F2 修复成功)!");
        end else begin
            $display("  [FAIL] 连续起摆动力或机械能判据异常!");
            test_pass = 0;
        end

        // 模拟摆杆摆至直立平衡区 (ADC 码值 2060)
        simulated_adc_data = 12'd2060;
        #250000;
        $display("  摆杆入区滤波稳定后: dtheta = %0d, current_state = %0d (期望: 2=STATE_BALANCE)", 
                 u_dut.dtheta_q16, u_dut.fsm_state);
        $display("  LQR 平衡控制器输出 PWM: %0d (后台常开流水，捕获切入瞬间无 0 输出空窗 F7)", u_dut.final_pwm_duty);
        if (u_dut.fsm_state == 2'd2 && led_balance == 1'b1 && u_dut.final_pwm_duty != 0) begin
            $display("  [PASS] 倒立摆成功捕获切入自平衡区 (STATE_BALANCE)，LQR 控制量实时生效 (F7 修复成功)!");
        end else begin
            $display("  [FAIL] 未切入自平衡态或捕获空窗输出为零!");
            test_pass = 0;
        end

        // ---------------------------------------------------------------------
        // TEST 4: 跌落超限 (>45度) 保护测试 (P1 状态回退)
        // ---------------------------------------------------------------------
        $display("\n[TEST 4] 模拟平衡态下受外力推倒 (>45度, ADC 码值设为 2600)...");
        simulated_adc_data = 12'd2600;
        #25000;

        $display("  跌落后主状态机 current_state: %0d (期望回退至: 1=STATE_SWINGUP)", u_dut.fsm_state);
        if (u_dut.fsm_state == 2'd1) begin
            $display("  [PASS] 平衡态跌落后自动回退至起摆态重新拉起，系统具备自恢复鲁棒性!");
        end else begin
            $display("  [FAIL] 跌落状态未正确转换!");
            test_pass = 0;
        end

        // ---------------------------------------------------------------------
        // TEST 5: 点动按键 SW4 模式轮换测试 (SW4: key_sw[3])
        // ---------------------------------------------------------------------
        $display("\n[TEST 5] 模拟点按 SW4 切换控制轨迹模式并验证斜坡平滑器 (F8)...");
        simulated_adc_data = 12'd2048;
        #100000;

        // 点按 SW4 (key_sw[3])
        key_sw[3] = 1'b0;
        #400;
        key_sw[3] = 1'b1;
        #5000;
        $display("  切换第 1 次后 traj_mode: %0d, 目标过渡中: alpha_ref: %0d (平滑步进中)", u_dut.traj_mode, u_dut.alpha_ref_q16);

        ramp_guard = 0;
        while (u_dut.alpha_ref_q16 != 32'sd51472 && ramp_guard < 3000) begin
            #10000;
            ramp_guard = ramp_guard + 1;
        end

        $display("  斜坡过渡完成 (耗费 %0d 拍), 最终 alpha_ref: %0d (期望: 51472 对应 +45度)", 
                 ramp_guard, u_dut.alpha_ref_q16);

        if (ramp_guard < 3000 && u_dut.alpha_ref_q16 == 32'sd51472) begin
            $display("  [PASS] 成功平滑线性过渡到 +45 度目标位置 (F8 修复成功)!");
        end else begin
            $display("  [FAIL] 斜坡过渡超时或未达到目标位置! 实际 alpha_ref: %0d", u_dut.alpha_ref_q16);
            test_pass = 0;
        end

        // ---------------------------------------------------------------------
        // TEST 6: 转臂多圈软限位保护判定测试 (D3 / TEST 6)
        // ---------------------------------------------------------------------
        $display("\n[TEST 6] 模拟转臂大范围正向狂转并触发软限位保护 (D3)...");
        repeat (2010) begin
            #100 enc_a = 1'b1;
            #100 enc_b = 1'b1;
            #100 enc_a = 1'b0;
            #100 enc_b = 1'b0;
        end
        #40000;

        $display("  极限旋转后 pulse_count: %0d, soft_limit_err: %b", 
                 u_dut.pulse_count, u_dut.soft_limit_err);
        $display("  软限位触发后 current_state: %0d (期望: 3=STATE_PROTECT), PWM: %0d", 
                 u_dut.fsm_state, u_dut.final_pwm_duty);

        if (u_dut.fsm_state == 2'd3 && u_dut.final_pwm_duty == 0) begin
            $display("  [PASS] 转臂超限保护触发成功，电机强制切断并报警 (D3 修复成功)!");
        end else begin
            $display("  [FAIL] 超限未锁存进入保护态!");
            test_pass = 0;
        end

        // ---------------------------------------------------------------------
        // TEST 7: 串口在线参数查询与回显指令验证 ('P' / '?')
        // ---------------------------------------------------------------------
        $display("\n[TEST 7] 测试串口发送 'P' 触发当前生效参数 ASCII 回显...");
        // 发送 ASCII 字符 'P' (0x50)
        send_uart_byte(8'h50);
        #10000;

        if (u_dut.u_uart_telemetry.param_query_pending || 
            u_dut.u_uart_telemetry.state == 3'd5 || 
            u_dut.u_uart_telemetry.state == 3'd6 || 
            u_dut.u_uart_telemetry.state == 3'd7 || 
            u_dut.u_uart_telemetry.state == 3'd4) begin
            $display("  [PASS] 成功检测到 'P' 查询触发并进入参数转换与回显发送状态机!");
        end else begin
            $display("  [FAIL] 未触发参数查询回显状态机!");
            test_pass = 0;
        end

        // 最终汇总判定
        $display("\n-----------------------------------------------------------------");
        if (test_pass) begin
            $display("   [ALL PASS] J280 硬件顶层模块全部 7 项功能验证通过! (ALL PASSED)  ");
        end else begin
            $display("   [FAIL] 部分测试未通过，请核查上述失败日志!                     ");
        end
        $display("-----------------------------------------------------------------\n");

        $finish;
    end

endmodule
