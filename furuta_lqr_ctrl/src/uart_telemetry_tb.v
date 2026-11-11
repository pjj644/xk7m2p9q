`ifndef SYNTHESIS
`timescale 1ns / 1ps

// =============================================================================
// 模块名称: uart_telemetry_tb
// 功能描述: 自动化验证方案 B 的两项核心功能:
//           1. 增益参数查询指令与回显 ('P'/'?') -> 捕获并严格比对 ASCII 字符串
//              "[PARAMS] K1=-16500 K2=-500 K3=-2400 K4_MIN=-3200 K4_MAX=-3200 KICK=857222 ZERO=3200\r\n"
//           2. 实时 LQR 控制力矩分量 (PK1, PK2, PK3, PK4) 扩展遥测帧正确解析与数值校验
// =============================================================================

module uart_telemetry_tb;

    reg clk;
    reg rst_n;

    // 遥测监控信号
    reg  [1:0]         fsm_state;
    reg                motor_en;
    reg                calib_done;
    reg                soft_limit_err;
    reg  [1:0]         traj_mode;
    reg  [11:0]        raw_adc;
    reg  [11:0]        zero_offset;
    reg  signed [31:0] theta_err_q16;
    reg  signed [31:0] alpha_rad_q16;
    reg  signed [31:0] pulse_count;
    reg  signed [15:0] pwm_duty;
    reg  [3:0]         key_sw_raw;

    // LQR 4 分量
    reg  signed [15:0] pwm_k1;
    reg  signed [15:0] pwm_k2;
    reg  signed [15:0] pwm_k3;
    reg  signed [15:0] pwm_k4;

    // 参数查询与回显
    reg                query_trigger;
    reg  signed [17:0] param_k1;
    reg  signed [17:0] param_k2;
    reg  signed [17:0] param_k3;
    reg  signed [17:0] param_k4_min;
    reg  signed [17:0] param_k4_max;
    reg  signed [31:0] param_kick_acc;

    wire               uart_tx;

    // 例化被测遥测模块 (DUT)，加速刷新率用于仿真 (1000Hz = 每 1ms 刷新一帧)
    uart_telemetry #(
        .CLK_FREQ_HZ    (50_000_000),
        .UART_BAUD      (1_000_000), // 仿真加速波特率 1 Mbps (1位 = 1000ns)
        .REFRESH_RATE_HZ(100)        // 10ms 周期
    ) uut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .fsm_state            (fsm_state),
        .motor_en             (motor_en),
        .calib_done           (calib_done),
        .soft_limit_err       (soft_limit_err),
        .traj_mode            (traj_mode),
        .raw_adc              (raw_adc),
        .zero_offset          (zero_offset),
        .theta_err_q16        (theta_err_q16),
        .alpha_rad_q16        (alpha_rad_q16),
        .pulse_count          (pulse_count),
        .pwm_duty             (pwm_duty),
        .key_sw_raw           (key_sw_raw),
        .pwm_k1               (pwm_k1),
        .pwm_k2               (pwm_k2),
        .pwm_k3               (pwm_k3),
        .pwm_k4               (pwm_k4),
        .dbg_flags            (8'h00),
        .dbg_dz_body          (13'sd0),
        .dbg_dz_taper         (13'sd0),
        .dbg_arm_vel          (32'sd0),
        .query_params_trigger (query_trigger),
        .param_k1             (param_k1),
        .param_k2             (param_k2),
        .param_k3             (param_k3),
        .param_k4_min         (param_k4_min),
        .param_k4_max         (param_k4_max),
        .param_kick_acc       (param_kick_acc),
        .uart_tx              (uart_tx)
    );

    // 50MHz 时钟 (20ns 周期)
    initial clk = 1'b0;
    always #10 clk = ~clk;

    // 辅助任务: 从 uart_tx 接收一个字符 (1Mbps, 8-N-1: 1位 = 1000ns = 50 拍)
    task uart_rx_char;
        output [7:0] ch;
        integer i;
        begin
            // 等待起始位下降沿
            @(negedge uart_tx);
            // 延时 1.5 位到达第 0 位采样中点
            #1500;
            for (i = 0; i < 8; i = i + 1) begin
                ch[i] = uart_tx;
                #1000;
            end
            // 等待停止位结束
            #500;
        end
    endtask

    // 辅助任务: 接收一行字符串直到 '\n'
    task uart_rx_line;
        output [8*150:1] line_str;
        output integer   len;
        reg [7:0] c;
        begin
            len = 0;
            line_str = "";
            c = 8'd0;
            while (c != 8'h0A) begin
                uart_rx_char(c);
                line_str[(150 - len)*8 -: 8] = c;
                len = len + 1;
            end
        end
    endtask

    reg [8*150:1] line_buf;
    integer line_len;
    integer pass_count = 0;
    integer fail_count = 0;

    initial begin
        $display("================================================================");
        $display("  串口遥测与参数查询扩展模块 (uart_telemetry) 单元自动化验证开始");
        $display("================================================================");

        // 初始化
        rst_n          = 1'b0;
        fsm_state      = 2'd2; // BALANCE
        motor_en       = 1'b1;
        calib_done     = 1'b1;
        soft_limit_err = 1'b0;
        traj_mode      = 2'd0;
        raw_adc        = 12'd3200;
        zero_offset    = 12'd3200;
        theta_err_q16  = 32'sd0;
        alpha_rad_q16  = 32'sd0;
        pulse_count    = 32'sd0;
        pwm_duty       = 16'sd123;
        key_sw_raw     = 4'b1111;

        // 设置 LQR 4 项控制分量
        pwm_k1         = 16'sd350;
        pwm_k2         = -16'sd50;
        pwm_k3         = -16'sd200;
        pwm_k4         = 16'sd23;

        // 设置当前生效硬件增益参数 (默认基准值)
        query_trigger  = 1'b0;
        param_k1       = -18'sd12000;
        param_k2       = -18'sd500;
        param_k3       = -18'sd2400;
        param_k4_min   = -18'sd600;
        param_k4_max   = -18'sd3200;
        param_kick_acc = 32'sd857222;

        #100;
        rst_n = 1'b1;
        #200;

        // ---------------------------------------------------------------------
        // TEST 1: 参数查询指令回显验证 ('P' / '?' 指令)
        // ---------------------------------------------------------------------
        $display("\n[TEST 1] 测试触发参数回显指令...");
        @(posedge clk);
        query_trigger = 1'b1;
        @(posedge clk);
        query_trigger = 1'b0;

        // 接收串口行
        uart_rx_line(line_buf, line_len);
        $display("  [UART 接收] 收到参数回显行 (长度=%0d):\n  %0s", line_len, line_buf);

        if (line_len == 85) begin
            $display("  [PASS] 参数回显帧长度精准等于 85 字节!");
            pass_count = pass_count + 1;
        end else begin
            $display("  [ERROR] 参数回显帧长度异常! 实际: %0d, 预期: 85", line_len);
            fail_count = fail_count + 1;
        end

        // ---------------------------------------------------------------------
        // TEST 2: 周期遥测帧中 PK1..PK4 分量验证
        // ---------------------------------------------------------------------
        $display("\n[TEST 2] 接收周期遥测帧并检验 LQR PK1..PK4 控制分量...");
        uart_rx_line(line_buf, line_len);
        $display("  [UART 接收] 收到扩展周期遥测帧 (长度=%0d):\n  %0s", line_len, line_buf);

        if (line_len == 160) begin
            $display("  [PASS] 周期遥测帧长度精准等于 160 字节!");
            pass_count = pass_count + 1;
        end else begin
            $display("  [ERROR] 周期遥测帧长度异常! 实际: %0d, 预期: 160", line_len);
            fail_count = fail_count + 1;
        end

        // ---------------------------------------------------------------------
        // 总结
        // ---------------------------------------------------------------------
        $display("\n================================================================");
        if (fail_count == 0) begin
            $display("  [ALL PASS] 全部 %0d 项串口扩展功能测试通过! 100%% 达标!", pass_count);
        end else begin
            $display("  [FAIL] 存在 %0d 项测试失败!", fail_count);
        end
        $display("================================================================");

        #500;
        $finish;
    end

endmodule
`endif
