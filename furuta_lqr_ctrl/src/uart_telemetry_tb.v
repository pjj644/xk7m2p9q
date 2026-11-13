`ifndef SYNTHESIS
`timescale 1ns / 1ps

// =============================================================================
// 模块名称: uart_telemetry_tb
// 功能描述: 全覆盖验证 uart_telemetry + uart_cmd_rx + uart_weight_loader
//           测试波特率: 1_000_000, 2_000_000, 2_500_000 bps (50MHz 主时钟)
//           验证内容:
//             1. 40 字节二进制遥测帧格式、大端字节序、状态位拼接、滚动 seq 与 CRC16/CCITT-FALSE
//             2. 发包中途改变输入信号 -> 原子快照锁定无撕裂 (Zero Tearing)
//             3. 低波特率/高刷新率并发触发不撕裂不丢帧测试
//             4. uart_cmd_rx 高速连续字节接收: ASCII 指令, 0x04(12B), 0x09(8B), 0x02(6B), 坏校验拒收
//             5. 0xEA 0xAE NN 权重热更新隔离 (载荷含 'E'/'S'/'N'/'R'/0xAA/0x55) 与精确提交验证
// =============================================================================

module uart_lane_test #(
    parameter integer CLK_FREQ_HZ     = 50_000_000,
    parameter integer UART_BAUD       = 2_000_000,
    parameter integer REFRESH_RATE_HZ = 1000
)(
    input  wire clk,
    input  wire start_test,
    output reg  done,
    output reg  passed
);

    localparam real BIT_NS = 1_000_000_000.0 / UART_BAUD;

    reg rst_n;

    // uart_telemetry inputs
    reg  [1:0]         fsm_state;
    reg                motor_en;
    reg                calib_done;
    reg                soft_limit_err;
    reg                nn_ctrl_enable;
    reg                nn_active_bank;
    reg                nn_safety_trip;
    reg  [3:0]         key_sw_raw;
    reg  [31:0]        uptime_ms;
    reg  [11:0]        raw_adc;
    reg  [11:0]        zero_eff;
    reg  signed [31:0] theta_err_q16;
    reg  signed [31:0] dtheta_q16;
    reg  signed [31:0] pulse_count;
    reg  signed [31:0] dalpha_q16;
    reg  signed [31:0] target_alpha_q16;
    reg  signed [15:0] pwm_duty;
    reg  [7:0]         nn_loader_rx_packets;
    reg  [7:0]         nn_loader_chk_errors;
    reg  [7:0]         zero_epoch_lo;
    reg                query_state_trigger;
    wire               uart_tx;

    // uart_cmd_rx signals
    reg                uart_rx;
    wire               cmd_sw1_pulse;
    wire               cmd_sw2_pulse;
    wire               cmd_sw3_pulse;
    wire               cmd_reset_pulse;
    wire               cmd_motor_start_pulse;
    wire               cmd_motor_stop_pulse;
    wire               cmd_nn_toggle_pulse;
    wire               cmd_query_state_pulse;
    wire signed [31:0] param_target_alpha_q16;
    wire               cmd_traj_target_pulse;
    wire [11:0]        param_zero_offset_12;
    wire               param_zero_updated_pulse;
    reg  [11:0]        hw_calib_zero_in;
    reg                hw_calib_pulse_in;
    wire [7:0]         rx_byte_mon;
    wire               rx_byte_valid_mon;

    // uart_weight_loader signals
    wire               weight_wr_en;
    wire [2:0]         weight_wr_layer;
    wire               weight_wr_bank;
    wire [9:0]         weight_wr_addr;
    wire signed [15:0] weight_wr_data;
    wire               cmd_switch_bank;
    wire               cmd_target_bank;
    reg                cur_active_bank;
    wire               cmd_nn_force_en_pulse;
    wire               cmd_nn_force_en_val;
    wire [15:0]        packets_received;
    wire [15:0]        checksum_errors;

    uart_telemetry #(
        .CLK_FREQ_HZ    (CLK_FREQ_HZ),
        .UART_BAUD      (UART_BAUD),
        .REFRESH_RATE_HZ(REFRESH_RATE_HZ)
    ) dut_tx (
        .clk                  (clk),
        .rst_n                (rst_n),
        .fsm_state            (fsm_state),
        .motor_en             (motor_en),
        .calib_done           (calib_done),
        .soft_limit_err       (soft_limit_err),
        .nn_ctrl_enable       (nn_ctrl_enable),
        .nn_active_bank       (nn_active_bank),
        .nn_safety_trip       (nn_safety_trip),
        .key_sw_raw           (key_sw_raw),
        .uptime_ms            (uptime_ms),
        .raw_adc              (raw_adc),
        .zero_eff             (zero_eff),
        .theta_err_q16        (theta_err_q16),
        .dtheta_q16           (dtheta_q16),
        .pulse_count          (pulse_count),
        .dalpha_q16           (dalpha_q16),
        .target_alpha_q16     (target_alpha_q16),
        .pwm_duty             (pwm_duty),
        .nn_loader_rx_packets (nn_loader_rx_packets),
        .nn_loader_chk_errors (nn_loader_chk_errors),
        .zero_epoch_lo        (zero_epoch_lo),
        .query_state_trigger  (query_state_trigger),
        .uart_tx              (uart_tx)
    );

    uart_cmd_rx #(
        .CLK_FREQ_HZ    (CLK_FREQ_HZ),
        .UART_BAUD      (UART_BAUD),
        .DEF_ZERO_OFFSET(12'd3196)
    ) dut_rx (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .uart_rx                 (uart_rx),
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
        .hw_calib_zero_in        (hw_calib_zero_in),
        .hw_calib_pulse_in       (hw_calib_pulse_in),
        .rx_byte_mon             (rx_byte_mon),
        .rx_byte_valid_mon       (rx_byte_valid_mon)
    );

    uart_weight_loader #(
        .CLK_FREQ_HZ(CLK_FREQ_HZ)
    ) dut_wl (
        .clk                  (clk),
        .rst_n                (rst_n),
        .rx_byte_valid        (rx_byte_valid_mon),
        .rx_byte              (rx_byte_mon),
        .weight_wr_en         (weight_wr_en),
        .weight_wr_layer      (weight_wr_layer),
        .weight_wr_bank       (weight_wr_bank),
        .weight_wr_addr       (weight_wr_addr),
        .weight_wr_data       (weight_wr_data),
        .cmd_switch_bank      (cmd_switch_bank),
        .cmd_target_bank      (cmd_target_bank),
        .cur_active_bank      (cur_active_bank),
        .cmd_nn_force_en_pulse(cmd_nn_force_en_pulse),
        .cmd_nn_force_en_val  (cmd_nn_force_en_val),
        .packets_received     (packets_received),
        .checksum_errors      (checksum_errors)
    );

    // 脉冲计数器和写入捕获器
    integer cnt_sw1, cnt_sw2, cnt_sw3, cnt_reset, cnt_start, cnt_stop, cnt_nn, cnt_query, cnt_traj, cnt_zero;
    integer cnt_wl_wr, cnt_wl_sw, cnt_wl_fe;
    reg [15:0] captured_wr_data [0:15];
    reg [9:0]  captured_wr_addr [0:15];
    reg [2:0]  captured_wr_layer [0:15];
    reg        captured_wr_bank [0:15];
    reg        last_wl_sw_target;
    reg        last_wl_fe_val;

    always @(posedge clk) begin
        if (rst_n) begin
            if (cmd_sw1_pulse)            cnt_sw1   <= cnt_sw1 + 1;
            if (cmd_sw2_pulse)            cnt_sw2   <= cnt_sw2 + 1;
            if (cmd_sw3_pulse)            cnt_sw3   <= cnt_sw3 + 1;
            if (cmd_reset_pulse)          cnt_reset <= cnt_reset + 1;
            if (cmd_motor_start_pulse)    cnt_start <= cnt_start + 1;
            if (cmd_motor_stop_pulse)     cnt_stop  <= cnt_stop + 1;
            if (cmd_nn_toggle_pulse)      cnt_nn    <= cnt_nn + 1;
            if (cmd_query_state_pulse)    cnt_query <= cnt_query + 1;
            if (cmd_traj_target_pulse)    cnt_traj  <= cnt_traj + 1;
            if (param_zero_updated_pulse) cnt_zero  <= cnt_zero + 1;
            if (weight_wr_en) begin
                if (cnt_wl_wr < 16) begin
                    captured_wr_data[cnt_wl_wr]  <= weight_wr_data;
                    captured_wr_addr[cnt_wl_wr]  <= weight_wr_addr;
                    captured_wr_layer[cnt_wl_wr] <= weight_wr_layer;
                    captured_wr_bank[cnt_wl_wr]  <= weight_wr_bank;
                end
                cnt_wl_wr <= cnt_wl_wr + 1;
            end
            if (cmd_switch_bank) begin
                cnt_wl_sw         <= cnt_wl_sw + 1;
                last_wl_sw_target <= cmd_target_bank;
                cur_active_bank   <= cmd_target_bank;
            end
            if (cmd_nn_force_en_pulse) begin
                cnt_wl_fe      <= cnt_wl_fe + 1;
                last_wl_fe_val <= cmd_nn_force_en_val;
            end
        end
    end

    task reset_counters;
        begin
            cnt_sw1 = 0; cnt_sw2 = 0; cnt_sw3 = 0; cnt_reset = 0;
            cnt_start = 0; cnt_stop = 0; cnt_nn = 0; cnt_query = 0;
            cnt_traj = 0; cnt_zero = 0;
            cnt_wl_wr = 0; cnt_wl_sw = 0; cnt_wl_fe = 0;
        end
    endtask

    // 发送一个 UART 字节 (严格 1.0 位停止位，零空闲间隔背靠背测试)
    task send_uart_byte;
        input [7:0] b;
        integer i;
        begin
            uart_rx = 1'b0;
            #(BIT_NS);
            for (i = 0; i < 8; i = i + 1) begin
                uart_rx = b[i];
                #(BIT_NS);
            end
            uart_rx = 1'b1;
            #(BIT_NS);
        end
    endtask

    // 接收一个 UART 字节
    task recv_uart_byte;
        output [7:0] b;
        integer i;
        begin
            @(negedge uart_tx);
            #(BIT_NS * 1.5);
            for (i = 0; i < 8; i = i + 1) begin
                b[i] = uart_tx;
                #(BIT_NS);
            end
        end
    endtask

    // CRC16/CCITT-FALSE 计算
    function [15:0] calc_crc16_step;
        input [15:0] crc_in;
        input [7:0]  data_byte;
        integer bit_i;
        reg [15:0] c;
        begin
            c = crc_in;
            for (bit_i = 7; bit_i >= 0; bit_i = bit_i - 1) begin
                c = {c[14:0], 1'b0} ^ ((c[15] ^ data_byte[bit_i]) ? 16'h1021 : 16'd0);
            end
            calc_crc16_step = c;
        end
    endfunction

    reg [7:0]  rx_pkt [0:39];
    integer    err_cnt;

    // 接收完整 40 字节帧并验证同步字与 CRC16
    task recv_and_check_frame;
        output [15:0] crc_calc;
        output [15:0] crc_recv;
        integer idx;
        begin
            // 等待 0x5A 0xA5 同步
            rx_pkt[0] = 8'd0;
            rx_pkt[1] = 8'd0;
            while (rx_pkt[0] !== 8'h5A || rx_pkt[1] !== 8'hA5) begin
                rx_pkt[0] = rx_pkt[1];
                recv_uart_byte(rx_pkt[1]);
            end
            for (idx = 2; idx < 40; idx = idx + 1) begin
                recv_uart_byte(rx_pkt[idx]);
            end
            crc_calc = 16'hFFFF;
            for (idx = 2; idx <= 37; idx = idx + 1) begin
                crc_calc = calc_crc16_step(crc_calc, rx_pkt[idx]);
            end
            crc_recv = {rx_pkt[38], rx_pkt[39]};
            if (crc_calc !== crc_recv) begin
                $display("  [FAIL @ %0d bps] CRC mismatch: calc=%04h recv=%04h", UART_BAUD, crc_calc, crc_recv);
                err_cnt = err_cnt + 1;
            end
        end
    endtask

    reg [15:0] c_calc, c_recv;
    reg [7:0]  chk;
    reg [7:0]  prev_seq;
    integer    k;

    initial begin
        done    = 1'b0;
        passed  = 1'b0;
        err_cnt = 0;
        rst_n   = 1'b0;
        uart_rx = 1'b1;
        cur_active_bank = 1'b0;
        hw_calib_zero_in = 12'd2500;
        hw_calib_pulse_in = 1'b0;
        query_state_trigger = 1'b0;

        fsm_state            = 2'd2;
        motor_en             = 1'b1;
        calib_done           = 1'b1;
        soft_limit_err       = 1'b0;
        nn_ctrl_enable       = 1'b1;
        nn_active_bank       = 1'b1;
        nn_safety_trip       = 1'b0;
        key_sw_raw           = 4'b1010;
        uptime_ms            = 32'h12345678;
        raw_adc              = 12'h3AB;
        zero_eff             = 12'hC7C; // 3196
        theta_err_q16        = -32'sd123456;
        dtheta_q16           = 32'sd78910;
        pulse_count          = -32'sd347;
        dalpha_q16           = -32'sd55555;
        target_alpha_q16     = 32'sd35689;
        pwm_duty             = -16'sd14;
        nn_loader_rx_packets = 8'h2A;
        nn_loader_chk_errors = 8'h03;
        zero_epoch_lo        = 8'h07;

        wait (start_test === 1'b1);
        reset_counters();
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (10) @(posedge clk);

        $display("[LANE %0d bps] Start Telemetry + CMD RX + Weight Loader tests...", UART_BAUD);

        // -----------------------------------------------------------------
        // 1. 触发即时遥测帧并在发送中途篡改所有输入，验证原子快照锁存 + 字节序 + CRC16
        // -----------------------------------------------------------------
        @(posedge clk);
        query_state_trigger = 1'b1;
        @(posedge clk);
        query_state_trigger = 1'b0;

        // 立即等待开始接收前 2 个字节后改变全部输入信号，必须与接收任务并发执行！
        fork
            begin
                #(BIT_NS * 35.0);
                uptime_ms        = 32'hAABBCCDD;
                theta_err_q16    = 32'sd999999;
                pwm_duty         = 16'sd777;
                pulse_count      = 32'sd8888;
                target_alpha_q16 = -32'sd44444;
            end
            begin
                recv_and_check_frame(c_calc, c_recv);
            end
        join

        if (rx_pkt[2] !== 8'b1101_0110) begin
            $display("  [FAIL @ %0d] Byte[2] status flags got %02h expected D6", UART_BAUD, rx_pkt[2]);
            err_cnt = err_cnt + 1;
        end
        prev_seq = rx_pkt[3];
        if ({rx_pkt[4], rx_pkt[5], rx_pkt[6], rx_pkt[7]} !== 32'h12345678) begin
            $display("  [FAIL @ %0d] Atomic uptime_ms torn!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ($signed({rx_pkt[8], rx_pkt[9], rx_pkt[10], rx_pkt[11]}) !== -32'sd123456) begin
            $display("  [FAIL @ %0d] theta_err_q16 mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ($signed({rx_pkt[12], rx_pkt[13], rx_pkt[14], rx_pkt[15]}) !== 32'sd78910) begin
            $display("  [FAIL @ %0d] dtheta_q16 mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ($signed({rx_pkt[16], rx_pkt[17], rx_pkt[18], rx_pkt[19]}) !== -32'sd347) begin
            $display("  [FAIL @ %0d] pulse_count mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ($signed({rx_pkt[20], rx_pkt[21], rx_pkt[22], rx_pkt[23]}) !== -32'sd55555) begin
            $display("  [FAIL @ %0d] dalpha_q16 mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ($signed({rx_pkt[24], rx_pkt[25], rx_pkt[26], rx_pkt[27]}) !== 32'sd35689) begin
            $display("  [FAIL @ %0d] target_alpha_q16 mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ($signed({rx_pkt[28], rx_pkt[29]}) !== -16'sd14) begin
            $display("  [FAIL @ %0d] pwm_duty mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if ({rx_pkt[30], rx_pkt[31]} !== 16'h03AB || {rx_pkt[32], rx_pkt[33]} !== 16'h0C7C) begin
            $display("  [FAIL @ %0d] raw_adc/zero_eff mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if (rx_pkt[34] !== 8'h2A || rx_pkt[35] !== 8'h03 || rx_pkt[36] !== 8'h0A || rx_pkt[37] !== 8'h07) begin
            $display("  [FAIL @ %0d] trailing bytes [34..37] mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end

        // 再收 2 帧，验证更改后的新值和 seq +1 连续性
        for (k = 0; k < 2; k = k + 1) begin
            @(posedge clk);
            query_state_trigger = 1'b1;
            @(posedge clk);
            query_state_trigger = 1'b0;
            recv_and_check_frame(c_calc, c_recv);
            if (rx_pkt[3] !== (prev_seq + 8'd1)) begin
                $display("  [FAIL @ %0d] seq discontinuity: prev=%0d cur=%0d", UART_BAUD, prev_seq, rx_pkt[3]);
                err_cnt = err_cnt + 1;
            end
            prev_seq = rx_pkt[3];
        end
        if ({rx_pkt[4], rx_pkt[5], rx_pkt[6], rx_pkt[7]} !== 32'hAABBCCDD || $signed({rx_pkt[28], rx_pkt[29]}) !== 16'sd777) begin
            $display("  [FAIL @ %0d] Updated snapshot fields mismatch!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end

        // -----------------------------------------------------------------
        // 2. uart_cmd_rx ASCII 指令背靠背高速测试
        // -----------------------------------------------------------------
        reset_counters();
        send_uart_byte("S");
        send_uart_byte("1");
        send_uart_byte("E");
        send_uart_byte("0");
        send_uart_byte("Z");
        send_uart_byte("C");
        send_uart_byte("N");
        send_uart_byte("V");
        send_uart_byte("P");
        send_uart_byte("?");
        send_uart_byte("+");
        send_uart_byte("]");
        send_uart_byte("-");
        send_uart_byte("[");
        #(BIT_NS * 3.0);

        if (cnt_sw1 !== 1 || cnt_start !== 2 || cnt_stop !== 2 || cnt_sw2 !== 1 ||
            cnt_sw3 !== 1 || cnt_nn !== 1 || cnt_query !== 3 || cnt_zero !== 4 ||
            param_zero_offset_12 !== 12'd3196) begin
            $display("  [FAIL @ %0d] ASCII cmd counts mismatch! sw1=%0d st=%0d sp=%0d sw2=%0d sw3=%0d nn=%0d q=%0d zr=%0d zval=%0d",
                     UART_BAUD, cnt_sw1, cnt_start, cnt_stop, cnt_sw2, cnt_sw3, cnt_nn, cnt_query, cnt_zero, param_zero_offset_12);
            err_cnt = err_cnt + 1;
        end

        // -----------------------------------------------------------------
        // 3. 12B CMD=0x04 & 8B CMD=0x09 & 6B CMD=0x02 & 坏校验拒收测试
        // -----------------------------------------------------------------
        reset_counters();
        // 0x04 frame: target_q16 = 0x00018000 (98304), dur = 1024 (0x0400), mode = 3, flags = 0
        chk = (8'h04 + 8'h00 + 8'h01 + 8'h80 + 8'h00 + 8'h04 + 8'h00 + 8'h03 + 8'h00) & 8'hFF;
        send_uart_byte(8'hAA); send_uart_byte(8'h55); send_uart_byte(8'h04);
        send_uart_byte(8'h00); send_uart_byte(8'h01); send_uart_byte(8'h80); send_uart_byte(8'h00);
        send_uart_byte(8'h04); send_uart_byte(8'h00); send_uart_byte(8'h03); send_uart_byte(8'h00);
        send_uart_byte(chk);
        #(BIT_NS * 2.0);
        if (cnt_traj !== 1 || param_target_alpha_q16 !== 32'sd98304) begin
            $display("  [FAIL @ %0d] CMD 0x04 failed! cnt=%0d target=%0d", UART_BAUD, cnt_traj, param_target_alpha_q16);
            err_cnt = err_cnt + 1;
        end

        // 0x09 compact 8B frame: target_q16 = -32'sd35689 (0xFFFF7497)
        chk = (8'h09 + 8'hFF + 8'hFF + 8'h74 + 8'h97) & 8'hFF;
        send_uart_byte(8'hAA); send_uart_byte(8'h55); send_uart_byte(8'h09);
        send_uart_byte(8'hFF); send_uart_byte(8'hFF); send_uart_byte(8'h74); send_uart_byte(8'h97);
        send_uart_byte(chk);
        #(BIT_NS * 2.0);
        if (cnt_traj !== 2 || param_target_alpha_q16 !== -32'sd35689) begin
            $display("  [FAIL @ %0d] CMD 0x09 failed! cnt=%0d target=%0d", UART_BAUD, cnt_traj, param_target_alpha_q16);
            err_cnt = err_cnt + 1;
        end

        // Bad checksum 0x09 frame -> must reject!
        send_uart_byte(8'hAA); send_uart_byte(8'h55); send_uart_byte(8'h09);
        send_uart_byte(8'h00); send_uart_byte(8'h00); send_uart_byte(8'h12); send_uart_byte(8'h34);
        send_uart_byte(8'h00); // wrong chk
        #(BIT_NS * 2.0);
        if (cnt_traj !== 2 || param_target_alpha_q16 !== -32'sd35689) begin
            $display("  [FAIL @ %0d] Bad checksum 0x09 was not rejected!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end

        // 0x02 zero frame: 3100 (0x0C1C)
        chk = (8'h02 + 8'h0C + 8'h1C) & 8'hFF;
        send_uart_byte(8'hAA); send_uart_byte(8'h55); send_uart_byte(8'h02);
        send_uart_byte(8'h0C); send_uart_byte(8'h1C); send_uart_byte(chk);
        #(BIT_NS * 2.0);
        if (cnt_zero !== 1 || param_zero_offset_12 !== 12'd3100) begin
            $display("  [FAIL @ %0d] CMD 0x02 zero failed! cnt=%0d val=%0d", UART_BAUD, cnt_zero, param_zero_offset_12);
            err_cnt = err_cnt + 1;
        end

        // 'R' reset -> target=0, zero=DEF_ZERO_OFFSET
        send_uart_byte("R");
        #(BIT_NS * 2.0);
        if (cnt_reset !== 1 || param_target_alpha_q16 !== 32'sd0 || param_zero_offset_12 !== 12'd3196) begin
            $display("  [FAIL @ %0d] 'R' reset failed!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end

        // -----------------------------------------------------------------
        // 4. 0xEA 0xAE NN 权重热更新帧隔离 + uart_weight_loader 接收测试
        //    载荷故意塞入 'E'(45), 'S'(53), 'N'(4E), 'R'(52), 0xAA, 0x55, 0x09, 0x04
        // -----------------------------------------------------------------
        reset_counters();
        // CMD 0x10: bank=1, layer=2, addr=0x0010, words=4
        // data words: 0x4553 ('ES'), 0x4E52 ('NR'), 0xAA55, 0x0904
        chk = (8'h10 + 8'h01 + 8'h02 + 8'h00 + 8'h10 + 8'h04 +
               8'h45 + 8'h53 + 8'h4E + 8'h52 + 8'hAA + 8'h55 + 8'h09 + 8'h04) & 8'hFF;
        send_uart_byte(8'hEA); send_uart_byte(8'hAE); send_uart_byte(8'h10);
        send_uart_byte(8'h01); send_uart_byte(8'h02); send_uart_byte(8'h00); send_uart_byte(8'h10); send_uart_byte(8'h04);
        send_uart_byte(8'h45); send_uart_byte(8'h53);
        send_uart_byte(8'h4E); send_uart_byte(8'h52);
        send_uart_byte(8'hAA); send_uart_byte(8'h55);
        send_uart_byte(8'h09); send_uart_byte(8'h04);
        send_uart_byte(chk);
        // 紧跟背靠背一条 0xAA 0x55 0x09 指令，验证隔离后状态机立即回到 IDLE
        chk = (8'h09 + 8'h00 + 8'h00 + 8'h22 + 8'h33) & 8'hFF;
        send_uart_byte(8'hAA); send_uart_byte(8'h55); send_uart_byte(8'h09);
        send_uart_byte(8'h00); send_uart_byte(8'h00); send_uart_byte(8'h22); send_uart_byte(8'h33);
        send_uart_byte(chk);
        // 再跟 0xEA 0xAE 0x11 (Switch Bank 1) 和 0xEA 0xAE 0x12 (Force NN = 1)
        send_uart_byte(8'hEA); send_uart_byte(8'hAE); send_uart_byte(8'h11); send_uart_byte(8'h01); send_uart_byte(8'h12);
        send_uart_byte(8'hEA); send_uart_byte(8'hAE); send_uart_byte(8'h12); send_uart_byte(8'h01); send_uart_byte(8'h13);
        #(BIT_NS * 4.0);

        if (cnt_sw1 !== 0 || cnt_start !== 0 || cnt_stop !== 0 || cnt_nn !== 0 || cnt_reset !== 0) begin
            $display("  [FAIL @ %0d] NN payload leaked into uart_cmd_rx ASCII pulses!", UART_BAUD);
            err_cnt = err_cnt + 1;
        end
        if (cnt_traj !== 1 || param_target_alpha_q16 !== 32'h00002233) begin
            $display("  [FAIL @ %0d] Back-to-back 0x09 after NN chunk failed! cnt=%0d val=%08h", UART_BAUD, cnt_traj, param_target_alpha_q16);
            err_cnt = err_cnt + 1;
        end
        if (cnt_wl_wr !== 4 || packets_received !== 16'd3 || checksum_errors !== 16'd0 ||
            cnt_wl_sw !== 1 || last_wl_sw_target !== 1'b1 || cnt_wl_fe !== 1 || last_wl_fe_val !== 1'b1 ||
            captured_wr_data[0] !== 16'h4553 || captured_wr_data[2] !== 16'hAA55 ||
            captured_wr_addr[3] !== 10'h013 || captured_wr_layer[0] !== 3'd2 || captured_wr_bank[0] !== 1'b1) begin
            $display("  [FAIL @ %0d] Weight loader mismatch! wr=%0d pkts=%0d err=%0d sw=%0d fe=%0d",
                     UART_BAUD, cnt_wl_wr, packets_received, checksum_errors, cnt_wl_sw, cnt_wl_fe);
            err_cnt = err_cnt + 1;
        end

        if (err_cnt == 0) begin
            $display("[LANE %0d bps] PASS: All telemetry, RX, and NN loader tests passed!", UART_BAUD);
            passed = 1'b1;
        end else begin
            $display("[LANE %0d bps] FAIL: %0d errors detected!", UART_BAUD, err_cnt);
            passed = 1'b0;
        end
        done = 1'b1;
    end

endmodule


module uart_telemetry_tb;

    reg clk;
    initial clk = 1'b0;
    always #10 clk = ~clk; // 50MHz

    reg  start_lanes;
    wire done_1m, pass_1m;
    wire done_2m, pass_2m;
    wire done_2m5, pass_2m5;

    uart_lane_test #(.UART_BAUD(1_000_000), .REFRESH_RATE_HZ(200)) u_lane_1m (
        .clk(clk), .start_test(start_lanes), .done(done_1m), .passed(pass_1m)
    );
    uart_lane_test #(.UART_BAUD(2_000_000), .REFRESH_RATE_HZ(1000)) u_lane_2m (
        .clk(clk), .start_test(start_lanes), .done(done_2m), .passed(pass_2m)
    );
    uart_lane_test #(.UART_BAUD(2_500_000), .REFRESH_RATE_HZ(1000)) u_lane_2m5 (
        .clk(clk), .start_test(start_lanes), .done(done_2m5), .passed(pass_2m5)
    );

    // 额外专项测试: 低波特率 (1_000_000 bps -> 400us/帧) 遇上超高刷新触发 (5000Hz -> 200us/触发)
    // 验证绝不撕裂帧且 seq 连续递增
    reg        slow_rst_n;
    reg [31:0] slow_uptime;
    wire       slow_tx;
    uart_telemetry #(
        .CLK_FREQ_HZ    (50_000_000),
        .UART_BAUD      (1_000_000),
        .REFRESH_RATE_HZ(5000)
    ) dut_slow (
        .clk                  (clk),
        .rst_n                (slow_rst_n),
        .fsm_state            (2'd2),
        .motor_en             (1'b1),
        .calib_done           (1'b1),
        .soft_limit_err       (1'b0),
        .nn_ctrl_enable       (1'b1),
        .nn_active_bank       (1'b0),
        .nn_safety_trip       (1'b0),
        .key_sw_raw           (4'hF),
        .uptime_ms            (slow_uptime),
        .raw_adc              (12'd3196),
        .zero_eff             (12'd3196),
        .theta_err_q16        (32'sd0),
        .dtheta_q16           (32'sd0),
        .pulse_count          (32'sd0),
        .dalpha_q16           (32'sd0),
        .target_alpha_q16     (32'sd0),
        .pwm_duty             (16'sd0),
        .nn_loader_rx_packets (8'd0),
        .nn_loader_chk_errors (8'd0),
        .zero_epoch_lo        (8'd0),
        .query_state_trigger  (1'b0),
        .uart_tx              (slow_tx)
    );

    always @(posedge clk) begin
        if (!slow_rst_n) slow_uptime <= 32'd0;
        else slow_uptime <= slow_uptime + 32'd1;
    end

    integer slow_err;
    reg [7:0] sb [0:39];
    reg [7:0] exp_seq;
    reg [15:0] scrc;
    integer s_idx, s_f, s_bit;

    task slow_recv_byte;
        output [7:0] b;
        integer i;
        begin
            @(negedge slow_tx);
            #1500;
            for (i = 0; i < 8; i = i + 1) begin
                b[i] = slow_tx;
                #1000;
            end
        end
    endtask

    initial begin
        $display("================================================================");
        $display("  High-Speed Binary UART (1M / 2M / 2.5M bps) Verification");
        $display("================================================================");
        start_lanes = 1'b0;
        slow_rst_n  = 1'b0;
        slow_err    = 0;
        #100;
        start_lanes = 1'b1;
        slow_rst_n  = 1'b1;

        // 接收 4 帧并校验在并发触发期间完全不撕裂且 CRC 通过
        for (s_f = 0; s_f < 4; s_f = s_f + 1) begin
            sb[0] = 0; sb[1] = 0;
            while (sb[0] !== 8'h5A || sb[1] !== 8'hA5) begin
                sb[0] = sb[1];
                slow_recv_byte(sb[1]);
            end
            for (s_idx = 2; s_idx < 40; s_idx = s_idx + 1)
                slow_recv_byte(sb[s_idx]);
            scrc = 16'hFFFF;
            for (s_idx = 2; s_idx <= 37; s_idx = s_idx + 1) begin
                for (s_bit = 7; s_bit >= 0; s_bit = s_bit - 1)
                    scrc = {scrc[14:0], 1'b0} ^ ((scrc[15] ^ sb[s_idx][s_bit]) ? 16'h1021 : 16'd0);
            end
            if (scrc !== {sb[38], sb[39]}) begin
                $display("  [FAIL slow-baud] Frame %0d CRC mismatch!", s_f);
                slow_err = slow_err + 1;
            end
            if (s_f > 0 && sb[3] !== exp_seq) begin
                $display("  [FAIL slow-baud] Frame %0d seq=%0d expected=%0d!", s_f, sb[3], exp_seq);
                slow_err = slow_err + 1;
            end
            exp_seq = sb[3] + 8'd1;
        end

        wait (done_1m && done_2m && done_2m5);
        #100;

        $display("================================================================");
        if (pass_1m && pass_2m && pass_2m5 && slow_err == 0) begin
            $display("  ALL PASS: 1M / 2M / 2.5M bps + Non-Tearing Stress Verified!");
        end else begin
            $display("  FAIL: pass_1m=%0b pass_2m=%0b pass_2m5=%0b slow_err=%0d",
                     pass_1m, pass_2m, pass_2m5, slow_err);
            $fatal(1, "UART verification failed!");
        end
        $display("================================================================");
        $finish;
    end

    initial begin
        #50000000;
        $fatal(1, "Global simulation timeout!");
    end

endmodule
`endif
