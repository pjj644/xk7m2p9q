// =============================================================================
// 模块名称: uart_telemetry
// 功能描述: 高速定长 40 字节纯二进制串口遥测发送器 (默认 3,000,000 bps, 1000Hz)
// 帧格式 (40 字节 Big-Endian, CRC16/CCITT-FALSE over bytes [2..37]):
//   [0]      0x5A (Sync 1)
//   [1]      0xA5 (Sync 2)
//   [2]      {nn_ctrl_enable, nn_active_bank, nn_safety_trip, calib_done, soft_limit_err, motor_en, fsm_state[1:0]}
//   [3]      seq (uint8 rolling packet counter, +1 per packet)
//   [4..7]   uptime_ms (uint32 BE)
//   [8..11]  theta_err_q16 (int32 BE)
//   [12..15] dtheta_q16 (int32 BE)
//   [16..19] pulse_count (int32 BE, 1040-CPR encoder counts)
//   [20..23] dalpha_q16 (int32 BE)
//   [24..27] target_alpha_q16 (int32 BE, historical control scale)
//   [28..29] pwm_duty (int16 BE)
//   [30..31] {4'd0, raw_adc} (uint16 BE)
//   [32..33] {4'd0, zero_eff} (uint16 BE)
//   [34]     nn_loader_rx_packets (uint8)
//   [35]     nn_loader_chk_errors (uint8)
//   [36]     {4'd0, key_sw_raw} (uint8)
//   [37]     zero_epoch_lo (uint8)
//   [38..39] crc16 (uint16 BE, CRC16/CCITT-FALSE: init 0xFFFF, poly 0x1021)
// =============================================================================

`timescale 1ns / 1ps

module uart_telemetry #(
    parameter integer CLK_FREQ_HZ     = 50_000_000,
    parameter integer UART_BAUD       = 3_000_000,
    parameter integer REFRESH_RATE_HZ = 1000
)(
    input  wire                   clk,
    input  wire                   rst_n,

    input  wire [1:0]             fsm_state,
    input  wire                   motor_en,
    input  wire                   calib_done,
    input  wire                   soft_limit_err,
    input  wire                   nn_ctrl_enable,
    input  wire                   nn_active_bank,
    input  wire                   nn_safety_trip,
    input  wire [3:0]             key_sw_raw,

    input  wire [31:0]            uptime_ms,
    input  wire [11:0]            raw_adc,
    input  wire [11:0]            zero_eff,
    input  wire signed [31:0]     theta_err_q16,
    input  wire signed [31:0]     dtheta_q16,
    input  wire signed [31:0]     pulse_count,
    input  wire signed [31:0]     dalpha_q16,
    input  wire signed [31:0]     target_alpha_q16,
    input  wire signed [15:0]     pwm_duty,

    input  wire [7:0]             nn_loader_rx_packets,
    input  wire [7:0]             nn_loader_chk_errors,
    input  wire [7:0]             zero_epoch_lo,
    input  wire                   query_state_trigger,

    output reg                    uart_tx
);

    // -------------------------------------------------------------------------
    // 1. 定时发送节拍发生器
    // -------------------------------------------------------------------------
    localparam integer TIMER_LIMIT = (REFRESH_RATE_HZ > 0) ? (CLK_FREQ_HZ / REFRESH_RATE_HZ) : CLK_FREQ_HZ;
    localparam integer BAUD_DIV    = (CLK_FREQ_HZ + (UART_BAUD / 2)) / UART_BAUD;

    reg [25:0] tick_cnt;
    reg        send_trigger;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tick_cnt     <= 26'd0;
            send_trigger <= 1'b0;
        end else if (tick_cnt >= TIMER_LIMIT - 1) begin
            tick_cnt     <= 26'd0;
            send_trigger <= 1'b1;
        end else begin
            tick_cnt     <= tick_cnt + 26'd1;
            send_trigger <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 2. 原子快照锁存、字节流化 CRC16/CCITT-FALSE 计算与 8-N-1 串行发送
    // -------------------------------------------------------------------------
    localparam [0:0] ST_IDLE = 1'b0;
    localparam [0:0] ST_SEND = 1'b1;

    reg         state;
    reg         tx_busy;
    reg         telemetry_pending;
    reg         query_pending;

    reg [287:0] shadow_shift; // 36 字节有效载荷 (bytes [2..37]) 原子锁存移位寄存器
    reg [7:0]   seq;
    reg [5:0]   byte_idx;

    // 逐字节串行 CRC16 引擎 (在发送单字节的 >=160 拍期间完成 8 拍计算，几乎零组合深度)
    reg [15:0]  crc16;
    reg [7:0]   crc_byte_reg;
    reg [3:0]   crc_bit_cnt;

    // UART TX 移位引擎
    reg [15:0]  baud_cnt;
    reg [3:0]   bit_idx;
    reg [8:0]   tx_shift; // {stop_bit(1), data[7:0]}
    reg         byte_sending;

    wire [7:0] cur_payload_byte = shadow_shift[287:280];
    reg  [7:0] next_tx_byte;

    always @(*) begin
        case (byte_idx)
            6'd0:    next_tx_byte = 8'h5A;
            6'd1:    next_tx_byte = 8'hA5;
            6'd38:   next_tx_byte = crc16[15:8];
            6'd39:   next_tx_byte = crc16[7:0];
            default: next_tx_byte = cur_payload_byte;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            tx_busy           <= 1'b0;
            telemetry_pending <= 1'b0;
            query_pending     <= 1'b0;
            shadow_shift      <= 288'd0;
            seq               <= 8'd0;
            byte_idx          <= 6'd0;
            crc16             <= 16'hFFFF;
            crc_byte_reg      <= 8'd0;
            crc_bit_cnt       <= 4'd0;
            baud_cnt          <= 16'd0;
            bit_idx           <= 4'd0;
            tx_shift          <= 9'h1FF;
            byte_sending      <= 1'b0;
            uart_tx           <= 1'b1;
        end else begin
            // 在发送帧期间到达的触发请求先暂存，待当前整帧发送完毕再执行下一帧
            if (send_trigger)
                telemetry_pending <= 1'b1;
            if (query_state_trigger)
                query_pending <= 1'b1;

            // 后台 8 拍 CRC16/CCITT-FALSE 计算
            if (crc_bit_cnt != 4'd0) begin
                crc16        <= {crc16[14:0], 1'b0} ^ ((crc16[15] ^ crc_byte_reg[7]) ? 16'h1021 : 16'd0);
                crc_byte_reg <= {crc_byte_reg[6:0], 1'b0};
                crc_bit_cnt  <= crc_bit_cnt - 4'd1;
            end

            // UART 单字节发送引擎 (完整保持起始位、8数据位与完整停止位)
            if (byte_sending) begin
                if (baud_cnt >= BAUD_DIV - 1) begin
                    baud_cnt <= 16'd0;
                    if (bit_idx == 4'd0) begin
                        byte_sending <= 1'b0;
                    end else begin
                        uart_tx  <= tx_shift[0];
                        tx_shift <= {1'b1, tx_shift[8:1]};
                        bit_idx  <= bit_idx - 4'd1;
                    end
                end else begin
                    baud_cnt <= baud_cnt + 16'd1;
                end
            end else begin
                uart_tx <= 1'b1;
            end

            case (state)
                ST_IDLE: begin
                    if (!tx_busy && !byte_sending &&
                        (query_pending || query_state_trigger || telemetry_pending || send_trigger)) begin
                        query_pending     <= 1'b0;
                        telemetry_pending <= 1'b0;
                        // 原子锁存全部 36 字节载荷
                        shadow_shift <= {
                            {nn_ctrl_enable, nn_active_bank, nn_safety_trip, calib_done, soft_limit_err, motor_en, fsm_state},
                            seq,
                            uptime_ms,
                            theta_err_q16,
                            dtheta_q16,
                            pulse_count,
                            dalpha_q16,
                            target_alpha_q16,
                            pwm_duty,
                            {4'd0, raw_adc},
                            {4'd0, zero_eff},
                            nn_loader_rx_packets,
                            nn_loader_chk_errors,
                            {4'd0, key_sw_raw},
                            zero_epoch_lo
                        };
                        seq         <= seq + 8'd1;
                        crc16       <= 16'hFFFF;
                        crc_bit_cnt <= 4'd0;
                        byte_idx    <= 6'd0;
                        tx_busy     <= 1'b1;
                        state       <= ST_SEND;
                    end
                end

                ST_SEND: begin
                    if (!byte_sending) begin
                        if (byte_idx < 6'd40) begin
                            uart_tx      <= 1'b0; // 驱动起始位
                            tx_shift     <= {1'b1, next_tx_byte};
                            bit_idx      <= 4'd9;
                            baud_cnt     <= 16'd0;
                            byte_sending <= 1'b1;
                            byte_idx     <= byte_idx + 6'd1;

                            if (byte_idx >= 6'd2 && byte_idx <= 6'd37) begin
                                crc_byte_reg <= cur_payload_byte;
                                crc_bit_cnt  <= 4'd8;
                                shadow_shift <= {shadow_shift[279:0], 8'd0};
                            end
                        end else begin
                            tx_busy <= 1'b0;
                            state   <= ST_IDLE;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
