// =============================================================================
// 模块名称: uart_cmd_rx
// 功能描述: 高速调试串口指令与目标控制接收器 (默认 2,000,000 bps, 8-N-1)
//           支持:
//           1. 单字符即时控制 ('S'/'1': 启动, 'E'/'X'/'Q'/'0': 急停, 'Z': 归零,
//              'C': 标定, 'R': 复位, 'N': NN/LQR切换, 'V'/'P'/'?': 即时遥测,
//              '+'/'-'/']'/'[': 零位微调)
//           2. 二进制目标控制帧 (Sync: 0xAA 0x55):
//              - CMD=0x02 (6B):  0xAA 0x55 0x02 <zero12:u16 BE> <chk>
//              - CMD=0x04 (12B): 0xAA 0x55 0x04 <target_q16:i32 BE> <dur:u16> <mode:u8> <flags:u8> <chk>
//              - CMD=0x09 (8B):  0xAA 0x55 0x09 <target_q16:i32 BE> <chk>
//           3. NN 权重热更新帧隔离 (Sync: 0xEA 0xAE, CMD=0x10/0x11/0x12):
//              跳过载荷字节防止触发误动作, 同时通过 rx_byte_mon/rx_byte_valid_mon 镜像输出
// =============================================================================

`timescale 1ns / 1ps

module uart_cmd_rx #(
    parameter integer CLK_FREQ_HZ     = 50_000_000,
    parameter integer UART_BAUD       = 2_000_000,
    parameter [11:0]  DEF_ZERO_OFFSET = 12'd3196
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   uart_rx,

    output reg                    cmd_sw1_pulse,           // 'S'/'s'
    output reg                    cmd_sw2_pulse,           // 'Z'/'z': arm encoder zero
    output reg                    cmd_sw3_pulse,           // 'C'/'c': vertical zero calib
    output reg                    cmd_reset_pulse,         // 'R'/'r': reset zero & target=0
    output reg                    cmd_motor_start_pulse,   // 'S'/'s'/'1'
    output reg                    cmd_motor_stop_pulse,    // 'E'/'e'/'X'/'x'/'Q'/'q'/'0'
    output reg                    cmd_nn_toggle_pulse,     // 'N'/'n': toggle NN / contrast LQR
    output reg                    cmd_query_state_pulse,   // 'V'/'v'/'P'/'p'/'?': trigger immediate telemetry

    output reg  signed [31:0]     param_target_alpha_q16,  // Mode 2 target (historical control scale Q12.16)
    output reg                    cmd_traj_target_pulse,   // 1-cycle pulse on valid target frame

    output reg  [11:0]            param_zero_offset_12,
    output reg                    param_zero_updated_pulse,
    input  wire [11:0]            hw_calib_zero_in,
    input  wire                   hw_calib_pulse_in,

    output wire [7:0]             rx_byte_mon,
    output wire                   rx_byte_valid_mon
);

    // -------------------------------------------------------------------------
    // 1. 物理引脚双级同步器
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
    // 2. UART 8-N-1 高速接收状态机
    //    采用四舍五入分频在 50MHz 下兼容 1M/2M/2.5M/3M/3.125M 等高速波特率
    // -------------------------------------------------------------------------
    localparam integer BIT_CNT_MAX  = (CLK_FREQ_HZ + (UART_BAUD / 2)) / UART_BAUD;
    localparam integer HALF_BIT_CNT = BIT_CNT_MAX / 2;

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

    assign rx_byte_mon       = rx_byte;
    assign rx_byte_valid_mon = rx_byte_valid;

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
                    if (rx_bit == 1'b0)
                        rx_state <= RX_START;
                end

                RX_START: begin
                    if (baud_cnt >= HALF_BIT_CNT - 1) begin
                        baud_cnt <= 16'd0;
                        if (rx_bit == 1'b0)
                            rx_state <= RX_DATA;
                        else
                            rx_state <= RX_IDLE;
                    end else begin
                        baud_cnt <= baud_cnt + 16'd1;
                    end
                end

                RX_DATA: begin
                    if (baud_cnt >= BIT_CNT_MAX - 1) begin
                        baud_cnt          <= 16'd0;
                        rx_shift[bit_idx] <= rx_bit;
                        if (bit_idx == 3'd7) begin
                            bit_idx  <= 3'd0;
                            rx_state <= RX_STOP;
                        end else begin
                            bit_idx <= bit_idx + 3'd1;
                        end
                    end else begin
                        baud_cnt <= baud_cnt + 16'd1;
                    end
                end

                RX_STOP: begin
                    if (baud_cnt >= BIT_CNT_MAX - 1) begin
                        baud_cnt <= 16'd0;
                        if (rx_bit == 1'b1) begin
                            rx_byte       <= rx_shift;
                            rx_byte_valid <= 1'b1;
                        end
                        rx_state <= RX_IDLE;
                    end else begin
                        baud_cnt <= baud_cnt + 16'd1;
                    end
                end

                default: rx_state <= RX_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 3. 指令与二进制帧解析状态机 (带 50ms 帧超时保护)
    // -------------------------------------------------------------------------
    localparam [2:0] PKT_IDLE     = 3'd0;
    localparam [2:0] PKT_SYNC2    = 3'd1;
    localparam [2:0] PKT_CMD      = 3'd2;
    localparam [2:0] PKT_DATA     = 3'd3;
    localparam [2:0] PKT_CHK      = 3'd4;
    localparam [2:0] PKT_NN_SYNC2 = 3'd5;
    localparam [2:0] PKT_NN_CMD   = 3'd6;
    localparam [2:0] PKT_NN_SKIP  = 3'd7;

    localparam integer TIMEOUT_LIMIT = CLK_FREQ_HZ / 20; // 50ms

    reg [2:0]  pkt_state;
    reg [7:0]  pkt_cmd;
    reg [3:0]  byte_idx;
    reg [7:0]  chk_sum;
    reg        nn_skip_hdr;
    reg [2:0]  nn_hdr_idx;
    reg [7:0]  nn_skip_rem;
    reg [7:0]  pkt_buf [0:7];
    reg [23:0] timeout_cnt;

    wire [5:0] nn_word_cnt_clamped = (rx_byte > 8'd32) ? 6'd32 : rx_byte[5:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cmd_sw1_pulse            <= 1'b0;
            cmd_sw2_pulse            <= 1'b0;
            cmd_sw3_pulse            <= 1'b0;
            cmd_reset_pulse          <= 1'b0;
            cmd_motor_start_pulse    <= 1'b0;
            cmd_motor_stop_pulse     <= 1'b0;
            cmd_nn_toggle_pulse      <= 1'b0;
            cmd_query_state_pulse    <= 1'b0;
            param_target_alpha_q16   <= 32'sd0;
            cmd_traj_target_pulse    <= 1'b0;
            param_zero_offset_12     <= DEF_ZERO_OFFSET;
            param_zero_updated_pulse <= 1'b0;
            pkt_state                <= PKT_IDLE;
            pkt_cmd                  <= 8'd0;
            byte_idx                 <= 4'd0;
            chk_sum                  <= 8'd0;
            nn_skip_hdr              <= 1'b0;
            nn_hdr_idx               <= 3'd0;
            nn_skip_rem              <= 8'd0;
            timeout_cnt              <= 24'd0;
        end else begin
            // 单拍脉冲默认清零
            cmd_sw1_pulse            <= 1'b0;
            cmd_sw2_pulse            <= 1'b0;
            cmd_sw3_pulse            <= 1'b0;
            cmd_reset_pulse          <= 1'b0;
            cmd_motor_start_pulse    <= 1'b0;
            cmd_motor_stop_pulse     <= 1'b0;
            cmd_nn_toggle_pulse      <= 1'b0;
            cmd_query_state_pulse    <= 1'b0;
            cmd_traj_target_pulse    <= 1'b0;
            param_zero_updated_pulse <= 1'b0;

            // 硬件按键/自动标定同步零位
            if (hw_calib_pulse_in) begin
                param_zero_offset_12 <= hw_calib_zero_in;
            end

            // 帧超时保护
            if (pkt_state != PKT_IDLE) begin
                if (timeout_cnt >= TIMEOUT_LIMIT) begin
                    pkt_state   <= PKT_IDLE;
                    timeout_cnt <= 24'd0;
                end else begin
                    timeout_cnt <= timeout_cnt + 24'd1;
                end
            end else begin
                timeout_cnt <= 24'd0;
            end

            if (rx_byte_valid) begin
                timeout_cnt <= 24'd0;
                case (pkt_state)
                    PKT_IDLE: begin
                        if (rx_byte == 8'h53 || rx_byte == 8'h73) begin          // 'S'/'s'
                            cmd_sw1_pulse         <= 1'b1;
                            cmd_motor_start_pulse <= 1'b1;
                        end else if (rx_byte == 8'h31) begin                     // '1'
                            cmd_motor_start_pulse <= 1'b1;
                        end else if (rx_byte == 8'h45 || rx_byte == 8'h65 ||    // 'E'/'e'
                                   rx_byte == 8'h58 || rx_byte == 8'h78 ||    // 'X'/'x'
                                   rx_byte == 8'h51 || rx_byte == 8'h71 ||    // 'Q'/'q'
                                   rx_byte == 8'h30) begin                    // '0'
                            cmd_motor_stop_pulse <= 1'b1;
                        end else if (rx_byte == 8'h5A || rx_byte == 8'h7A) begin // 'Z'/'z'
                            cmd_sw2_pulse <= 1'b1;
                        end else if (rx_byte == 8'h43 || rx_byte == 8'h63) begin // 'C'/'c'
                            cmd_sw3_pulse <= 1'b1;
                        end else if (rx_byte == 8'h4E || rx_byte == 8'h6E) begin // 'N'/'n'
                            cmd_nn_toggle_pulse <= 1'b1;
                        end else if (rx_byte == 8'h56 || rx_byte == 8'h76 ||    // 'V'/'v'
                                   rx_byte == 8'h50 || rx_byte == 8'h70 ||    // 'P'/'p'
                                   rx_byte == 8'h3F) begin                    // '?'
                            cmd_query_state_pulse <= 1'b1;
                        end else if (rx_byte == 8'h2B) begin                     // '+'
                            param_zero_offset_12     <= param_zero_offset_12 + 12'd1;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h2D) begin                     // '-'
                            param_zero_offset_12     <= param_zero_offset_12 - 12'd1;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h5D) begin                     // ']'
                            param_zero_offset_12     <= param_zero_offset_12 + 12'd5;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h5B) begin                     // '['
                            param_zero_offset_12     <= param_zero_offset_12 - 12'd5;
                            param_zero_updated_pulse <= 1'b1;
                        end else if (rx_byte == 8'h52 || rx_byte == 8'h72) begin // 'R'/'r'
                            param_target_alpha_q16   <= 32'sd0;
                            param_zero_offset_12     <= DEF_ZERO_OFFSET;
                            param_zero_updated_pulse <= 1'b1;
                            cmd_reset_pulse          <= 1'b1;
                        end else if (rx_byte == 8'hAA) begin
                            pkt_state <= PKT_SYNC2;
                        end else if (rx_byte == 8'hEA) begin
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
                            nn_skip_hdr <= 1'b1;
                            nn_hdr_idx  <= 3'd0;
                            nn_skip_rem <= 8'd0;
                            pkt_state   <= PKT_NN_SKIP;
                        end else if (rx_byte == 8'h11 || rx_byte == 8'h12) begin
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
                        if (rx_byte == 8'h02 || rx_byte == 8'h04 || rx_byte == 8'h09) begin
                            pkt_cmd   <= rx_byte;
                            byte_idx  <= 4'd0;
                            chk_sum   <= rx_byte;
                            pkt_state <= PKT_DATA;
                        end else begin
                            pkt_state <= PKT_IDLE;
                        end
                    end

                    PKT_DATA: begin
                        pkt_buf[byte_idx[2:0]] <= rx_byte;
                        chk_sum                <= chk_sum + rx_byte;
                        if (pkt_cmd == 8'h02 && byte_idx == 4'd1) begin
                            pkt_state <= PKT_CHK;
                        end else if (pkt_cmd == 8'h09 && byte_idx == 4'd3) begin
                            pkt_state <= PKT_CHK;
                        end else if (pkt_cmd == 8'h04 && byte_idx == 4'd7) begin
                            pkt_state <= PKT_CHK;
                        end else begin
                            byte_idx <= byte_idx + 4'd1;
                        end
                    end

                    PKT_CHK: begin
                        if (rx_byte == chk_sum) begin
                            if (pkt_cmd == 8'h02) begin
                                param_zero_offset_12     <= {pkt_buf[0][3:0], pkt_buf[1]};
                                param_zero_updated_pulse <= 1'b1;
                            end else if (pkt_cmd == 8'h04 || pkt_cmd == 8'h09) begin
                                param_target_alpha_q16 <= {pkt_buf[0], pkt_buf[1], pkt_buf[2], pkt_buf[3]};
                                cmd_traj_target_pulse  <= 1'b1;
                            end
                        end
                        pkt_state <= PKT_IDLE;
                    end

                    default: pkt_state <= PKT_IDLE;
                endcase
            end
        end
    end

endmodule
