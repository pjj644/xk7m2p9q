// =============================================================================
// 模块名称: uart_weight_loader
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 神经网络定点权重在线串口热更新与 Ping-Pong 双缓冲切换协议引擎
// 协议规范:
//   同步字: 0xEA 0xAE (避开所有 ASCII 命令与 0xAA 0x55 轨迹控制帧)
//   CMD = 0x10 (CMD_WRITE_CHUNK):
//     [0..1] 0xEA 0xAE (同步字)
//     [2]    0x10
//     [3]    bank_id (0: Bank0, 1: Bank1)
//     [4]    layer_id (0:FC1_W, 1:FC1_B, 2:FC2_W, 3:FC2_B, 4:FC3_W, 5:FC3_B)
//     [5..6] start_addr (uint16 big-endian)
//     [7]    word_cnt (uint8, 1..32)
//     [8..8+2*word_cnt-1] 16-bit 有符号大端整数定点权重 (Q8.8)
//     [last] checksum = (0x10 + byte3 + ... + byte_last_data) & 0xFF
//   CMD = 0x11 (CMD_SWITCH_BANK):
//     [0..1] 0xEA 0xAE
//     [2]    0x11
//     [3]    target_bank (0: Bank0, 1: Bank1, 2: Toggle)
//     [4]    checksum = (0x11 + target_bank) & 0xFF
//   CMD = 0x12 (CMD_NN_FORCE_EN):
//     [0..1] 0xEA 0xAE
//     [2]    0x12
//     [3]    force_en (0: LQR 托底, 1: 神经网络 NN)
//     [4]    checksum = (0x12 + force_en) & 0xFF
// =============================================================================

`timescale 1ns / 1ps

module uart_weight_loader #(
    parameter integer CLK_FREQ_HZ = 50_000_000
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   rx_byte_valid,
    input  wire [7:0]             rx_byte,

    // mlp_controller 权重写入端口
    output reg                    weight_wr_en,
    output reg  [2:0]             weight_wr_layer,
    output reg                    weight_wr_bank,
    output reg  [12:0]            weight_wr_addr,
    output reg  signed [15:0]     weight_wr_data,

    // Ping-Pong 切换控制
    output reg                    cmd_switch_bank,
    output reg                    cmd_target_bank,
    input  wire                   cur_active_bank,

    // 控制核强切接口
    output reg                    cmd_nn_force_en_pulse,
    output reg                    cmd_nn_force_en_val,

    // 统计与调试信号
    output reg  [15:0]            packets_received,
    output reg  [15:0]            checksum_errors
);

    // 状态定义
    localparam [2:0] ST_IDLE   = 3'd0,
                     ST_SYNC2  = 3'd1,
                     ST_CMD    = 3'd2,
                     ST_HEADER = 3'd3,
                     ST_DATA   = 3'd4,
                     ST_CHK    = 3'd5,
                     ST_COMMIT = 3'd6;

    reg [2:0]  state;
    reg [7:0]  cmd_reg;
    reg [7:0]  chk_calc;
    reg [23:0] timeout_cnt;

    // 50ms 帧间空闲超时复位保护 (每次收到有效字节均刷新计数器)
    localparam integer TIMEOUT_LIMIT = CLK_FREQ_HZ / 20;

    // 帧头解析寄存器
    reg        pkt_bank;
    reg [2:0]  pkt_layer;
    reg [12:0] pkt_start_addr;
    reg [5:0]  pkt_word_cnt;       // 0..32 words
    reg [2:0]  hdr_idx;

    // 数据缓存区 (支持最多 32 个 16 位字 = 64 字节)
    reg signed [15:0] chunk_words [0:31];
    reg [5:0]         byte_in_chunk;
    reg [7:0]         high_byte_hold;

    // 提交写入计数器
    reg [5:0]  commit_idx;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state                 <= ST_IDLE;
            cmd_reg               <= 8'd0;
            chk_calc              <= 8'd0;
            timeout_cnt           <= 24'd0;
            pkt_bank              <= 1'b0;
            pkt_layer             <= 3'd0;
            pkt_start_addr        <= 13'd0;
            pkt_word_cnt          <= 6'd0;
            hdr_idx               <= 3'd0;
            byte_in_chunk         <= 6'd0;
            high_byte_hold        <= 8'd0;
            commit_idx            <= 6'd0;
            weight_wr_en          <= 1'b0;
            weight_wr_layer       <= 3'd0;
            weight_wr_bank        <= 1'b0;
            weight_wr_addr        <= 13'd0;
            weight_wr_data        <= 16'sd0;
            cmd_switch_bank       <= 1'b0;
            cmd_target_bank       <= 1'b0;
            cmd_nn_force_en_pulse <= 1'b0;
            cmd_nn_force_en_val   <= 1'b0;
            packets_received      <= 16'd0;
            checksum_errors       <= 16'd0;
        end else begin
            // 默认单拍信号清零
            cmd_switch_bank       <= 1'b0;
            cmd_nn_force_en_pulse <= 1'b0;
            weight_wr_en          <= 1'b0;

            // 字节到达时刷新超时计数器，避免高密度或分片传输中途误超时
            if (rx_byte_valid) begin
                timeout_cnt <= 24'd0;
            end else if (state != ST_IDLE && state != ST_COMMIT) begin
                if (timeout_cnt >= TIMEOUT_LIMIT) begin
                    state       <= ST_IDLE;
                    timeout_cnt <= 24'd0;
                end else begin
                    timeout_cnt <= timeout_cnt + 24'd1;
                end
            end else begin
                timeout_cnt <= 24'd0;
            end

            case (state)
                ST_IDLE: begin
                    if (rx_byte_valid && rx_byte == 8'hEA) begin
                        state    <= ST_SYNC2;
                        chk_calc <= 8'd0;
                    end
                end

                ST_SYNC2: begin
                    if (rx_byte_valid) begin
                        if (rx_byte == 8'hAE)
                            state <= ST_CMD;
                        else if (rx_byte != 8'hEA)
                            state <= ST_IDLE;
                    end
                end

                ST_CMD: begin
                    if (rx_byte_valid) begin
                        cmd_reg  <= rx_byte;
                        chk_calc <= rx_byte;
                        hdr_idx  <= 3'd0;
                        if (rx_byte == 8'h10 || rx_byte == 8'h11 || rx_byte == 8'h12)
                            state <= ST_HEADER;
                        else
                            state <= ST_IDLE;
                    end
                end

                ST_HEADER: begin
                    if (rx_byte_valid) begin
                        chk_calc <= chk_calc + rx_byte;
                        if (cmd_reg == 8'h10) begin
                            // CMD_WRITE_CHUNK 头部 5 字节: bank[0], layer[1], addr_hi[2], addr_lo[3], words[4]
                            case (hdr_idx)
                                3'd0: pkt_bank             <= rx_byte[0];
                                3'd1: pkt_layer            <= rx_byte[2:0];
                                3'd2: pkt_start_addr[12:8] <= rx_byte[4:0];
                                3'd3: pkt_start_addr[7:0]  <= rx_byte;
                                3'd4: begin
                                    byte_in_chunk <= 6'd0;
                                    if (rx_byte == 8'd0) begin
                                        pkt_word_cnt <= 6'd0;
                                        state        <= ST_CHK;
                                    end else begin
                                        pkt_word_cnt <= (rx_byte > 8'd32) ? 6'd32 : rx_byte[5:0];
                                        state        <= ST_DATA;
                                    end
                                end
                                default: ;
                            endcase
                            hdr_idx <= hdr_idx + 3'd1;
                        end else if (cmd_reg == 8'h11) begin
                            // CMD_SWITCH_BANK: 1 字节参数 (0, 1, 或 2=Toggle)
                            if (rx_byte == 8'd2)
                                cmd_target_bank <= ~cur_active_bank;
                            else
                                cmd_target_bank <= rx_byte[0];
                            state <= ST_CHK;
                        end else if (cmd_reg == 8'h12) begin
                            // CMD_NN_FORCE_EN: 1 字节参数 (0=LQR, 1=NN)
                            cmd_nn_force_en_val <= rx_byte[0];
                            state <= ST_CHK;
                        end
                    end
                end

                ST_DATA: begin
                    if (rx_byte_valid) begin
                        chk_calc <= chk_calc + rx_byte;
                        if (byte_in_chunk[0] == 1'b0) begin
                            high_byte_hold <= rx_byte;
                        end else begin
                            chunk_words[byte_in_chunk[5:1]] <= {high_byte_hold, rx_byte};
                        end
                        byte_in_chunk <= byte_in_chunk + 6'd1;

                        if (byte_in_chunk + 6'd1 >= {pkt_word_cnt, 1'b0}) begin
                            state <= ST_CHK;
                        end
                    end
                end

                ST_CHK: begin
                    if (rx_byte_valid) begin
                        if (rx_byte == chk_calc) begin
                            packets_received <= packets_received + 16'd1;
                            if (cmd_reg == 8'h10) begin
                                if (pkt_word_cnt != 6'd0) begin
                                    commit_idx <= 6'd0;
                                    state      <= ST_COMMIT;
                                end else begin
                                    state      <= ST_IDLE;
                                end
                            end else if (cmd_reg == 8'h11) begin
                                cmd_switch_bank <= 1'b1;
                                state           <= ST_IDLE;
                            end else if (cmd_reg == 8'h12) begin
                                cmd_nn_force_en_pulse <= 1'b1;
                                state                 <= ST_IDLE;
                            end else begin
                                state <= ST_IDLE;
                            end
                        end else begin
                            checksum_errors <= checksum_errors + 16'd1;
                            state           <= ST_IDLE;
                        end
                    end
                end

                ST_COMMIT: begin
                    // 整包校验绝对通过后，才连续极速提交入双口 BSRAM
                    weight_wr_en    <= 1'b1;
                    weight_wr_layer <= pkt_layer;
                    weight_wr_bank  <= pkt_bank;
                    weight_wr_addr  <= pkt_start_addr + {7'd0, commit_idx};
                    weight_wr_data  <= chunk_words[commit_idx[4:0]];

                    if (commit_idx + 6'd1 >= pkt_word_cnt) begin
                        commit_idx <= 6'd0;
                        state      <= ST_IDLE;
                    end else begin
                        commit_idx <= commit_idx + 6'd1;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
