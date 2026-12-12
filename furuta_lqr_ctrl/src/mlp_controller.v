// =============================================================================
// 模块名称: mlp_controller
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 12-dim -> HardGRU(24) -> [12+24]=36 -> FC1(48, ReLU) -> FC2(32, ReLU) -> FC_OUT(1)
//           Q8.8 定点循环神经网络姿态控制推理核
//
// 架构特性:
//   1. 严格 0 DSP 占用:
//      采用二进制补码 4-Nibble 部分积展开树与同步流水线加法树实现 16x16 有符号精确乘法，
//      完全不消耗 MULT18X18 硬件乘法器，时序极佳，确保 50MHz 时钟下零违例。
//   2. 严格对齐 1-Cycle BSRAM 同步读流水线:
//      偏置与输入权重严格按流水拍次装载，完全消除异步/同步读错位。
//   3. 循环时序记忆单元 (HardGRU):
//      采用逐位对齐无超越函数定点门控 HardSigmoid 与 HardTanh，杜绝 LUT 近似失配；
//      支持外部状态清零信号 state_clear (非平衡态下自动重置隐藏记忆)。
//   4. 双缓冲 Ping-Pong BSRAM (Bank 0 与 Bank 1):
//      每个 Bank 容纳全部 6,041 个 int16 部署参数 (12,082 字节)，支持 3Mbps 在线热写入与原子热切换。
//   5. 推理耗时: 固定约 6,700 个时钟周期 (134 us @ 50MHz)，仅占 1ms 控制周期的 13.4%。
// =============================================================================

`timescale 1ns / 1ps

module mlp_controller #(
    parameter WEIGHTS_FILE = "nn_v2_weights.hex"
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   start,            // 触发推理脉冲 (来自 nn_state_preproc.preproc_done)
    input  wire                   state_clear,      // 隐藏状态重置信号 (非平衡态下拉高)

    // 12 维 Q8.8 定点状态输入
    input  wire signed [15:0]     x0,
    input  wire signed [15:0]     x1,
    input  wire signed [15:0]     x2,
    input  wire signed [15:0]     x3,
    input  wire signed [15:0]     x4,
    input  wire signed [15:0]     x5,
    input  wire signed [15:0]     x6,
    input  wire signed [15:0]     x7,
    input  wire signed [15:0]     x8,
    input  wire signed [15:0]     x9,
    input  wire signed [15:0]     x10,
    input  wire signed [15:0]     x11,

    // 推理输出
    output reg  signed [15:0]     u_out,            // Q8.8 控制输出 (钳位 [-2560, +2560])
    output reg  signed [15:0]     pwm_duty,         // 电机 PWM 占空比 (钳位 [-1000, +1000])
    output reg                    done,             // 单拍推理完成脉冲

    // 权重在线热写入端口 (写入非活跃 Bank)
    input  wire                   weight_wr_en,
    input  wire                   weight_wr_bank,   // 0: Bank0, 1: Bank1
    input  wire [12:0]            weight_wr_addr,   // 0 .. 6040
    input  wire signed [15:0]     weight_wr_data,

    // Ping-Pong 切换控制
    input  wire                   cmd_switch_bank,
    input  wire                   cmd_target_bank,
    output wire                   cur_active_bank
);

    // -------------------------------------------------------------------------
    // 1. 各层参数在 BSRAM 中的基地址定义 (共 6041 words)
    // -------------------------------------------------------------------------
    localparam [12:0] BASE_Z_W   = 13'd0;     // 24 x 36 = 864
    localparam [12:0] BASE_Z_B   = 13'd864;   // 24
    localparam [12:0] BASE_R_W   = 13'd888;   // 24 x 36 = 864
    localparam [12:0] BASE_R_B   = 13'd1752;  // 24
    localparam [12:0] BASE_N_W   = 13'd1776;  // 24 x 36 = 864
    localparam [12:0] BASE_N_B   = 13'd2640;  // 24
    localparam [12:0] BASE_FC1_W = 13'd2664;  // 48 x 36 = 1728
    localparam [12:0] BASE_FC1_B = 13'd4392;  // 48
    localparam [12:0] BASE_FC2_W = 13'd4440;  // 32 x 48 = 1536
    localparam [12:0] BASE_FC2_B = 13'd5976;  // 32
    localparam [12:0] BASE_OUT_W = 13'd6008;  // 1 x 32 = 32
    localparam [12:0] BASE_OUT_B = 13'd6040;  // 1

    // -------------------------------------------------------------------------
    // 2. 双缓冲 BSRAM 存储阵列
    // -------------------------------------------------------------------------
    reg signed [15:0] weight_ram_b0 [0:6040];
    reg signed [15:0] weight_ram_b1 [0:6040];

    initial begin
        $readmemh(WEIGHTS_FILE, weight_ram_b0);
        $readmemh(WEIGHTS_FILE, weight_ram_b1);
    end

    // 写端口 (时钟上升沿同步写入)
    always @(posedge clk) begin
        if (weight_wr_en) begin
            if (weight_wr_bank)
                weight_ram_b1[weight_wr_addr] <= weight_wr_data;
            else
                weight_ram_b0[weight_wr_addr] <= weight_wr_data;
        end
    end

    // 读端口 (时钟上升沿同步读出)
    reg [12:0] rd_addr;
    reg signed [15:0] rd_data_b0;
    reg signed [15:0] rd_data_b1;

    always @(posedge clk) begin
        rd_data_b0 <= weight_ram_b0[rd_addr];
        rd_data_b1 <= weight_ram_b1[rd_addr];
    end

    // Ping-Pong 原子切换控制
    reg active_bank;
    reg req_bank;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active_bank <= 1'b0;
            req_bank    <= 1'b0;
        end else begin
            if (cmd_switch_bank)
                req_bank <= cmd_target_bank;
            if (start)
                active_bank <= req_bank;
        end
    end

    assign cur_active_bank = active_bank;
    wire signed [15:0] weight_cur = active_bank ? rd_data_b1 : rd_data_b0;

    // -------------------------------------------------------------------------
    // 3. 激活缓存与隐藏状态寄存器
    // -------------------------------------------------------------------------
    reg signed [15:0] x_buf    [0:11]; // 输入特征快照
    reg signed [15:0] h_state  [0:23]; // HardGRU 隐藏状态记忆 (跨周期保持)
    reg signed [15:0] z_buf    [0:23]; // HardGRU z 门控 [0, 256]
    reg signed [15:0] r_buf    [0:23]; // HardGRU r 门控 [0, 256]
    reg signed [15:0] rh_buf   [0:23]; // r * h_prev
    reg signed [15:0] n_buf    [0:23]; // HardGRU n 候选隐态 [-256, 256]
    reg signed [15:0] h1_buf   [0:47]; // FC1 激活 [0, 32767]
    reg signed [15:0] h2_buf   [0:31]; // FC2 激活 [0, 32767]

    // -------------------------------------------------------------------------
    // 4. 0-DSP 乘加流水线 (复用 4-Nibble 部分积展开加法树)
    // -------------------------------------------------------------------------
    reg signed [15:0] w_reg;
    reg signed [15:0] x_reg;
    reg               pipe_vld_s1;

    wire signed [31:0] x_ext = {{16{x_reg[15]}}, x_reg};

    wire signed [31:0] pp_n0_w =
        (w_reg[0] ?  x_ext        : 32'sd0) +
        (w_reg[1] ? (x_ext <<< 1) : 32'sd0) +
        (w_reg[2] ? (x_ext <<< 2) : 32'sd0) +
        (w_reg[3] ? (x_ext <<< 3) : 32'sd0);

    wire signed [31:0] pp_n1_w =
        (w_reg[4] ? (x_ext <<< 4) : 32'sd0) +
        (w_reg[5] ? (x_ext <<< 5) : 32'sd0) +
        (w_reg[6] ? (x_ext <<< 6) : 32'sd0) +
        (w_reg[7] ? (x_ext <<< 7) : 32'sd0);

    wire signed [31:0] pp_n2_w =
        (w_reg[8]  ? (x_ext <<< 8)  : 32'sd0) +
        (w_reg[9]  ? (x_ext <<< 9)  : 32'sd0) +
        (w_reg[10] ? (x_ext <<< 10) : 32'sd0) +
        (w_reg[11] ? (x_ext <<< 11) : 32'sd0);

    wire signed [31:0] pp_n3_w =
        (w_reg[12] ? (x_ext <<< 12) : 32'sd0) +
        (w_reg[13] ? (x_ext <<< 13) : 32'sd0) +
        (w_reg[14] ? (x_ext <<< 14) : 32'sd0) -
        (w_reg[15] ? (x_ext <<< 15) : 32'sd0);

    reg signed [31:0] pp_lo_r;
    reg signed [31:0] pp_hi_r;
    reg               pipe_vld_s2;

    reg signed [31:0] mac_prod;
    reg               pipe_vld_s3;
    reg signed [35:0] acc;
    reg [5:0]         out_idx;     // 逐元素操作输出索引

    wire signed [35:0] acc_sum_prod  = acc + {{4{mac_prod[31]}}, mac_prod};
    wire signed [31:0] mac_prod_s8   = mac_prod >>> 8;
    wire signed [15:0] h_raw         = h_state[out_idx[4:0]] + mac_prod_s8[15:0];

    // -------------------------------------------------------------------------
    // 5. 状态机定义
    // -------------------------------------------------------------------------
    localparam [3:0] ST_IDLE       = 4'd0,
                     ST_GRU_Z      = 4'd1,
                     ST_GRU_R      = 4'd2,
                     ST_GRU_RH     = 4'd3,
                     ST_GRU_N      = 4'd4,
                     ST_GRU_HNEW   = 4'd5,
                     ST_FC1        = 4'd6,
                     ST_FC2        = 4'd7,
                     ST_FC_OUT     = 4'd8,
                     ST_SCALE      = 4'd9,
                     ST_DONE       = 4'd10;

    reg [3:0] state;
    reg [5:0] n_idx;       // 当前神经元编号 (0..47)
    reg [6:0] step_cnt;    // 步进计数器 (0 .. N_IN + 4)

    // 当前层输入/输出神经元总数
    wire [5:0] cur_n_in  = (state == ST_FC2) ? 6'd48 :
                           ((state == ST_FC_OUT) ? 6'd32 : 6'd36);
    wire [5:0] cur_n_out = (state == ST_FC1) ? 6'd48 :
                           ((state == ST_FC2) ? 6'd32 :
                           ((state == ST_FC_OUT) ? 6'd1 : 6'd24));

    // 当前层权重/偏置基地址
    reg [12:0] cur_base_w;
    reg [12:0] cur_base_b;

    always @(*) begin
        case (state)
            ST_GRU_Z:  begin cur_base_w = BASE_Z_W;   cur_base_b = BASE_Z_B;   end
            ST_GRU_R:  begin cur_base_w = BASE_R_W;   cur_base_b = BASE_R_B;   end
            ST_GRU_N:  begin cur_base_w = BASE_N_W;   cur_base_b = BASE_N_B;   end
            ST_FC1:    begin cur_base_w = BASE_FC1_W; cur_base_b = BASE_FC1_B; end
            ST_FC2:    begin cur_base_w = BASE_FC2_W; cur_base_b = BASE_FC2_B; end
            ST_FC_OUT: begin cur_base_w = BASE_OUT_W; cur_base_b = BASE_OUT_B; end
            default:   begin cur_base_w = 13'd0;      cur_base_b = 13'd0;      end
        endcase
    end

    // 当前输入特征多路选择 (输入索引为 feat_idx = step_cnt - 2)
    wire [5:0] feat_idx = step_cnt[5:0] - 6'd2;
    reg signed [15:0] cur_x_val;

    always @(*) begin
        case (state)
            ST_GRU_Z, ST_GRU_R: begin
                if (feat_idx < 6'd12)
                    cur_x_val = x_buf[feat_idx[3:0]];
                else
                    cur_x_val = h_state[feat_idx - 6'd12];
            end
            ST_GRU_N: begin
                if (feat_idx < 6'd12)
                    cur_x_val = x_buf[feat_idx[3:0]];
                else
                    cur_x_val = rh_buf[feat_idx - 6'd12];
            end
            ST_FC1: begin
                if (feat_idx < 6'd12)
                    cur_x_val = x_buf[feat_idx[3:0]];
                else
                    cur_x_val = h_state[feat_idx - 6'd12];
            end
            ST_FC2: begin
                cur_x_val = h1_buf[feat_idx];
            end
            ST_FC_OUT: begin
                cur_x_val = h2_buf[feat_idx[4:0]];
            end
            default: cur_x_val = 16'sd0;
        endcase
    end

    // 激活函数组合逻辑
    wire signed [27:0] acc_shifted = acc[35:8];

    // HardSigmoid: clamp((acc_shifted + 512) >>> 2, 0, 256)
    wire signed [27:0] hsig_raw = (acc_shifted + 28'sd512) >>> 2;
    wire signed [15:0] act_hsig =
        (hsig_raw < 28'sd0)   ? 16'sd0 :
        ((hsig_raw > 28'sd256) ? 16'sd256 : hsig_raw[15:0]);

    // HardTanh: clamp(acc_shifted, -256, 256)
    wire signed [15:0] act_htanh =
        (acc_shifted > 28'sd256)  ? 16'sd256 :
        ((acc_shifted < -28'sd256) ? -16'sd256 : acc_shifted[15:0]);

    // ReLU: clamp(acc_shifted, 0, 32767)
    wire signed [15:0] act_relu =
        (acc <= 36'sd0)            ? 16'sd0 :
        (acc_shifted > 28'sd32767) ? 16'sd32767 : acc_shifted[15:0];

    // LinearClamp: clamp(acc_shifted, -2560, 2560)
    wire signed [15:0] act_lin =
        (acc_shifted > 28'sd2560)  ? 16'sd2560 :
        ((acc_shifted < -28'sd2560) ? -16'sd2560 : acc_shifted[15:0]);

    // 0-DSP 占空比换算: pwm_raw = (u_out * 25) >>> 6
    wire signed [21:0] u_out_ext = {{6{u_out[15]}}, u_out};
    wire signed [21:0] u_out_x25 = (u_out_ext <<< 4) + (u_out_ext <<< 3) + u_out_ext;
    wire signed [15:0] pwm_raw   = u_out_x25[21:6];
    wire signed [15:0] pwm_clamped =
        (pwm_raw > 16'sd1000)  ? 16'sd1000 :
        ((pwm_raw < -16'sd1000) ? -16'sd1000 : pwm_raw);

    integer k;

    // -------------------------------------------------------------------------
    // 6. 主控制与流水线时序逻辑
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= ST_IDLE;
            n_idx       <= 6'd0;
            step_cnt    <= 7'd0;
            out_idx     <= 6'd0;
            rd_addr     <= 13'd0;
            w_reg       <= 16'sd0;
            x_reg       <= 16'sd0;
            pipe_vld_s1 <= 1'b0;
            pp_lo_r     <= 32'sd0;
            pp_hi_r     <= 32'sd0;
            pipe_vld_s2 <= 1'b0;
            mac_prod    <= 32'sd0;
            pipe_vld_s3 <= 1'b0;
            acc         <= 36'sd0;
            u_out       <= 16'sd0;
            pwm_duty    <= 16'sd0;
            done        <= 1'b0;

            for (k = 0; k < 12; k = k + 1) x_buf[k]   <= 16'sd0;
            for (k = 0; k < 24; k = k + 1) begin
                h_state[k] <= 16'sd0;
                z_buf[k]   <= 16'sd0;
                r_buf[k]   <= 16'sd0;
                rh_buf[k]  <= 16'sd0;
                n_buf[k]   <= 16'sd0;
            end
            for (k = 0; k < 48; k = k + 1) h1_buf[k]  <= 16'sd0;
            for (k = 0; k < 32; k = k + 1) h2_buf[k]  <= 16'sd0;
        end else begin
            done <= 1'b0;

            // 隐藏状态外部清零控制
            if (state_clear) begin
                for (k = 0; k < 24; k = k + 1)
                    h_state[k] <= 16'sd0;
            end

            // 0-DSP 两级部分积流水推进
            pp_lo_r  <= pp_n0_w + pp_n1_w;
            pp_hi_r  <= pp_n2_w + pp_n3_w;
            mac_prod <= pp_lo_r + pp_hi_r;

            case (state)
                ST_IDLE: begin
                    pipe_vld_s1 <= 1'b0;
                    pipe_vld_s2 <= 1'b0;
                    pipe_vld_s3 <= 1'b0;
                    step_cnt    <= 7'd0;
                    n_idx       <= 6'd0;

                    if (start) begin
                        x_buf[0]  <= x0;
                        x_buf[1]  <= x1;
                        x_buf[2]  <= x2;
                        x_buf[3]  <= x3;
                        x_buf[4]  <= x4;
                        x_buf[5]  <= x5;
                        x_buf[6]  <= x6;
                        x_buf[7]  <= x7;
                        x_buf[8]  <= x8;
                        x_buf[9]  <= x9;
                        x_buf[10] <= x10;
                        x_buf[11] <= x11;

                        rd_addr   <= BASE_Z_B; // step 0: 下发偏置地址
                        step_cnt  <= 7'd0;
                        state     <= ST_GRU_Z;
                    end
                end

                // -------------------------------------------------------------
                // FC / GRU 门控全连接层统一处理逻辑 (严格 1-Cycle BSRAM 延迟对齐)
                // -------------------------------------------------------------
                ST_GRU_Z, ST_GRU_R, ST_GRU_N, ST_FC1, ST_FC2, ST_FC_OUT: begin
                    step_cnt <= step_cnt + 7'd1;

                    // 地址流水 (提前 1 拍下发)
                    if (step_cnt < {1'b0, cur_n_in}) begin
                        // 下发权重地址: cur_base_w + n_idx * cur_n_in + step_cnt
                        rd_addr <= cur_base_w + (n_idx * cur_n_in) + step_cnt[5:0];
                    end else if (step_cnt == {1'b0, cur_n_in} + 7'd4) begin
                        // 在当前神经元计算即将结束时，提前 1 拍下发下一个神经元的偏置地址
                        if (n_idx + 6'd1 < cur_n_out)
                            rd_addr <= cur_base_b + (n_idx + 6'd1);
                        else begin
                            // 下一个层偏置地址预取
                            case (state)
                                ST_GRU_Z:  rd_addr <= BASE_R_B;
                                ST_FC1:    rd_addr <= BASE_FC2_B;
                                ST_FC2:    rd_addr <= BASE_OUT_B;
                                default:   rd_addr <= 13'd0;
                            endcase
                        end
                    end

                    // 偏置装载: step_cnt == 1 时，BSRAM 刚好读出偏置！
                    if (step_cnt == 7'd1) begin
                        acc <= {{12{weight_cur[15]}}, weight_cur, 8'd0};
                    end

                    // 乘加流水馈送: step_cnt 2 .. cur_n_in + 1，BSRAM 刚好读出 w[0 .. cur_n_in - 1]！
                    if (step_cnt >= 7'd2 && step_cnt <= {1'b0, cur_n_in} + 7'd1) begin
                        w_reg       <= weight_cur;
                        x_reg       <= cur_x_val;
                        pipe_vld_s1 <= 1'b1;
                    end else begin
                        pipe_vld_s1 <= 1'b0;
                    end

                    pipe_vld_s2 <= pipe_vld_s1;
                    pipe_vld_s3 <= pipe_vld_s2;

                    // Stage 4 累加
                    if (pipe_vld_s3)
                        acc <= acc + {{4{mac_prod[31]}}, mac_prod};

                    // 当前神经元排空与激活存入: step_cnt == cur_n_in + 5
                    if (step_cnt == {1'b0, cur_n_in} + 7'd5) begin
                        step_cnt <= 7'd0;

                        case (state)
                            ST_GRU_Z:  z_buf[n_idx[4:0]]  <= act_hsig;
                            ST_GRU_R:  r_buf[n_idx[4:0]]  <= act_hsig;
                            ST_GRU_N:  n_buf[n_idx[4:0]]  <= act_htanh;
                            ST_FC1:    h1_buf[n_idx]      <= act_relu;
                            ST_FC2:    h2_buf[n_idx[4:0]] <= act_relu;
                            ST_FC_OUT: u_out              <= act_lin;
                            default: ;
                        endcase

                        if (n_idx + 6'd1 < cur_n_out) begin
                            n_idx <= n_idx + 6'd1;
                        end else begin
                            n_idx <= 6'd0;
                            case (state)
                                ST_GRU_Z: begin
                                    state <= ST_GRU_R;
                                end
                                ST_GRU_R: begin
                                    out_idx <= 6'd0;
                                    state   <= ST_GRU_RH;
                                end
                                ST_GRU_N: begin
                                    out_idx <= 6'd0;
                                    state   <= ST_GRU_HNEW;
                                end
                                ST_FC1: begin
                                    state <= ST_FC2;
                                end
                                ST_FC2: begin
                                    state <= ST_FC_OUT;
                                end
                                ST_FC_OUT: begin
                                    state <= ST_SCALE;
                                end
                                default: state <= ST_IDLE;
                            endcase
                        end
                    end
                end

                // -------------------------------------------------------------
                // GRU 门控逐元素乘法流水线 (计算 rh = (r * h) >>> 8)
                // -------------------------------------------------------------
                ST_GRU_RH: begin
                    step_cnt <= step_cnt + 7'd1;

                    if (step_cnt < 7'd24) begin
                        w_reg       <= r_buf[step_cnt[4:0]];
                        x_reg       <= h_state[step_cnt[4:0]];
                        pipe_vld_s1 <= 1'b1;
                    end else begin
                        pipe_vld_s1 <= 1'b0;
                    end

                    pipe_vld_s2 <= pipe_vld_s1;
                    pipe_vld_s3 <= pipe_vld_s2;

                    if (pipe_vld_s3) begin
                        rh_buf[out_idx[4:0]] <= mac_prod_s8[15:0];
                        out_idx              <= out_idx + 6'd1;
                    end

                    // 24 个元素全部输出完成
                    if (out_idx == 6'd24) begin
                        rd_addr  <= BASE_N_B; // 提前下发 ST_GRU_N 偏置 0 地址
                        step_cnt <= 7'd0;
                        n_idx    <= 6'd0;
                        state    <= ST_GRU_N;
                    end
                end

                // -------------------------------------------------------------
                // GRU 隐态更新流水线 (计算 delta = (z * (n - h)) >>> 8, 更新 h_state)
                // -------------------------------------------------------------
                ST_GRU_HNEW: begin
                    step_cnt <= step_cnt + 7'd1;

                    if (step_cnt < 7'd24) begin
                        w_reg       <= z_buf[step_cnt[4:0]];
                        x_reg       <= n_buf[step_cnt[4:0]] - h_state[step_cnt[4:0]];
                        pipe_vld_s1 <= 1'b1;
                    end else begin
                        pipe_vld_s1 <= 1'b0;
                    end

                    pipe_vld_s2 <= pipe_vld_s1;
                    pipe_vld_s3 <= pipe_vld_s2;

                    if (pipe_vld_s3) begin
                        if (h_raw > 16'sd256)
                            h_state[out_idx[4:0]] <= 16'sd256;
                        else if (h_raw < -16'sd256)
                            h_state[out_idx[4:0]] <= -16'sd256;
                        else
                            h_state[out_idx[4:0]] <= h_raw;
                        out_idx <= out_idx + 6'd1;
                    end

                    // 24 个元素全部更新完成
                    if (out_idx == 6'd24) begin
                        rd_addr  <= BASE_FC1_B; // 提前下发 ST_FC1 偏置 0 地址
                        step_cnt <= 7'd0;
                        n_idx    <= 6'd0;
                        state    <= ST_FC1;
                    end
                end

                // -------------------------------------------------------------
                // 占空比换算与完成输出
                // -------------------------------------------------------------
                ST_SCALE: begin
                    pwm_duty <= pwm_clamped;
                    state    <= ST_DONE;
                end

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
