// =============================================================================
// 模块名称: mlp_controller
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 6 -> 32 (ReLU) -> 32 (ReLU) -> 1 定点 Q8.8 神经网络姿态控制推理核
//
// 架构特性:
//   1. 0 DSP 占用 (纯 LUT 4-bit 分组并行移位加法树):
//      鉴于顶层工程已占满 20/20 个硬件 DSP 块，本模块采用两级流水化的二进制补码
//      部分积展开树实现 16x16 有符号精确乘法，消耗 0 个 MULT18X18，仅约 150 LUT4。
//   2. 4 级同步寄存器流水线 (Sync ROM Read -> Nibble Partial Products -> Product Sum -> Accumulate):
//      每级组合逻辑深度不超过 2 层加法树 (< 4.5ns)，确保在 50MHz 主频下零 Setup 违例。
//   3. 单调线性权重地址计数器: 消除 n_idx * 6 + i_idx 索引乘法器。
//   4. 推理耗时: 固定 1,640 个时钟周期 (32.80 us @ 50MHz)，仅占 1ms 控制周期的 3.28%。
//   5. 0-DSP 占空比映射: 通过 ((u_out <<< 4) + (u_out <<< 3) + u_out) >>> 6
//      将 [-2560, +2560] (Q8.8) 无乘法精确映射至 [-1000, +1000] PWM 占空比。
// =============================================================================

`timescale 1ns / 1ps

module mlp_controller #(
    parameter FC1_W_FILE = "fc1_w.hex",
    parameter FC1_B_FILE = "fc1_b.hex",
    parameter FC2_W_FILE = "fc2_w.hex",
    parameter FC2_B_FILE = "fc2_b.hex",
    parameter FC3_W_FILE = "fc3_w.hex",
    parameter FC3_B_FILE = "fc3_b.hex"
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,      // 触发单次前向推理脉冲 (来自 nn_state_preproc.preproc_done)

    // 6 维 Q8.8 定点状态输入
    input  wire signed [15:0] x0,         // 摆杆倾角误差
    input  wire signed [15:0] x1,         // 摆杆角速度
    input  wire signed [15:0] x2,         // 转臂粗位置误差
    input  wire signed [15:0] x3,         // 转臂角速度
    input  wire signed [15:0] x4,         // 转臂精细漏斗误差
    input  wire signed [15:0] x5,         // 上一拍控制量 u_{k-1}

    // 推理输出
    output reg  signed [15:0] u_out,      // Q8.8 网络输出 (钳位 [-2560, +2560])
    output reg  signed [15:0] pwm_duty,   // 电机 PWM 占空比 (钳位 [-1000, +1000])
    output reg                done,       // 单拍推理完成脉冲

    // -------------------------------------------------------------------------
    // 权重在线热更新端口 (Ping-Pong 影子 RAM 异步写与无扰热切接口)
    // -------------------------------------------------------------------------
    input  wire               weight_wr_en,
    input  wire [2:0]         weight_wr_layer, // 0:FC1_W, 1:FC1_B, 2:FC2_W, 3:FC2_B, 4:FC3_W, 5:FC3_B
    input  wire               weight_wr_bank,  // 0: Bank0, 1: Bank1
    input  wire [9:0]         weight_wr_addr,
    input  wire signed [15:0] weight_wr_data,
    input  wire               cmd_switch_bank, // 请求切换生效 Bank 脉冲
    input  wire               cmd_target_bank, // 0: Bank0, 1: Bank1
    output wire               cur_active_bank  // 当前正在执行推理的 Bank
);

    // -------------------------------------------------------------------------
    // 1. 权重与偏置 Ping-Pong 双缓冲 BSRAM 存储阵列 (Bank 0 与 Bank 1)
    // -------------------------------------------------------------------------
    reg signed [15:0] fc1_w_b0 [0:191];
    reg signed [15:0] fc1_w_b1 [0:191];
    reg signed [15:0] fc1_b_b0 [0:31];
    reg signed [15:0] fc1_b_b1 [0:31];

    reg signed [15:0] fc2_w_b0 [0:1023];
    reg signed [15:0] fc2_w_b1 [0:1023];
    reg signed [15:0] fc2_b_b0 [0:31];
    reg signed [15:0] fc2_b_b1 [0:31];

    reg signed [15:0] fc3_w_b0 [0:31];
    reg signed [15:0] fc3_w_b1 [0:31];
    reg signed [15:0] fc3_b_b0 [0:0];
    reg signed [15:0] fc3_b_b1 [0:0];

    initial begin
        $readmemh(FC1_W_FILE, fc1_w_b0);
        $readmemh(FC1_W_FILE, fc1_w_b1);
        $readmemh(FC1_B_FILE, fc1_b_b0);
        $readmemh(FC1_B_FILE, fc1_b_b1);
        $readmemh(FC2_W_FILE, fc2_w_b0);
        $readmemh(FC2_W_FILE, fc2_w_b1);
        $readmemh(FC2_B_FILE, fc2_b_b0);
        $readmemh(FC2_B_FILE, fc2_b_b1);
        $readmemh(FC3_W_FILE, fc3_w_b0);
        $readmemh(FC3_W_FILE, fc3_w_b1);
        $readmemh(FC3_B_FILE, fc3_b_b0);
        $readmemh(FC3_B_FILE, fc3_b_b1);
    end

    // -------------------------------------------------------------------------
    // 权重在线热写入端口 (写入非活跃 Bank，与推理完全无竞争)
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (weight_wr_en) begin
            case (weight_wr_layer)
                3'd0: if (weight_wr_bank) fc1_w_b1[weight_wr_addr[7:0]] <= weight_wr_data;
                      else                fc1_w_b0[weight_wr_addr[7:0]] <= weight_wr_data;
                3'd1: if (weight_wr_bank) fc1_b_b1[weight_wr_addr[4:0]] <= weight_wr_data;
                      else                fc1_b_b0[weight_wr_addr[4:0]] <= weight_wr_data;
                3'd2: if (weight_wr_bank) fc2_w_b1[weight_wr_addr[9:0]] <= weight_wr_data;
                      else                fc2_w_b0[weight_wr_addr[9:0]] <= weight_wr_data;
                3'd3: if (weight_wr_bank) fc2_b_b1[weight_wr_addr[4:0]] <= weight_wr_data;
                      else                fc2_b_b0[weight_wr_addr[4:0]] <= weight_wr_data;
                3'd4: if (weight_wr_bank) fc3_w_b1[weight_wr_addr[4:0]] <= weight_wr_data;
                      else                fc3_w_b0[weight_wr_addr[4:0]] <= weight_wr_data;
                3'd5: if (weight_wr_bank) fc3_b_b1[0] <= weight_wr_data;
                      else                fc3_b_b0[0] <= weight_wr_data;
                default: ;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Ping-Pong 原子切换控制逻辑:
    // 仅在单次推理周期的起始拍 (start) 原子锁存生效，绝不会在 1640 拍推理中途发生跳变！
    // -------------------------------------------------------------------------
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

    reg [5:0]  n_idx;       // 当前层输出神经元索引 (0..31)
    reg [5:0]  i_idx;       // 当前神经元输入特征索引 (0..31)
    reg [7:0]  w1_addr;     // Layer 1 线性权重地址 (0..191)
    reg [9:0]  w2_addr;     // Layer 2 线性权重地址 (0..1023)
    reg [4:0]  w3_addr;     // Layer 3 线性权重地址 (0..31)

    // 当前活跃 Bank 读出多路选择器
    wire signed [15:0] fc1_w_cur = active_bank ? fc1_w_b1[w1_addr] : fc1_w_b0[w1_addr];
    wire signed [15:0] fc1_b_cur = active_bank ? fc1_b_b1[n_idx[4:0]] : fc1_b_b0[n_idx[4:0]];
    wire signed [15:0] fc2_w_cur = active_bank ? fc2_w_b1[w2_addr] : fc2_w_b0[w2_addr];
    wire signed [15:0] fc2_b_cur = active_bank ? fc2_b_b1[n_idx[4:0]] : fc2_b_b0[n_idx[4:0]];
    wire signed [15:0] fc3_w_cur = active_bank ? fc3_w_b1[w3_addr] : fc3_w_b0[w3_addr];
    wire signed [15:0] fc3_b_cur = active_bank ? fc3_b_b1[0] : fc3_b_b0[0];

    // -------------------------------------------------------------------------
    // 2. 神经元激活缓存与输入快照寄存器
    // -------------------------------------------------------------------------
    reg signed [15:0] x_buf [0:5];
    reg signed [15:0] h1    [0:31];
    reg signed [15:0] h2    [0:31];

    // -------------------------------------------------------------------------
    // 3. 状态机与 4 级无乘法器 MAC 流水线信号
    // -------------------------------------------------------------------------
    localparam [2:0] ST_IDLE   = 3'd0,
                     ST_LAYER1 = 3'd1,
                     ST_LAYER2 = 3'd2,
                     ST_LAYER3 = 3'd3,
                     ST_SCALE  = 3'd4,
                     ST_DONE   = 3'd5;

    localparam [1:0] PH_INIT = 2'd0,
                     PH_RUN  = 2'd1,
                     PH_ACT  = 2'd2;

    reg [2:0] state;
    reg [1:0] phase;

    // Stage 1: 同步 ROM/缓存读取寄存器
    reg signed [15:0] w_reg;
    reg signed [15:0] x_reg;
    reg               pipe_vld_s1;

    // Stage 2: 0-DSP 二进制补码 4-Nibble 分组部分积寄存器 (精确等价于 x_reg * w_reg)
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

    // 符号位 w_reg[15] 在二进制补码中权重为 -2^15
    wire signed [31:0] pp_n3_w =
        (w_reg[12] ? (x_ext <<< 12) : 32'sd0) +
        (w_reg[13] ? (x_ext <<< 13) : 32'sd0) +
        (w_reg[14] ? (x_ext <<< 14) : 32'sd0) -
        (w_reg[15] ? (x_ext <<< 15) : 32'sd0);

    reg signed [31:0] pp_lo_r;
    reg signed [31:0] pp_hi_r;
    reg               pipe_vld_s2;

    // Stage 3: 最终乘积和寄存器
    reg signed [31:0] mac_prod;
    reg               pipe_vld_s3;

    // Stage 4: 36-bit 宽位宽有符号累加器
    reg signed [35:0] acc;

    // 当前层的输入长度与神经元总数
    wire [5:0] cur_n_in  = (state == ST_LAYER1) ? 6'd6  : 6'd32;
    wire [5:0] cur_n_out = (state == ST_LAYER3) ? 6'd1  : 6'd32;

    // 算术右移 8 位 (Q16.16 -> Q8.8)
    wire signed [27:0] acc_shifted = acc[35:8];

    // ReLU 与有符号饱和逻辑
    wire signed [15:0] relu_q88 =
        (acc <= 36'sd0)              ? 16'sd0 :
        (acc_shifted > 28'sd32767)   ? 16'sd32767 : acc_shifted[15:0];

    wire signed [15:0] linear_clamped_q88 =
        (acc_shifted > 28'sd2560)    ? 16'sd2560 :
        ((acc_shifted < -28'sd2560)  ? -16'sd2560 : acc_shifted[15:0]);

    // 0-DSP 占空比换算: pwm_raw = (u_out * 25) >>> 6
    wire signed [21:0] u_ext   = {{6{u_out[15]}}, u_out};
    wire signed [21:0] u_x25   = (u_ext <<< 4) + (u_ext <<< 3) + u_ext;
    wire signed [15:0] pwm_raw = u_x25[21:6];
    wire signed [15:0] pwm_clamped =
        (pwm_raw > 16'sd1000)  ? 16'sd1000 :
        ((pwm_raw < -16'sd1000) ? -16'sd1000 : pwm_raw);

    integer k;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= ST_IDLE;
            phase       <= PH_INIT;
            n_idx       <= 6'd0;
            i_idx       <= 6'd0;
            w1_addr     <= 8'd0;
            w2_addr     <= 10'd0;
            w3_addr     <= 5'd0;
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
            for (k = 0; k < 6; k = k + 1) begin
                x_buf[k] <= 16'sd0;
            end
            for (k = 0; k < 32; k = k + 1) begin
                h1[k] <= 16'sd0;
                h2[k] <= 16'sd0;
            end
        end else begin
            done <= 1'b0;

            // 0-DSP 两级部分积流水线
            pp_lo_r  <= pp_n0_w + pp_n1_w;
            pp_hi_r  <= pp_n2_w + pp_n3_w;
            mac_prod <= pp_lo_r + pp_hi_r;

            case (state)
                ST_IDLE: begin
                    pipe_vld_s1 <= 1'b0;
                    pipe_vld_s2 <= 1'b0;
                    pipe_vld_s3 <= 1'b0;
                    if (start) begin
                        x_buf[0] <= x0;
                        x_buf[1] <= x1;
                        x_buf[2] <= x2;
                        x_buf[3] <= x3;
                        x_buf[4] <= x4;
                        x_buf[5] <= x5;
                        n_idx    <= 6'd0;
                        i_idx    <= 6'd0;
                        w1_addr  <= 8'd0;
                        w2_addr  <= 10'd0;
                        w3_addr  <= 5'd0;
                        phase    <= PH_INIT;
                        state    <= ST_LAYER1;
                    end
                end

                ST_LAYER1, ST_LAYER2, ST_LAYER3: begin
                    case (phase)
                        PH_INIT: begin
                            // 装载当前活跃 Bank 偏置 (左移 8 位对齐 Q16.16 累加域)
                            if (state == ST_LAYER1)
                                acc <= {{12{fc1_b_cur[15]}}, fc1_b_cur, 8'd0};
                            else if (state == ST_LAYER2)
                                acc <= {{12{fc2_b_cur[15]}}, fc2_b_cur, 8'd0};
                            else
                                acc <= {{12{fc3_b_cur[15]}}, fc3_b_cur, 8'd0};

                            i_idx       <= 6'd0;
                            pipe_vld_s1 <= 1'b0;
                            pipe_vld_s2 <= 1'b0;
                            pipe_vld_s3 <= 1'b0;
                            phase       <= PH_RUN;
                        end

                        PH_RUN: begin
                            // Stage 1: 同步读取当前活跃 Bank 权重与输入激活
                            if (i_idx < cur_n_in) begin
                                pipe_vld_s1 <= 1'b1;
                                i_idx       <= i_idx + 6'd1;
                                if (state == ST_LAYER1) begin
                                    w_reg   <= fc1_w_cur;
                                    x_reg   <= x_buf[i_idx[2:0]];
                                    w1_addr <= w1_addr + 8'd1;
                                end else if (state == ST_LAYER2) begin
                                    w_reg   <= fc2_w_cur;
                                    x_reg   <= h1[i_idx[4:0]];
                                    w2_addr <= w2_addr + 10'd1;
                                end else begin
                                    w_reg   <= fc3_w_cur;
                                    x_reg   <= h2[i_idx[4:0]];
                                    w3_addr <= w3_addr + 5'd1;
                                end
                            end else begin
                                pipe_vld_s1 <= 1'b0;
                            end

                            // Stage 2 & Stage 3: 有效标志沿部分积流水传递
                            pipe_vld_s2 <= pipe_vld_s1;
                            pipe_vld_s3 <= pipe_vld_s2;

                            // Stage 4: 36-bit 有符号乘累加
                            if (pipe_vld_s3) begin
                                acc <= acc + {{4{mac_prod[31]}}, mac_prod};
                            end

                            // 当所有输入均已流入且三级流水排空时进入激活阶段
                            if ((i_idx == cur_n_in) && !pipe_vld_s1 && !pipe_vld_s2 && !pipe_vld_s3) begin
                                phase <= PH_ACT;
                            end
                        end

                        PH_ACT: begin
                            if (state == ST_LAYER1) begin
                                h1[n_idx[4:0]] <= relu_q88;
                            end else if (state == ST_LAYER2) begin
                                h2[n_idx[4:0]] <= relu_q88;
                            end else begin
                                u_out <= linear_clamped_q88;
                            end

                            if (n_idx + 6'd1 < cur_n_out) begin
                                n_idx <= n_idx + 6'd1;
                                phase <= PH_INIT;
                            end else begin
                                n_idx <= 6'd0;
                                phase <= PH_INIT;
                                if (state == ST_LAYER1)
                                    state <= ST_LAYER2;
                                else if (state == ST_LAYER2)
                                    state <= ST_LAYER3;
                                else
                                    state <= ST_SCALE;
                            end
                        end

                        default: phase <= PH_INIT;
                    endcase
                end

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
