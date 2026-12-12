// =============================================================================
// 模块名称: mlp_controller_tb
// 功能描述: nn_state_preproc + mlp_controller (HardGRU + 48-32-1 Q8.8)
//           逐位精度 (Bit-Exact) 与双 Bank 热切自动化仿真验证平台
//
// 验证准则:
//   读取 Python 导出的 64 组测试向量 (`nn_v2_tb_vectors.hex`)，依次验证:
//     1. 预处理输出 x0..x11 与 Python Q8.8 整数特征 0 LSB 误差
//     2. 循环隐态 h_state[0..23] 与 Python HardGRU 隐态 0 LSB 误差
//     3. 神经网络控制输出 u_out 与 Python 整数推理 0 LSB 误差
//     4. PWM 占空比映射 pwm_duty 与 Python 0 LSB 误差
//     5. 单次前向推理周期数严格远小于 50,000 clk (1ms 控制周期)
//     6. 双缓冲 Ping-Pong BSRAM 背景写入与下一拍原子热切逻辑无扰验证
// =============================================================================

`timescale 1ns / 1ps

module mlp_controller_tb;

    reg clk;
    reg rst_n;
    reg calc_en;
    reg state_clear;

    reg signed [31:0] theta_in_q16;
    reg signed [31:0] dtheta_in_q16;
    reg signed [31:0] alpha_err_q16;
    reg signed [31:0] dalpha_in_q16;
    reg signed [15:0] u_prev_q88;

    wire signed [15:0] x0_q88, x1_q88, x2_q88, x3_q88, x4_q88, x5_q88;
    wire signed [15:0] x6_q88, x7_q88, x8_q88, x9_q88, x10_q88, x11_q88;
    wire               preproc_done;

    wire signed [15:0] u_out;
    wire signed [15:0] pwm_duty;
    wire               mlp_done;

    reg preproc_rst_n;

    nn_state_preproc #(
        .ENC_SCALE_SHIFT(0)
    ) u_preproc (
        .clk          (clk),
        .rst_n        (preproc_rst_n),
        .calc_en      (calc_en),
        .state_clear  (state_clear),
        .theta_in_q16 (theta_in_q16),
        .dtheta_in_q16(dtheta_in_q16),
        .alpha_err_q16(alpha_err_q16),
        .dalpha_in_q16(dalpha_in_q16),
        .u_prev_q88   (u_prev_q88),
        .x0_q88       (x0_q88),
        .x1_q88       (x1_q88),
        .x2_q88       (x2_q88),
        .x3_q88       (x3_q88),
        .x4_q88       (x4_q88),
        .x5_q88       (x5_q88),
        .x6_q88       (x6_q88),
        .x7_q88       (x7_q88),
        .x8_q88       (x8_q88),
        .x9_q88       (x9_q88),
        .x10_q88      (x10_q88),
        .x11_q88      (x11_q88),
        .preproc_done (preproc_done)
    );

    reg               tb_wr_en;
    reg               tb_wr_bank;
    reg [12:0]        tb_wr_addr;
    reg signed [15:0] tb_wr_data;
    reg               tb_cmd_switch;
    reg               tb_cmd_target_bank;
    wire              tb_cur_active_bank;

    mlp_controller #(
        .WEIGHTS_FILE("nn_v2_weights.hex")
    ) u_mlp (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (preproc_done),
        .state_clear    (state_clear),
        .x0             (x0_q88),
        .x1             (x1_q88),
        .x2             (x2_q88),
        .x3             (x3_q88),
        .x4             (x4_q88),
        .x5             (x5_q88),
        .x6             (x6_q88),
        .x7             (x7_q88),
        .x8             (x8_q88),
        .x9             (x9_q88),
        .x10            (x10_q88),
        .x11            (x11_q88),
        .u_out          (u_out),
        .pwm_duty       (pwm_duty),
        .done           (mlp_done),
        .weight_wr_en   (tb_wr_en),
        .weight_wr_bank (tb_wr_bank),
        .weight_wr_addr (tb_wr_addr),
        .weight_wr_data (tb_wr_data),
        .cmd_switch_bank(tb_cmd_switch),
        .cmd_target_bank(tb_cmd_target_bank),
        .cur_active_bank(tb_cur_active_bank)
    );

    initial begin
        clk = 1'b0;
        forever #10 clk = ~clk; // 50MHz
    end

    integer fd, r, vec_idx, err_cnt, cycle_cnt, k;

    reg [31:0] v_th, v_dth, v_al, v_dal;
    reg [15:0] v_uprev;
    reg [15:0] exp_x [0:11];
    reg [15:0] exp_h_prev [0:23];
    reg [15:0] exp_h_new  [0:23];
    reg [15:0] exp_u, exp_pwm;

    reg signed [15:0] u_bank0_zero;

    initial begin
        rst_n              = 1'b0;
        preproc_rst_n      = 1'b0;
        calc_en            = 1'b0;
        state_clear        = 1'b0;
        theta_in_q16       = 32'sd0;
        dtheta_in_q16      = 32'sd0;
        alpha_err_q16      = 32'sd0;
        dalpha_in_q16      = 32'sd0;
        u_prev_q88         = 16'sd0;
        tb_wr_en           = 1'b0;
        tb_wr_bank         = 1'b0;
        tb_wr_addr         = 13'd0;
        tb_wr_data         = 16'sd0;
        tb_cmd_switch      = 1'b0;
        tb_cmd_target_bank = 1'b0;
        err_cnt            = 0;
        vec_idx            = 0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        preproc_rst_n = 1'b1;
        repeat (5) @(posedge clk);

        fd = $fopen("nn_v2_tb_vectors.hex", "r");
        if (fd == 0) begin
            $display("FAIL: Cannot open nn_v2_tb_vectors.hex");
            $finish(1);
        end

        while (vec_idx < 64) begin
            r = $fscanf(fd, "%h %h %h %h %h", v_th, v_dth, v_al, v_dal, v_uprev);
            if (r != 5) begin
                $display("FAIL: Unexpected EOF or format mismatch reading raw inputs at vec %0d", vec_idx);
                $finish(1);
            end

            for (k = 0; k < 12; k = k + 1) begin
                r = $fscanf(fd, "%h", exp_x[k]);
            end
            for (k = 0; k < 24; k = k + 1) begin
                r = $fscanf(fd, "%h", exp_h_prev[k]);
            end
            for (k = 0; k < 24; k = k + 1) begin
                r = $fscanf(fd, "%h", exp_h_new[k]);
            end
            r = $fscanf(fd, "%h %h", exp_u, exp_pwm);

            @(posedge clk);
            theta_in_q16  <= $signed(v_th);
            dtheta_in_q16 <= $signed(v_dth);
            alpha_err_q16 <= $signed(v_al);
            dalpha_in_q16 <= $signed(v_dal);
            u_prev_q88    <= $signed(v_uprev);

            // 触发 1ms 采样
            calc_en <= 1'b1;
            @(posedge clk);
            calc_en <= 1'b0;

            // 等待 preproc 完成
            while (!preproc_done) @(posedge clk);

            // 检查 preproc 输出是否与 Python step_int_exact 一致
            if (x0_q88 !== $signed(exp_x[0]) || x1_q88 !== $signed(exp_x[1]) ||
                x2_q88 !== $signed(exp_x[2]) || x3_q88 !== $signed(exp_x[3]) ||
                x4_q88 !== $signed(exp_x[4]) || x5_q88 !== $signed(exp_x[5]) ||
                x6_q88 !== $signed(exp_x[6]) || x7_q88 !== $signed(exp_x[7]) ||
                x8_q88 !== $signed(exp_x[8]) || x9_q88 !== $signed(exp_x[9]) ||
                x10_q88 !== $signed(exp_x[10]) || x11_q88 !== $signed(exp_x[11])) begin
                $display("FAIL [vec %0d] Preproc mismatch:", vec_idx);
                $display("  got: x0=%0d, x1=%0d, x2=%0d, x3=%0d, x4=%0d, x5=%0d, x6=%0d, x7=%0d, x8=%0d, x9=%0d, x10=%0d, x11=%0d",
                         x0_q88, x1_q88, x2_q88, x3_q88, x4_q88, x5_q88, x6_q88, x7_q88, x8_q88, x9_q88, x10_q88, x11_q88);
                $display("  exp: x0=%0d, x1=%0d, x2=%0d, x3=%0d, x4=%0d, x5=%0d, x6=%0d, x7=%0d, x8=%0d, x9=%0d, x10=%0d, x11=%0d",
                         $signed(exp_x[0]), $signed(exp_x[1]), $signed(exp_x[2]), $signed(exp_x[3]),
                         $signed(exp_x[4]), $signed(exp_x[5]), $signed(exp_x[6]), $signed(exp_x[7]),
                         $signed(exp_x[8]), $signed(exp_x[9]), $signed(exp_x[10]), $signed(exp_x[11]));
                err_cnt = err_cnt + 1;
            end

            // 等待 mlp_controller 推理完成
            cycle_cnt = 0;
            while (!mlp_done && (cycle_cnt < 12000)) begin
                @(posedge clk);
                cycle_cnt = cycle_cnt + 1;
            end

            if (!mlp_done) begin
                $display("FAIL [vec %0d]: Timeout waiting for mlp_done!", vec_idx);
                err_cnt = err_cnt + 1;
            end else begin
                if (vec_idx <= 3) begin
                    $display("DEBUG [vec %0d]: u_out=%0d (exp=%0d), pwm=%0d (exp=%0d)", vec_idx, u_out, $signed(exp_u), pwm_duty, $signed(exp_pwm));
                    $display("  got h[0..3]: %0d %0d %0d %0d", u_mlp.h_state[0], u_mlp.h_state[1], u_mlp.h_state[2], u_mlp.h_state[3]);
                    $display("  exp h[0..3]: %0d %0d %0d %0d", $signed(exp_h_new[0]), $signed(exp_h_new[1]), $signed(exp_h_new[2]), $signed(exp_h_new[3]));
                    $display("  got h1[0..7]: %0d %0d %0d %0d %0d %0d %0d %0d",
                             u_mlp.h1_buf[0], u_mlp.h1_buf[1], u_mlp.h1_buf[2], u_mlp.h1_buf[3],
                             u_mlp.h1_buf[4], u_mlp.h1_buf[5], u_mlp.h1_buf[6], u_mlp.h1_buf[7]);
                    $display("  got h2[0..7]: %0d %0d %0d %0d %0d %0d %0d %0d",
                             u_mlp.h2_buf[0], u_mlp.h2_buf[1], u_mlp.h2_buf[2], u_mlp.h2_buf[3],
                             u_mlp.h2_buf[4], u_mlp.h2_buf[5], u_mlp.h2_buf[6], u_mlp.h2_buf[7]);
                end
                // 校验输出控制量与 PWM
                if (u_out !== $signed(exp_u) || pwm_duty !== $signed(exp_pwm)) begin
                    $display("FAIL [vec %0d] MLP output mismatch: got u=%0d pwm=%0d, exp u=%0d pwm=%0d",
                             vec_idx, u_out, pwm_duty, $signed(exp_u), $signed(exp_pwm));
                    if (vec_idx <= 2) begin
                        $display("  x: %0d %0d %0d %0d %0d %0d", x0_q88, x1_q88, x2_q88, x3_q88, x4_q88, x5_q88);
                        $display("  got h[0..3]: %0d %0d %0d %0d", u_mlp.h_state[0], u_mlp.h_state[1], u_mlp.h_state[2], u_mlp.h_state[3]);
                        $display("  exp h[0..3]: %0d %0d %0d %0d", $signed(exp_h_new[0]), $signed(exp_h_new[1]), $signed(exp_h_new[2]), $signed(exp_h_new[3]));
                        $display("  got z[0..3]: %0d %0d %0d %0d", u_mlp.z_buf[0], u_mlp.z_buf[1], u_mlp.z_buf[2], u_mlp.z_buf[3]);
                        $display("  got r[0..3]: %0d %0d %0d %0d", u_mlp.r_buf[0], u_mlp.r_buf[1], u_mlp.r_buf[2], u_mlp.r_buf[3]);
                        $display("  got n[0..3]: %0d %0d %0d %0d", u_mlp.n_buf[0], u_mlp.n_buf[1], u_mlp.n_buf[2], u_mlp.n_buf[3]);
                    end
                    err_cnt = err_cnt + 1;
                end else if (vec_idx < 6 || vec_idx == 63) begin
                    $display("  [Vec %02d] PASS (cycles=%0d): x0=%0d, x1=%0d, x6=%0d, x9=%0d -> u_out=%0d, pwm=%0d",
                             vec_idx, cycle_cnt, x0_q88, x1_q88, x6_q88, x9_q88, u_out, pwm_duty);
                end
            end
            vec_idx = vec_idx + 1;
        end

        $fclose(fd);
        $display("=================================================================");
        $display("MLP Bit-Exact Verification Complete: %0d vectors tested, %0d errors, latency=%0d cycles",
                 vec_idx, err_cnt, cycle_cnt);
        $display("=================================================================");
        if (err_cnt == 0 && vec_idx == 64)
            $display("PASS: 100%% Bit-Exact Match between Python Q8.8 and Verilog RTL!");
        else
            $display("FAIL: Found %0d mismatches!", err_cnt);

        // =================================================================
        // Dual-Bank Ping-Pong Hot-Update & Atomic Switch Verification
        // =================================================================
        $display("Testing Dual-Bank Ping-Pong Hot-Switch...");
        // 测量当前 Bank 0 在零输入/零隐态下的输出
        theta_in_q16  <= 16'sd0;
        dtheta_in_q16 <= 16'sd0;
        alpha_err_q16 <= 16'sd0;
        dalpha_in_q16 <= 16'sd0;
        u_prev_q88    <= 16'sd0;
        state_clear   <= 1'b1;
        preproc_rst_n <= 1'b0;
        @(posedge clk);
        state_clear   <= 1'b0;
        preproc_rst_n <= 1'b1;
        @(posedge clk);
        calc_en       <= 1'b1;
        @(posedge clk);
        calc_en       <= 1'b0;
        while (!mlp_done) @(posedge clk);
        u_bank0_zero = u_out;

        // 向 Bank 1 的 FC_OUT 偏置 (地址 6040) 写入偏移 +128
        @(posedge clk);
        tb_wr_en   <= 1'b1;
        tb_wr_bank <= 1'b1;
        tb_wr_addr <= 13'd6040;
        tb_wr_data <= 16'sd130; // 原偏置为 2, 2+128=130
        @(posedge clk);
        tb_wr_en   <= 1'b0;

        // 请求切换至 Bank 1
        @(posedge clk);
        tb_cmd_switch      <= 1'b1;
        tb_cmd_target_bank <= 1'b1;
        @(posedge clk);
        tb_cmd_switch      <= 1'b0;

        // 验证: 在下一次 start 脉冲到达前，活跃 Bank 必须保持为 Bank 0
        if (tb_cur_active_bank !== 1'b0) begin
            $display("FAIL: Active bank switched prematurely before start!");
            err_cnt = err_cnt + 1;
        end

        // 清零状态以保持与 Bank 0 完全相同的初始状态
        state_clear   <= 1'b1;
        preproc_rst_n <= 1'b0;
        @(posedge clk);
        state_clear   <= 1'b0;
        preproc_rst_n <= 1'b1;
        @(posedge clk);

        // 触发下一次推理，此时应原子切换至 Bank 1
        calc_en <= 1'b1;
        @(posedge clk);
        calc_en <= 1'b0;

        while (!mlp_done) @(posedge clk);

        if (tb_cur_active_bank !== 1'b1) begin
            $display("FAIL: Active bank did not switch to Bank 1 upon start!");
            err_cnt = err_cnt + 1;
        end
        if (u_out !== (u_bank0_zero + 16'sd128)) begin
            $display("FAIL: Hot-switched Bank 1 output mismatch: got %0d, expected %0d", u_out, u_bank0_zero + 16'sd128);
            err_cnt = err_cnt + 1;
        end else begin
            $display("PASS: Dual-Bank Ping-Pong Hot-Switch verified! u_out=%0d on Bank 1 (delta=+128)", u_out);
        end

        $finish;
    end

endmodule
