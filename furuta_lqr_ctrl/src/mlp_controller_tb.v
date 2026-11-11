// =============================================================================
// 模块名称: mlp_controller_tb
// 功能描述: nn_state_preproc + mlp_controller 逐位精度 (Bit-Exact) 自动化仿真验证平台
//
// 验证准则:
//   读取 Python 训练脚本导出的 64 组随机与边界测试向量 (`nn_test_vectors.txt`)，
//   依次验证:
//     1. 预处理输出 x0..x5 与 Python Q8.8 整数特征 0 LSB 误差
//     2. 神经网络推理输出 u_out 与 Python 整数前向推理 0 LSB 误差
//     3. PWM 占空比映射输出 pwm_duty 与 Python 0 LSB 误差
//     4. 单次前向推理周期数严格远小于 50,000 clk (1ms 控制周期)
// =============================================================================

`timescale 1ns / 1ps

module mlp_controller_tb;

    reg clk;
    reg rst_n;
    reg calc_en;

    reg signed [31:0] theta_in_q16;
    reg signed [31:0] dtheta_in_q16;
    reg signed [31:0] alpha_err_q16;
    reg signed [31:0] dalpha_in_q16;
    reg signed [15:0] u_prev_q88;

    wire signed [15:0] x0_q88, x1_q88, x2_q88, x3_q88, x4_q88, x5_q88;
    wire               preproc_done;

    wire signed [15:0] u_out;
    wire signed [15:0] pwm_duty;
    wire               mlp_done;

    nn_state_preproc #(
        .ENC_SCALE_SHIFT(0)
    ) u_preproc (
        .clk          (clk),
        .rst_n        (rst_n),
        .calc_en      (calc_en),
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
        .preproc_done (preproc_done)
    );

    mlp_controller #(
        .FC1_W_FILE("fc1_w.hex"),
        .FC1_B_FILE("fc1_b.hex"),
        .FC2_W_FILE("fc2_w.hex"),
        .FC2_B_FILE("fc2_b.hex"),
        .FC3_W_FILE("fc3_w.hex"),
        .FC3_B_FILE("fc3_b.hex")
    ) u_mlp (
        .clk     (clk),
        .rst_n   (rst_n),
        .start   (preproc_done),
        .x0      (x0_q88),
        .x1      (x1_q88),
        .x2      (x2_q88),
        .x3      (x3_q88),
        .x4      (x4_q88),
        .x5      (x5_q88),
        .u_out   (u_out),
        .pwm_duty(pwm_duty),
        .done    (mlp_done)
    );

    initial begin
        clk = 1'b0;
        forever #10 clk = ~clk; // 50MHz
    end

    integer fd, r, vec_idx, err_cnt, cycle_cnt;
    reg [31:0] v_theta, v_dtheta, v_alpha_err, v_dalpha;
    reg [15:0] v_uprev, exp_x0, exp_x1, exp_x2, exp_x3, exp_x4, exp_x5, exp_u, exp_pwm;

    initial begin
        rst_n         = 1'b0;
        calc_en       = 1'b0;
        theta_in_q16  = 32'sd0;
        dtheta_in_q16 = 32'sd0;
        alpha_err_q16 = 32'sd0;
        dalpha_in_q16 = 32'sd0;
        u_prev_q88    = 16'sd0;
        err_cnt       = 0;
        vec_idx       = 0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        fd = $fopen("nn_test_vectors.txt", "r");
        if (fd == 0) begin
            $display("FAIL: Cannot open nn_test_vectors.txt");
            $finish(1);
        end

        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                        v_theta, v_dtheta, v_alpha_err, v_dalpha, v_uprev,
                        exp_x0, exp_x1, exp_x2, exp_x3, exp_x4, exp_x5,
                        exp_u, exp_pwm);
            if (r == 13) begin
                @(posedge clk);
                theta_in_q16  <= $signed(v_theta);
                dtheta_in_q16 <= $signed(v_dtheta);
                alpha_err_q16 <= $signed(v_alpha_err);
                dalpha_in_q16 <= $signed(v_dalpha);
                u_prev_q88    <= $signed(v_uprev);
                calc_en       <= 1'b1;
                @(posedge clk);
                calc_en       <= 1'b0;

                cycle_cnt = 0;
                while (!mlp_done && (cycle_cnt < 5000)) begin
                    @(posedge clk);
                    cycle_cnt = cycle_cnt + 1;
                end

                if (!mlp_done) begin
                    $display("FAIL [vec %0d]: Timeout waiting for mlp_done!", vec_idx);
                    err_cnt = err_cnt + 1;
                end else begin
                    if (x0_q88 !== $signed(exp_x0) || x1_q88 !== $signed(exp_x1) ||
                        x2_q88 !== $signed(exp_x2) || x3_q88 !== $signed(exp_x3) ||
                        x4_q88 !== $signed(exp_x4) || x5_q88 !== $signed(exp_x5)) begin
                        $display("FAIL [vec %0d] Preproc mismatch: got (%0d,%0d,%0d,%0d,%0d,%0d), exp (%0d,%0d,%0d,%0d,%0d,%0d)",
                                 vec_idx, x0_q88, x1_q88, x2_q88, x3_q88, x4_q88, x5_q88,
                                 $signed(exp_x0), $signed(exp_x1), $signed(exp_x2),
                                 $signed(exp_x3), $signed(exp_x4), $signed(exp_x5));
                        err_cnt = err_cnt + 1;
                    end
                    if (u_out !== $signed(exp_u) || pwm_duty !== $signed(exp_pwm)) begin
                        $display("FAIL [vec %0d] MLP output mismatch: got u=%0d pwm=%0d, exp u=%0d pwm=%0d",
                                 vec_idx, u_out, pwm_duty, $signed(exp_u), $signed(exp_pwm));
                        err_cnt = err_cnt + 1;
                    end else if (vec_idx < 6) begin
                        $display("  [Vec %0d] PASS (cycles=%0d): x=(%0d,%0d,%0d,%0d,%0d,%0d) -> u_out=%0d, pwm=%0d",
                                 vec_idx, cycle_cnt, x0_q88, x1_q88, x2_q88, x3_q88, x4_q88, x5_q88, u_out, pwm_duty);
                    end
                end
                vec_idx = vec_idx + 1;
            end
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

        $finish;
    end

endmodule
