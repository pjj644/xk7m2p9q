`timescale 1ns/1ps

// Digital contract tests only; no plant model or claim of physical tracking.
module mode3_amplitude_tb;
    reg clk = 0;
    always #10 clk = ~clk;
    reg rst_n = 0;
    reg [3:0] keys = 4'b1111;
    reg enc_a = 0, enc_b = 0, uart_rx = 1;
    integer checks = 0;
    localparam integer UART_DIV = 32;
    j280_hw_top #(.CLK_FREQ_HZ(115200 * UART_DIV),
                  .TIMER_1MS_LIMIT(64), .CALIB_DEBOUNCE_CYCLES(4)) dut (
        .clk_50m(clk), .rst_n(rst_n), .key_sw(keys),
        .adc_data_in(10'd799), .enc_a(enc_a), .enc_b(enc_b), .uart_rx(uart_rx));

    task check(input bit good, input string label_text);
        if (!good) begin
            $display("FAIL %s", label_text);
            $fatal(1);
        end
        checks = checks + 1;
    endtask

    task wait_clocks(input integer n);
        repeat (n) @(negedge clk);
    endtask

    task press_key(input integer k);
        keys[k] = 0;
        wait_clocks(16);
        keys[k] = 1;
        wait_clocks(16);
    endtask

    task send_byte(input [7:0] data);
        uart_rx = 0;
        wait_clocks(UART_DIV);
        for (integer i = 0; i < 8; i = i + 1) begin
            uart_rx = data[i];
            wait_clocks(UART_DIV);
        end
        uart_rx = 1;
        wait_clocks(UART_DIV);
    endtask

    task send_target(input signed [31:0] target, input [1:0] mode);
        reg [7:0] payload [0:7];
        reg [7:0] sum;
        payload[0] = target[31:24]; payload[1] = target[23:16];
        payload[2] = target[15:8]; payload[3] = target[7:0];
        payload[4] = 8'h04; payload[5] = 8'h00;
        payload[6] = {6'd0,mode}; payload[7] = 8'd0;
        sum = 8'h04;
        send_byte(8'haa); send_byte(8'h55); send_byte(8'h04);
        for (integer i = 0; i < 8; i = i + 1) begin
            send_byte(payload[i]); sum = sum + payload[i];
        end
        send_byte(sum);
        wait_clocks(80);
    endtask

    task next_sample;
        @(posedge dut.sample_done);
        wait_clocks(16); // encoder/trajectory/control pipelines have settled
    endtask

    task await_sine;
        integer timeout_samples;
        timeout_samples = 0;
        while (!dut.u_traj_gen.sine_phase_active && timeout_samples < 2100) begin
            next_sample();
            timeout_samples = timeout_samples + 1;
        end
        check(dut.u_traj_gen.sine_phase_active, "sine starts after return to zero");
        check(dut.u_traj_gen.s_target_pos_q16 == 0, "amplitude is not the return-to-zero target");
    endtask

    task measure_wave(input integer samples, input integer amplitude_q16);
        integer hi, lo, vhi, vlo, position_now, velocity_now, previous_pos;
        integer phase, coverage, repeats_seen;
        integer saved_position [0:4999];
        bit seen [0:4999];
        real physical_peak, expected_deg, expected_speed;
        hi = -2147483647; lo = 2147483647;
        vhi = -2147483647; vlo = 2147483647;
        coverage = 0; repeats_seen = 0; previous_pos = 0;
        for (integer i = 0; i < 5000; i = i + 1) seen[i] = 0;
        for (integer i = 0; i < samples; i = i + 1) begin
            next_sample();
            position_now = $signed(dut.alpha_ref_q16);
            velocity_now = $signed(dut.dalpha_ref_q16);
            if (i > 600) begin
                if (position_now > hi) hi = position_now;
                if (position_now < lo) lo = position_now;
                if (velocity_now > vhi) vhi = velocity_now;
                if (velocity_now < vlo) vlo = velocity_now;
                check(dut.u_traj_gen.sine_ramp_done, "envelope stays complete at phase wrap");
                check((position_now - previous_pos < amplitude_q16 / 10 + 8) &&
                      (previous_pos - position_now < amplitude_q16 / 10 + 8), "no wrap/startup discontinuity");
                phase = dut.u_traj_gen.time_cnt_5s;
                if (seen[phase]) begin
                    check(position_now == saved_position[phase], "reference repeats at exactly 5000 samples");
                    repeats_seen = repeats_seen + 1;
                end else begin
                    seen[phase] = 1;
                    saved_position[phase] = position_now;
                    coverage = coverage + 1;
                end
            end
            previous_pos = position_now;
        end
        check(hi >= amplitude_q16 - 2 && hi <= amplitude_q16 + 2, "positive reference amplitude");
        check(lo >= -amplitude_q16 - 2 && lo <= -amplitude_q16 + 2, "negative reference amplitude");
        expected_speed = amplitude_q16 * 6.283185307179586 * 0.2;
        check(vhi > expected_speed - 4 && vhi < expected_speed + 4, "velocity scales with amplitude and 0.2 Hz");
        check(vlo > -expected_speed - 4 && vlo < -expected_speed + 4, "negative velocity symmetry");
        if (samples > 10000)
            check(coverage == 5000 && repeats_seen >= 4000, "full-period coverage");
        physical_peak = hi * 180.0 / (3.141592653589793 * 65536.0) * 4000.0 / 1040.0;
        expected_deg = amplitude_q16 * 180.0 / (3.141592653589793 * 65536.0) * 4000.0 / 1040.0;
        check(physical_peak > expected_deg - 0.01 && physical_peak < expected_deg + 0.01,
              "reference physical unit conversion");
        $display("PASS waveform: amplitude=%0d legacy Q16, physical peak=%0.5f deg", hi, physical_peak);
    endtask

    integer before_count, before_epoch;
    initial begin
        wait_clocks(10); rst_n = 1; wait_clocks(80);
        check(dut.mode3_amplitude_q16 == 28595, "reset default is 25 physical degrees");
        check(dut.mode3_amplitude_ctrl_q16 == 7435, "25 physical degrees maps to 6.5 legacy degrees");
        for (integer i = 0; i < 8; i = i + 1) begin
            enc_a = 1; wait_clocks(16); enc_b = 1; wait_clocks(16);
            enc_a = 0; wait_clocks(16); enc_b = 0; wait_clocks(16);
        end
        check(dut.pulse_count == 32, "quadrature input provides nonzero position");
        press_key(3); press_key(3); press_key(3);
        check(dut.traj_mode == 3, "SW4 enters Mode 3");
        before_count = dut.pulse_count; before_epoch = dut.state_zero_epoch;
        press_key(1); wait_clocks(32);
        check(dut.mode3_amplitude_q16 == 34314, "Mode 3 SW2 adds 5 physical degrees");
        check(dut.pulse_count == before_count && dut.state_zero_epoch == before_epoch,
              "Mode 3 SW2 does not reset position");
        check(dut.board_state_payload[1343 -: 32] == 34314, "snapshot word 5 is physical amplitude");
        check(dut.board_state_payload[1311 -: 32] == dut.mode3_drive_amp_q16,
              "snapshot word 6 is compensated legacy drive amplitude");

        send_target(32'sd20017, 2'd2);
        check(dut.mode3_amplitude_q16 == 20017 && dut.mode3_amplitude_ctrl_q16 == 5204,
              "UART accepts fractional physical amplitude 17.5 degrees");
        send_byte("Z"); wait_clocks(80);
        check(dut.mode3_amplitude_q16 == 25736 && dut.pulse_count == before_count,
              "UART Z follows Mode 3 SW2 amplitude step");
        send_target(-32'sd14298, 2'd2);
        check(dut.mode3_amplitude_q16 == 14298, "negative amplitude uses magnitude");
        send_target(32'sh80000000, 2'd2);
        check(dut.mode3_amplitude_q16 == 411775, "INT_MIN safely clamps to 360 physical degrees");
        press_key(1);
        check(dut.mode3_amplitude_q16 == 0, "SW2 wraps above 360 degrees to zero");

        // Restore encoder origin while in Mode 0; verify old SW2 semantics.
        send_target(32'sd0, 2'd0);
        press_key(1);
        check(dut.pulse_count == 0 && dut.state_zero_epoch == before_epoch + 1,
              "Mode 0 SW2 still clears position");
        send_target(32'sd25736, 2'd3);
        check(dut.traj_mode == 2 && dut.mode2_target_q16 == 25736,
              "Mode 2 UART target retains its legacy units");
        press_key(1);
        check(dut.mode2_target_q16 == 31455 && dut.state_zero_epoch == before_epoch + 1,
              "Mode 2 SW2 retains legacy target step and does not zero");
        send_target(32'sd51472, 2'd1);
        check(dut.traj_mode == 1 && dut.MODE1_TARGET_PULSES == 347 && dut.srv_trim_applied == 0,
              "Mode 1 uses physical 120-degree target and zero default trim");
        press_key(1);
        check(dut.state_zero_epoch == before_epoch + 2, "Mode 1 SW2 still clears position");

        send_target(32'sd28595, 2'd2);
        await_sine();
        check(dut.mode3_drive_amp_q16 == 2323, "25/80 compensation is separate from calibration");
        measure_wave(11050, 2323);
        send_target(32'sd14298, 2'd2);
        await_sine();
        measure_wave(5700, 1162);
        send_target(32'sd0, 2'd2);
        await_sine();
        repeat (600) next_sample();
        check(dut.alpha_ref_q16 == 0 && dut.dalpha_ref_q16 == 0, "zero amplitude produces zero reference");
        check(dut.motor_en_latch == 0, "tests never enabled the motor");
        $display("PASS Mode3 configurable physical amplitude: %0d checks", checks);
        $finish;
    end
    initial begin
        #100000000;
        $display("FAIL timeout");
        $fatal(1);
    end
endmodule
