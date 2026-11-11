`timescale 1ns/1ps
// Digital integration checks only: no mechanical model or stability claim.
module mode2_control_tb;
    reg clk=0; always #10 clk=~clk;
    reg rst_n=0, sample=0, command=0, step=0;
    reg [1:0] mode=2, fsm=0;
    reg signed [31:0] requested=0, position=0, pulses=0, velocity=0;
    integer n;
    j280_hw_top dut(.clk_50m(clk), .rst_n(rst_n), .key_sw(4'b1111),
        .adc_data_in(10'd799), .enc_a(1'b0), .enc_b(1'b0), .uart_rx(1'b1));

    task advance;
        begin repeat(24) @(negedge clk); end
    endtask
    task set_target(input signed [31:0] value);
        begin
            @(negedge clk); requested=value; command=1;
            @(negedge clk); command=0; advance;
        end
    endtask
    task press_step;
        begin
            @(negedge clk); step=1;
            @(negedge clk); step=0; advance;
        end
    endtask
    task check_position(input signed [31:0] error_value, input signed [31:0] expected);
        begin
            position=requested+error_value; advance;
            if (dut.srv_position_precise_r !== expected)
                $fatal(1,"Mode2 P response: e=%0d got=%0d expected=%0d",
                    error_value,dut.srv_position_precise_r,expected);
        end
    endtask

    initial begin
        force dut.traj_mode=mode;
        force dut.fsm_state=fsm;
        force dut.fsm_motor_active=1'b1;
        force dut.motor_en_latch=1'b1;
        force dut.sample_done=sample;
        force dut.traj_sync_pulse=1'b0;
        force dut.catch_cnt=10'd1023;
        force dut.sw2_raw_pulse=step;
        force dut.cmd_traj_target_pulse=command;
        force dut.param_traj_mode=2'b11;
        force dut.param_target_alpha_q16=requested;
        force dut.alpha_rad_q16=position;
        force dut.pulse_count=pulses;
        force dut.dalpha_rad_s_q16=velocity;
        force dut.theta_err_q16=32'sd0;
        force dut.dtheta_q16=32'sd0;
        repeat(6) @(negedge clk); rst_n=1; advance;

        // GUI's physical +45 degrees, converted into legacy control Q16.
        set_target(32'sd13383); fsm=2; pulses=32'sd130; position=32'sd13383; advance;
        if (dut.mode2_target_pulses !== 32'sd130 || dut.srv_pe_p1 !== 32'sd0 ||
            dut.srv_dist_to_target !== 32'sd0)
            $fatal(1,"Mode2 auxiliary target does not follow +45deg request");
        pulses=32'sd134; advance;
        if (dut.srv_pe_p1 !== 32'sd4) $fatal(1,"Mode2 positive error wrong");
        pulses=32'sd126; advance;
        if (dut.srv_pe_p1 !== -32'sd4) $fatal(1,"Mode2 negative error wrong");

        check_position(0,0);
        check_position(100,150);
        check_position(-100,-150);
        check_position(1487,2230);
        check_position(1488,2232);
        check_position(-1487,-2231);
        check_position(-1488,-2232);
        check_position(5000,9256);
        check_position(-5000,-9256);
        $display("PASS Mode2 target-relative feedback is continuous and symmetric within Q16 rounding");

        // Directional speed feedback stays connected through the servo path.
        velocity=32'sd6000; repeat(150) begin
            @(negedge clk); sample=1; @(negedge clk); sample=0; advance;
        end
        if (dut.lqr_dalpha_in <= 0 || dut.active_k4_reg >= 0)
            $fatal(1,"Mode2 speed feedback was disconnected");

        fsm=0; advance; set_target(-32'sd13383); pulses=-32'sd130; position=-32'sd13383; advance;
        if (dut.mode2_target_pulses !== -32'sd130 || dut.srv_pe_p1 !== 32'sd0)
            $fatal(1,"Mode2 negative target conversion failed");

        set_target(0);
        for(n=0;n<72;n=n+1) press_step;
        if (dut.mode2_target_q16 !== 32'sd107064)
            $fatal(1,"72 physical five-degree steps should reach 360deg, got %0d",dut.mode2_target_q16);
        press_step;
        if (dut.mode2_target_q16 !== 0) $fatal(1,"Mode2 +360deg did not wrap");
        $display("PASS Mode2 physical 5deg steps, negative target and 360deg wrap");

        // Modes 1/3 retain their previous 2x position mapping.
        mode=1; position=32'sd36121; advance;
        if (dut.srv_position_precise_r !== 32'sd800)
            $fatal(1,"Mode1 position feedback changed");
        mode=3; force dut.srv_target_alpha_q16=32'sd0; position=32'sd400; advance;
        if (dut.srv_position_precise_r !== 32'sd800)
            $fatal(1,"Mode3 position feedback changed");
        release dut.srv_target_alpha_q16;
        mode=0; advance;
        if (dut.alpha_err_selected !== dut.alpha_err_mode0 || dut.active_k3 !== dut.param_k3_18)
            $fatal(1,"Mode0 feedback selection changed");
        $display("PASS Mode0 feedback selection and Mode1/3 position mapping remain isolated");
        $finish;
    end
    initial begin #10000000; $fatal(1,"Timeout"); end
endmodule
