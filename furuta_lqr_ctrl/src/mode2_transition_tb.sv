`timescale 1ns/1ps
// Digital control-path integration only; no mechanical closed-loop model.
module mode2_transition_tb;
    reg clk=0; always #10 clk=~clk;
    reg rst_n=0, sample=0, command=0, step=0, motor=1;
    reg [1:0] mode=2, fsm=0, requested_mode=3;
    reg signed [31:0] requested=0, position=0, pulses=0, velocity=0;
    reg signed [31:0] before_ref;
    integer i;
    j280_hw_top dut(.clk_50m(clk), .rst_n(rst_n), .key_sw(4'b1111),
        .adc_data_in(10'd799), .enc_a(1'b0), .enc_b(1'b0), .uart_rx(1'b1));
    task advance;
        begin repeat(24) @(negedge clk); end
    endtask
    task tick;
        begin @(negedge clk); sample=1; @(negedge clk); sample=0; advance; end
    endtask
    task set_target(input signed [31:0] value);
        begin
            @(negedge clk); requested=value; command=1;
            @(negedge clk); command=0; advance;
        end
    endtask
    initial begin
        force dut.traj_mode=mode;
        force dut.fsm_state=fsm;
        force dut.fsm_motor_active=motor;
        force dut.motor_en_latch=motor;
        force dut.sample_done=sample;
        force dut.traj_sync_pulse=1'b0;
        force dut.catch_cnt=10'd1023;
        force dut.sw2_raw_pulse=step;
        force dut.cmd_traj_target_pulse=command;
        force dut.param_traj_mode=requested_mode;
        force dut.param_target_alpha_q16=requested;
        force dut.alpha_rad_q16=position;
        force dut.pulse_count=pulses;
        force dut.dalpha_rad_s_q16=velocity;
        force dut.theta_err_q16=32'sd0;
        force dut.dtheta_q16=32'sd0;
        force dut.srv_glide_smooth=1'b0;
        repeat(6) @(negedge clk); rst_n=1; advance;

        // Preselected Mode 2 must start on its existing target after capture.
        set_target(0); fsm=2; position=2000; pulses=19; advance;
        repeat(560) tick;
        if (dut.active_k3 !== -18'sd6000 || dut.active_k4_reg !== -18'sd9600)
            $fatal(1,"Mode2 feedback did not reach the intended gains");

        // Preserve the learned zero across a live target update.
        force dut.zero_adapt_q4=12'sd64; @(negedge clk); release dut.zero_adapt_q4; advance;
        set_target(32'sd2974);
        if (dut.active_k3 !== -18'sd6000 || dut.active_k4_reg !== -18'sd9600 ||
            dut.mode2_applied_target_q16 !== 0 || dut.zero_adapt_q4 !== 12'sd64)
            $fatal(1,"Live target reset servo state or jumped reference");
        tick;
        if (dut.mode2_applied_target_q16 !== 32'sd6)
            $fatal(1,"Positive target did not begin with a bounded step");
        repeat(99) tick;
        before_ref=dut.mode2_applied_target_q16;
        if (before_ref !== 32'sd600) $fatal(1,"Positive slew rate wrong");
        set_target(-32'sd2974); tick;
        if (dut.mode2_applied_target_q16 !== before_ref-32'sd6 ||
            dut.active_k3 !== -18'sd6000 || dut.active_k4_reg !== -18'sd9600 ||
            dut.zero_adapt_q4 !== 12'sd64)
            $fatal(1,"Mid-slew reversal jumped or reset feedback");
        repeat(700) tick;
        if (dut.mode2_applied_target_q16 !== -32'sd2974 || dut.mode2_reference_moving)
            $fatal(1,"Negative reference failed to reach the requested target");
        @(negedge clk); step=1; @(negedge clk); step=0; advance;
        if (dut.mode2_target_q16 !== -32'sd1487 || dut.mode2_applied_target_q16 !== -32'sd2974 ||
            dut.active_k3 !== -18'sd6000 || dut.active_k4_reg !== -18'sd9600 || dut.zero_adapt_q4 !== 12'sd64)
            $fatal(1,"Mode2 SW2 update reset servo state or jumped reference");
        tick;
        if (dut.mode2_applied_target_q16 !== -32'sd2968)
            $fatal(1,"Mode2 SW2 reference did not slew in the correct direction");
        $display("PASS continuous Mode2 target updates preserve gains and zero, with bounded bidirectional slew");

        // Use the actual lock state machine; inject only pole/observer inputs.
        fsm=0; advance; set_target(0); position=0; pulses=0; velocity=0; advance;
        force dut.abs_real_pole_err=13'd0;
        force dut.srv_zero_pole_vel_abs=32'd0;
        force dut.srv_arm_vel_slow_abs=32'd0;
        force dut.srv_glide_smooth=1'b1;
        force dut.step_q4=12'sd16;
        force dut.srv_theta_fit_err=32'sd400;
        force dut.theta_err_mode0_deadzone=32'sd0;
        fsm=2; advance;
        repeat(70) tick;
        if (dut.srv_locked || dut.zero_adapt_q4 !== 0)
            $fatal(1,"Mode2 locked or adapted before the quiet dwell");
        repeat(20) tick;
        if (!dut.srv_locked || dut.zero_adapt_q4 !== 0)
            $fatal(1,"Mode2 quiet lock or adaptation delay failed");
        if (dut.mode2_lock_theta_correction >= 0 || dut.mode2_lock_theta_correction < -32'sd80)
            $fatal(1,"Mode2 lock pole correction did not ramp smoothly");
        repeat(180) tick;
        if (dut.zero_adapt_q4 !== 0)
            $fatal(1,"Mode2 gravity zero learned before 200ms stationary");
        repeat(30) tick;
        if (dut.zero_adapt_q4 <= 0)
            $fatal(1,"Mode2 gravity zero did not learn after sustained lock");
        before_ref=dut.zero_adapt_q4;
        velocity=32'sd800; advance; repeat(100) tick;
        if (dut.zero_adapt_q4 !== before_ref || dut.mode2_adapt_quiet_ms !== 0)
            $fatal(1,"Mode2 gravity zero updated during motion");
        velocity=32'sd2000; advance; tick;
        if (dut.srv_locked || dut.lqr_dalpha_in <= 0)
            $fatal(1,"Mode2 motion did not unlock or retain velocity feedback");
        velocity=-32'sd2000; advance; repeat(150) tick;
        if (dut.lqr_dalpha_in >= 0)
            $fatal(1,"Mode2 negative velocity feedback was lost");
        fsm=0; velocity=0; advance; set_target(0); fsm=2; advance;
        repeat(90) tick;
        if (!dut.srv_locked) $fatal(1,"Mode2 did not regain quiet lock");
        before_ref=dut.zero_adapt_q4;
        set_target(32'sd2974);
        if (dut.srv_locked || dut.zero_adapt_q4 !== before_ref || dut.mode2_applied_target_q16 !== 0)
            $fatal(1,"Live target did not unlock smoothly while preserving the learned zero");
        requested_mode=1; command=1; advance;
        if (!dut.srv_state_reset) $fatal(1,"Leaving Mode2 did not reset servo state");
        command=0; advance;
        $display("PASS quiet lock, delayed stationary adaptation, motion freeze and full signed velocity feedback");

        // The timing registers retain the observer and calibration boundaries.
        fsm=0; requested_mode=3; advance; set_target(0);
        pulses=100; advance;
        if (!dut.srv_zero_target_near_r) $fatal(1,"Observer rejected its +100 pulse boundary");
        pulses=101; advance;
        if (dut.srv_zero_target_near_r) $fatal(1,"Observer accepted an out-of-window pulse");
        pulses=-100; advance;
        if (!dut.srv_zero_target_near_r) $fatal(1,"Observer rejected its -100 pulse boundary");
        pulses=-101; advance;
        if (dut.srv_zero_target_near_r) $fatal(1,"Observer accepted an out-of-window negative pulse");
        force dut.param_cal_en=1'b1;
        fsm=2; pulses=1199; advance;
        if (!dut.cal_active) $fatal(1,"Calibration window rejected an in-window position");
        pulses=1200; advance;
        if (dut.cal_active) $fatal(1,"Calibration window accepted its excluded boundary");
        $display("PASS registered observer and calibration window boundaries");
        $finish;
    end
    initial begin #20000000; $fatal(1,"Timeout"); end
endmodule
