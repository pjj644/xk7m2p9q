`timescale 1ns/1ps
// Feedback timing and isolation checks; no mechanical stability claim.
module mode2_damping_tb;
    reg clk=0; always #10 clk=~clk;
    reg rst_n=0, sample=0, reset_path=1;
    reg [1:0] mode=2;
    reg signed [31:0] velocity=0;
    integer i;
    j280_hw_top dut(.clk_50m(clk),.rst_n(rst_n),.key_sw(4'b1111),
        .adc_data_in(10'd799),.enc_a(1'b0),.enc_b(1'b0),.uart_rx(1'b1));
    task tick;
        begin
            @(negedge clk); sample=1;
            @(negedge clk); sample=0;
            repeat(8) @(negedge clk);
        end
    endtask
    initial begin
        force dut.traj_mode=mode;
        force dut.sample_done=sample;
        force dut.srv_state_reset=reset_path;
        force dut.lqr_dalpha_err_q16=velocity;
        repeat(5) @(negedge clk); rst_n=1;
        repeat(5) @(negedge clk); reset_path=0;
        velocity=32'sd65536;
        repeat(300) tick;
        if (dut.lqr_dalpha_in < 32'sd65500 || dut.lqr_dalpha_in > 32'sd65536)
            $fatal(1,"DC velocity feedback gain changed");
        velocity=-32'sd65536;
        repeat(4) tick;
        if (dut.lqr_dalpha_in >= 0)
            $fatal(1,"Mode2 damping still drives the previous sign after 4ms reversal");
        repeat(12) tick;
        if (dut.lqr_dalpha_in >= 0 || dut.srv_arm_vel_blend <= 0)
            $fatal(1,"Shorter observer did not resolve reversal before legacy observer");
        repeat(300) tick;
        if (dut.lqr_dalpha_in > -32'sd65500 || dut.lqr_dalpha_in < -32'sd65560)
            $fatal(1,"Negative velocity feedback disconnected");
        for(i=0;i<4;i=i+1) begin
            mode=i; repeat(5) @(negedge clk);
            if (i==1 || i==3) begin
                if(dut.lqr_dalpha_in !== dut.srv_arm_vel_blend)
                    $fatal(1,"Other extension damping path changed");
            end else if(i==0) begin
                force dut.stall_dalpha_mute=1'b0;
                repeat(5) @(negedge clk);
                if(dut.lqr_dalpha_in !== velocity)
                    $fatal(1,"Mode0 damping selection changed");
            end
        end
        $display("PASS Mode2 reversal timing, signed DC gain and Mode0/1/3 isolation");
        $finish;
    end
    initial begin #1000000; $fatal(1,"timeout"); end
endmodule
