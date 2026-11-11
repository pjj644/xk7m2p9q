`timescale 1ns/1ps
// Measurement-path checks only; no mechanical stability claim.
module mode2_pole_filter_tb;
    reg clk=0; always #10 clk=~clk;
    reg rst_n=0, sample=0, reset_path=1, servo=0;
    reg [1:0] mode=0;
    reg signed [31:0] measurement=0;
    reg [11:0] adc=3196;
    integer i;
    j280_hw_top dut(.clk_50m(clk),.rst_n(rst_n),.key_sw(4'b1111),
        .adc_data_in(10'd799),.enc_a(1'b0),.enc_b(1'b0),.uart_rx(1'b1));
    task tick(input signed [31:0] value, input signed [31:0] expected);
        begin
            @(negedge clk); measurement=value;
            repeat(8) @(negedge clk);
            sample=1; @(negedge clk); sample=0;
            repeat(8) @(negedge clk);
            if (dut.srv_pole_history[0] !== expected)
                $fatal(1,"pole fit input mode=%0d raw=%0d got=%0d expected=%0d",
                    mode,value,dut.srv_pole_history[0],expected);
        end
    endtask
    task zero_history;
        begin
            measurement=0; reset_path=1;
            repeat(8) @(negedge clk); reset_path=0;
            repeat(6) tick(0,0);
        end
    endtask
    task adc_tick(input [11:0] value, input signed [31:0] expected);
        begin
            // Raw ADC updates at the sensor's process edge. The angle reader
            // asserts sample_done four clocks later; the top consumes it next.
            @(negedge clk); adc=value;
            repeat(4) @(negedge clk);
            sample=1; @(negedge clk); sample=0;
            repeat(8) @(negedge clk);
            if (dut.srv_pole_history[0] !== expected)
                $fatal(1,"ADC pipeline alignment: raw=%0d got=%0d expected=%0d",
                    value,dut.srv_pole_history[0],expected);
        end
    endtask
    initial begin
        force dut.sample_done=sample;
        force dut.srv_state_reset=reset_path;
        force dut.traj_mode=mode;
        force dut.is_servo_mode=servo;
        force dut.srv_pole_measure_q16=measurement;
        repeat(5) @(negedge clk); rst_n=1;
        repeat(8) @(negedge clk); mode=2; servo=1;
        zero_history;
        tick(30000,0); tick(0,0); tick(0,0);
        tick(-30000,0); tick(0,0); tick(0,0);
        tick(1000,0); tick(1000,1000); tick(1000,1000);
        $display("PASS Mode2 isolated positive/negative spike rejection and sustained-step passage");
        zero_history;
        for(i=1;i<=20;i=i+1) tick(i*100,(i-1)*100);
        zero_history;
        for(i=1;i<=20;i=i+1) tick(-i*100,-(i-1)*100);
        zero_history;
        tick(1,0); tick(1,1); tick(1,1);
        $display("PASS signed ramps retain slope with one sample delay and no small-signal deadband");
        for(i=1;i<=3;i=i+1) begin
            if(i!=2) begin mode=i; repeat(8) @(negedge clk); tick(30000,30000); tick(-30000,-30000); end
        end
        mode=0; servo=0; repeat(8) @(negedge clk); tick(1234,1234);
        if(dut.srv_pole_fit_measure !== measurement || dut.active_k2 !== dut.param_k2_18)
            $fatal(1,"Mode0 selection changed");
        $display("PASS Mode0/1/3 retain the unfiltered input and Mode0 gain selection");
        mode=2; servo=1; zero_history;
        release dut.srv_pole_measure_q16;
        force dut.raw_adc_data=adc;
        force dut.real_pole_base=13'sd3196;
        force dut.srv_zero_vel_x101_r=32'sd0;
        reset_path=1; repeat(8) @(negedge clk); reset_path=0;
        repeat(6) adc_tick(3196,0);
        adc_tick(3452,0); adc_tick(3196,0); adc_tick(3196,0);
        adc_tick(2940,0); adc_tick(3196,0); adc_tick(3196,0);
        adc_tick(3452,0); adc_tick(3452,25735); adc_tick(3452,25735);
        $display("PASS median stages align with the existing ADC-to-sample_done pipeline");
        $finish;
    end
    initial begin #10000000; $fatal(1,"timeout"); end
endmodule
