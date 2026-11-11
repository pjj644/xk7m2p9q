`timescale 1ns/1ps
// Control-tick test, no mechanical plant: capture must not erase return-to-zero.
module mode3_capture_tb;
 reg clk=0; always #10 clk=~clk;
 reg rst_n=0,calc=0,sync=0,trig=0,ready=0;
 reg [1:0] mode=0;
 reg signed [31:0] position=0;
 wire signed [31:0] refpos,refvel,theta;
 wire signed [15:0] pwm;
 wire active,sine,ramped;
 traj_gen dut(.clk(clk),.rst_n(rst_n),.calc_en(calc),.sync_phase(sync),
   .mode_sel(mode),.alpha_catch_q16(position),.target_alpha_q16(32'sd0),
   .sine_amplitude_q16(32'sd7435),.target_trig(trig),.rebase_en(1'b0),
   .sine_start_ready(ready),.alpha_ref_q16(refpos),.dalpha_ref_q16(refvel),
   .theta_ref_ff_q16(theta),.pwm_ff_duty(pwm),.s_active_out(active),
   .sine_active_out(sine),.sine_ramp_done_out(ramped));
 task tick;
  begin @(negedge clk);calc=1;@(negedge clk);calc=0;repeat(14) @(negedge clk);end
 endtask
 task reset;
  begin rst_n=0;mode=0;ready=0;sync=0;trig=0;position=0;repeat(4) @(negedge clk);rst_n=1;tick;end
 endtask
 task capture;
  begin @(negedge clk);sync=1;@(negedge clk);sync=0;tick;end
 endtask
 initial begin
  reset;
  mode=2;trig=1;tick;trig=0;repeat(4)tick;
  position=60000;capture;
  if(!active || dut.s_target_pos_q16!==0 || dut.s_step_cnt>=2048)
   $fatal(1,"PRESELECTED MODE3: capture erased return-to-zero (active=%b target=%d)",active,dut.s_target_pos_q16);
  repeat(2100)tick;
  if(refpos!==0 || sine) $fatal(1,"Return endpoint or start gate incorrect");
  ready=1;repeat(8)tick;
  if(!sine) $fatal(1,"Sine failed to follow return");
  repeat(520)tick;
  if(!ramped) $fatal(1,"Sine envelope failed");
  position=-42000;ready=0;capture;
  if(!active || sine) $fatal(1,"Recapture must restart return");
  repeat(2100)tick;
  if(refpos!==0 || sine) $fatal(1,"Negative-side return failed");
  $display("PASS preselected Mode3 capture, return, sine gate, envelope, recapture");
  reset;position=60000;capture;
  if(active || refpos!==60000) $fatal(1,"Mode0 capture behavior changed");
  mode=2;trig=1;tick;trig=0;repeat(2100)tick;
  if(refpos!==0 || active || sine) $fatal(1,"Post-capture mode selection failed");
  $display("PASS Mode0 capture and post-capture Mode3 selection");
  $finish;
 end
 initial begin #10000000;$fatal(1,"Timeout");end
endmodule
