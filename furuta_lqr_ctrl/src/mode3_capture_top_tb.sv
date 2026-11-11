`timescale 1ns/1ps
// Exercise the real top-level feedback path with injected capture/feedback.
// This is a digital sequencing test, not a mechanical stability simulation.
module mode3_capture_top_tb;
 reg clk=0; always #10 clk=~clk;
 reg rst_n=0,calc=0,sync=0,trig=0,live_pulse=0;
 reg [1:0] mode=0,fsm=0;
 reg motor=0;
 reg signed [31:0] position=0,pulses=0,live=0,offset=0;
 j280_hw_top dut(.clk_50m(clk),.rst_n(rst_n),.key_sw(4'b1111),
    .adc_data_in(10'd799),.enc_a(1'b0),.enc_b(1'b0),.uart_rx(1'b1));
 task tick;
  begin @(negedge clk);calc=1;@(negedge clk);calc=0;repeat(60)@(negedge clk);end
 endtask
 initial begin
  force dut.traj_mode=mode;
  force dut.fsm_state=fsm;
  force dut.fsm_motor_active=motor;
  force dut.motor_en_latch=motor;
  force dut.lqr_en=motor;
  force dut.sample_done=calc;
  force dut.traj_sync_pulse=sync;
  force dut.active_target_trig=trig;
  force dut.active_target_alpha_q16=32'sd0;
  force dut.cmd_traj_target_pulse=1'b0;
  force dut.clear_pos_pulse=1'b0;
  force dut.alpha_rad_q16=position;
  force dut.pulse_count=pulses;
  force dut.dalpha_rad_s_q16=32'sd0;
  force dut.theta_err_q16=32'sd0;
  force dut.dtheta_q16=32'sd0;
  force dut.param_mode3_live_q16=live;
  force dut.param_mode3_offset_q16=offset;
  force dut.cmd_mode3_live_pulse=live_pulse;
  repeat(6)@(negedge clk);rst_n=1;tick;
  mode=3;trig=1;tick;trig=0;
  live=13726;offset=4575;live_pulse=1;tick;live_pulse=0;
  repeat(2100)tick;
  if(!dut.mode3_return_pending || dut.mode3_manual_running || dut.mode3_nominal_ref_q16!==0)
   $fatal(1,"Disabled/manual selection bypassed initial return");
  position=60000;pulses=583;fsm=2;motor=1;sync=1;tick;sync=0;
  repeat(10)tick;
  if(!dut.traj_s_active || !dut.mode3_return_pending || dut.mode3_nominal_ref_q16<59000)
   $fatal(1,"Capture did not establish actual-position return");
  repeat(2100)tick;
  if(dut.mode3_nominal_ref_q16!==0 || !dut.mode3_return_pending || dut.active_k3!==-7200 || dut.lqr_alpha_err_q16==0)
   $fatal(1,"Return feedback is not connected: ref=%d pending=%b k3=%d error=%d",dut.mode3_nominal_ref_q16,dut.mode3_return_pending,dut.active_k3,dut.lqr_alpha_err_q16);
  $display("PASS return reference enters position feedback with K3=-7200 while manual target waits");
  position=1190;pulses=12;repeat(650)tick;
  if(dut.mode3_return_pending || !dut.mode3_manual_running || dut.mode3_live_reference_q16!==3569 || (dut.alpha_ref_eff_r<4758 || dut.alpha_ref_eff_r>4759) || dut.srv_target_pulses!==46)
   $fatal(1,"Manual target failed after return: pending=%b ref=%d executed=%d counts=%d",dut.mode3_return_pending,dut.mode3_live_reference_q16,dut.alpha_ref_eff_r,dut.srv_target_pulses);
  $display("PASS queued 12deg target +4deg offset executes only after physical return gate");
  live=-13726;live_pulse=1;tick;live_pulse=0;repeat(650)tick;
  if((dut.alpha_ref_eff_r< -2380 || dut.alpha_ref_eff_r> -2379) || dut.active_k3!==-7200)
   $fatal(1,"Running manual update reset feedback or failed signed target");
  $display("PASS running negative manual update keeps position feedback active");
  mode=0;sync=1;tick;sync=0;repeat(6)tick;
  if(dut.mode3_return_pending || dut.alpha_ref_eff_r!==dut.alpha_ref_q16 || dut.active_k3!==-600)
   $fatal(1,"Mode0 isolation failed");
  $display("PASS Mode0 reference/K3 selection remains isolated");
  $finish;
 end
 initial begin #100000000;$fatal(1,"Timeout");end
endmodule
