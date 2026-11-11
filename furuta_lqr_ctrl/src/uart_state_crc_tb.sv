`timescale 1ns/1ps
module uart_state_crc_tb;
    reg clk=0; always #10 clk=~clk;
    reg rst_n=0, query=0;
    reg [1631:0] payload=1632'h12345678;
    reg [1695:0] expected_image;
    reg previous_byte=0;
    integer frames=0, i, j, value, received_crc, trial;
    reg [15:0] crc;
    reg [7:0] byte_value;
    reg [7:0] line [0:438];
    integer line_length=0;
    uart_telemetry #(.CLK_FREQ_HZ(1000000), .UART_BAUD(250000), .REFRESH_RATE_HZ(1)) dut(
        .clk(clk), .rst_n(rst_n), .query_state_trigger(query), .board_state_payload(payload),
        .query_params_trigger(1'b0), .query_mode1_trim_trigger(1'b0),
        .fsm_state(2'd0), .motor_en(1'b0), .calib_done(1'b1), .soft_limit_err(1'b0),
        .traj_mode(2'd0), .raw_adc(12'd940), .zero_offset(12'd3196),
        .theta_err_q16(32'sd0), .alpha_rad_q16(32'sd0), .pulse_count(32'sd0),
        .pwm_duty(16'sd0), .key_sw_raw(4'hf),
        .pwm_k1(16'sd0), .pwm_k2(16'sd0), .pwm_k3(16'sd0), .pwm_k4(16'sd0));
    function automatic integer hex_value(input byte c);
        if(c>="0" && c<="9") hex_value=c-"0";
        else if(c>="A" && c<="F") hex_value=c-"A"+10;
        else begin $fatal(1,"Invalid hex byte %h",c); hex_value=0; end
    endfunction
    always @(posedge clk) if(rst_n) begin
        // Change all data throughout CRC calculation and transmission.
        payload <= {payload[1599:0],payload[1631:1600]^32'h9e3779b9} + 1632'd1;
        if(dut.state==4'd14)
            expected_image <= {32'h00020035,dut.snapshot_seq+32'd1,payload};
    end
    always @(negedge clk) begin
        if(rst_n && dut.snapshot_sending && dut.byte_sending && !previous_byte) begin
            line[line_length]=dut.tx_shift[8:1];
            line_length=line_length+1;
            if(dut.tx_shift[8:1]==8'h0a) begin
                if(line_length!=439 || {line[0],line[1],line[2],line[3],line[4],line[5],line[6],line[7]}!="[STATE] " || line[432]!="*")
                    $fatal(1,"Snapshot framing incorrect, length %0d",line_length);
                crc=16'hffff;
                for(i=0;i<212;i=i+1) begin
                    value=hex_value(line[8+i*2])*16+hex_value(line[9+i*2]);
                    byte_value=value;
                    if(byte_value!==expected_image[1695-i*8 -:8])
                        $fatal(1,"Snapshot changed after capture, byte %0d",i);
                    for(j=7;j>=0;j=j-1)
                        crc={crc[14:0],1'b0} ^ ((crc[15]^byte_value[j])?16'h1021:16'd0);
                end
                received_crc=0;
                for(i=433;i<437;i=i+1) received_crc=received_crc*16+hex_value(line[i]);
                if(crc!==received_crc[15:0]) $fatal(1,"CRC expected %h got %h",crc,received_crc);
                frames=frames+1;line_length=0;
            end
        end
        previous_byte=dut.byte_sending;
    end
    initial begin
        repeat(8) @(negedge clk);rst_n=1;
        for(trial=1;trial<=3;trial=trial+1) begin
            repeat(8) @(negedge clk);query=1;@(negedge clk);query=0;
            wait(frames==trial);wait(!dut.tx_busy);
        end
        if(frames!=3) $fatal(1,"Missing frames");
        $display("PASS 3 complete v2 state frames: atomic changing payload, byte order and CRC");
        $finish;
    end
    initial begin #10000000;$fatal(1,"Timeout");end
endmodule
