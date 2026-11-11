"""Install isolated Mode 2 capture into the authoritative RTL."""
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'furuta_lqr_ctrl/src'
def replace(p, a, b):
    s = p.read_text(encoding='utf-8')
    assert s.count(a) == 1, (p, a[:80], s.count(a))
    p.write_text(s.replace(a, b), encoding='utf-8')

p = root / 'uart_cmd_rx.v'
replace(p, '    output reg                    cmd_query_state_pulse,',
        '    output reg cmd_mode2_capture_pulse, // D: capture; no motor side effects\n'
        '    output reg cmd_mode2_predict_pulse, // J: Mode 2 predictor comparison\n'
        '    output reg                    cmd_query_state_pulse,')
s = p.read_text(encoding='utf-8')
s = s.replace("            cmd_query_state_pulse    <= 1'b0;", "            cmd_query_state_pulse    <= 1'b0;\n            cmd_mode2_capture_pulse <= 1'b0;\n            cmd_mode2_predict_pulse <= 1'b0;")
assert s.count("cmd_mode2_capture_pulse <= 1'b0;") == 2
p.write_text(s, encoding='utf-8')
replace(p, "                        end else if (rx_byte == 8'h56 || rx_byte == 8'h76) begin", "                        end else if (rx_byte == 8'h44 || rx_byte == 8'h64) begin\n                            cmd_mode2_capture_pulse <= 1'b1;\n                        end else if (rx_byte == 8'h4A || rx_byte == 8'h6A) begin\n                            cmd_mode2_predict_pulse <= 1'b1;\n                        end else if (rx_byte == 8'h56 || rx_byte == 8'h76) begin")
p = root / 'j280_hw_top.v'
replace(p, '    wire [31:0] state_query_seq;', '    wire cmd_mode2_capture_pulse, cmd_mode2_predict_pulse;\n    wire [31:0] state_query_seq;')
replace(p, '        .state_query_seq         (state_query_seq),', '        .state_query_seq         (state_query_seq),\n        .cmd_mode2_capture_pulse(cmd_mode2_capture_pulse),\n        .cmd_mode2_predict_pulse(cmd_mode2_predict_pulse),')
replace(p, '    uart_telemetry #(\n', '''    // Samples describe state and applied command immediately BEFORE the 1ms
    // update. Index/time allow causal alignment without the deferred STATE CRC.
    wire telemetry_uart_tx, mode2_diag_tx, mode2_diag_dumping;
    wire [383:0] mode2_diag_record = {
        state_uptime_ms, pulse_count,
        {4'd0,zero_eff,4'd0,raw_adc_data},
        srv_theta_fit_err, dtheta_servo_q16,
        dalpha_rad_s_q16, lqr_dalpha_servo,
        mode2_applied_target_q16,
        lqr_pwm_k1,lqr_pwm_k2,lqr_pwm_k3,lqr_pwm_k4,
        final_pwm_duty,active_motor_pwm_reg,
        8'd0,srv_telemetry_flags,mode2_fric_weight_r[8:0],mode2_fric_reversal_allowance,1'b0
    };
    mode2_capture_uart u_mode2_capture(
        .clk(clk_50m),.rst_n(rst_n),.sample(sample_done),
        .request(cmd_mode2_capture_pulse && (traj_mode == 2'd2)),
        .running(mode2_balancing),.stopped(!motor_en_latch),
        .record_in(mode2_diag_record),.dumping(mode2_diag_dumping),.tx(mode2_diag_tx));
    assign uart_tx = mode2_diag_dumping ? mode2_diag_tx : telemetry_uart_tx;

    uart_telemetry #(
''')
replace(p, '        .uart_tx              (uart_tx)', '        .uart_tx              (telemetry_uart_tx)')

module = r'''

// Read-only Mode 2, 2048 x 1ms records. Dump ONLY after motor disable.
// ASCII rows: LF D2/DE SP index(4 hex) SP payload(96 hex) CR LF.
// DE carries the record count, not a sample. No command can start the motor.
module mode2_capture_uart(input wire clk,rst_n,sample,request,running,stopped,
    input wire [383:0] record_in,output wire dumping,output reg tx);
    reg [383:0] mem [0:2047];
    reg [11:0] count, read_index;
    reg [2:0] state;
    reg [383:0] mem_out, image;
    reg [6:0] pos;
    reg [15:0] baud;
    reg [3:0] bits_left;
    reg [9:0] serial_bits;
    reg byte_active;
    reg [7:0] character;
    wire terminal_row = read_index == count;
    assign dumping = state >= 3;
    function [7:0] hexchar(input [3:0] n);
        hexchar = n < 10 ? 8'd48+n : 8'd55+n;
    endfunction
    always @(posedge clk) mem_out <= mem[read_index[10:0]];
    always @(*) begin
        character=8'd32;
        case(pos)
            0:character=10;
            1:character="D";
            2:character=terminal_row ? "E" : "2";
            3:character=" ";
            4:character="0";
            5:character=hexchar(read_index[11:8]);
            6:character=hexchar(read_index[7:4]);
            7:character=hexchar(read_index[3:0]);
            8:character=" ";
            105:character=13;
            106:character=10;
            default:character=hexchar(image[383:380]);
        endcase
    end
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=0;count<=0;read_index<=0;image<=0;pos<=0;
            tx<=1;baud<=0;bits_left<=0;serial_bits<=10'h3ff;byte_active<=0;
        end else begin
            case(state)
                0:if(request && running) begin count<=0;state<=1;end
                1:if(sample) begin
                    if(running) begin
                        mem[count[10:0]]<=record_in;count<=count+1'b1;
                        if(count==2047) state<=2;
                    end else state<=2;
                end
                2:if(stopped) begin read_index<=0;state<=3;end
                3:state<=4; // synchronous RAM read latency
                4:begin image<=terminal_row ? 384'd0 : mem_out;pos<=0;state<=5;end
                5:if(!byte_active) begin
                    serial_bits<={1'b1,character,1'b0};bits_left<=10;
                    baud<=0;byte_active<=1;
                    if(pos>=9 && pos<105) image<={image[379:0],4'd0};
                end
            endcase
            if(byte_active) begin
                if(baud==433) begin
                    baud<=0;tx<=serial_bits[0];serial_bits<={1'b1,serial_bits[9:1]};
                    bits_left<=bits_left-1'b1;
                    if(bits_left==1) begin
                        byte_active<=0;
                        if(pos==106) begin
                            if(terminal_row) state<=0;
                            else begin read_index<=read_index+1'b1;state<=3;end
                        end else pos<=pos+1'b1;
                    end
                end else baud<=baud+1'b1;
            end
        end
    end
endmodule
'''
with p.open('a',encoding='utf-8') as f: f.write(module)
print('Installed Mode 2 capture; controller unchanged')
