"""Generate a bounded one-move predictive correction from measured-loop model."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
model=json.loads((root/'scratch/mode2_control/predict_closed_loop_model_20261104.json').read_text())
scale=180/np.pi/65536
native=np.array([scale/.26,scale,scale/.26,scale]*2+[1.])
coefs=[];biases=[]
coefs.append(np.r_[np.array(model['predictive_gain'])*native,0])
biases.append(model['predictive_constant'])
for f in model['forecasts']:
    coefs.append(np.r_[np.array(f['p'])*native,f['g']]/scale)
    biases.append(f['d']/scale)
fixed=np.rint(np.array(coefs)*2**20).astype(np.int64)
assert np.max(np.abs(fixed))<2**31
rom='\n'.join(f"            6'd{i}: coefficient = {'-' if v<0 else ''}32'sd{abs(v)};" for i,v in enumerate(fixed.ravel()))
bias='\n'.join(f"            2'd{i}: bias_value = {'-' if v<0 else ''}64'sd{abs(round(v*2**20))};" for i,v in enumerate(biases))
text=r'''// Generated from two independent 1ms hardware captures. No extra DSPs.
// One constant future additive input minimizes normalized four-state error
// over 3 x 10ms, input magnitude and input change. Nominal LQR stays live.
// Integer candidates: +/-16 PWM, at most 8 PWM change per 10ms plan.
// Each candidate must keep predicted pole within 1.25deg; the remaining
// 1.75deg of the 3deg goal is an EMPIRICAL prediction margin, not a proof.
module mode2_predictive_trim(input wire clk,rst_n,sample,running,enabled,eligible,
    input wire signed [31:0] arm_error,pole_angle,arm_velocity,pole_velocity,
    input wire signed [7:0] applied_extra,
    output reg signed [7:0] goal, output reg signed [7:0] correction);
    function signed [31:0] coefficient(input [5:0] address);
        begin case(address)
@ROM@
            default:coefficient=0;
        endcase end
    endfunction
    function signed [63:0] bias_value(input [1:0] stage);
        begin case(stage)
@BIAS@
            default:bias_value=0;
        endcase end
    endfunction
    reg signed [31:0] h0[0:9],h1[0:9],h2[0:9],h3[0:9];
    reg signed [7:0] he[0:9];
    reg signed [11:0] extra_sum;
    reg signed [31:0] feature[0:8];
    reg [3:0] divider;
    reg [2:0] state;
    reg [1:0] stage;
    reg [3:0] term;
    reg [5:0] bit_index;
    reg [31:0] multiplier_bits;
    reg signed [63:0] multiplicand,product,accumulator;
    reg signed [7:0] candidate,low_bound,high_bound,unconstrained,best;
    reg [8:0] best_distance;
    reg candidate_ok,best_valid;
    integer i;
    wire signed [31:0] c = coefficient(stage*6'd10+{2'd0,term});
    wire signed [31:0] datum = (term==9) ? {{24{candidate[7]}},candidate} : feature[term];
    wire signed [63:0] result_value = accumulator >>> 20;
    wire pole_ok = result_value>=-64'sd1430 && result_value<=64'sd1430;
    wire signed [8:0] distance_signed = $signed({candidate[7],candidate})-$signed({unconstrained[7],unconstrained});
    wire [8:0] distance = distance_signed[8] ? -distance_signed : distance_signed;
    wire choose_current = candidate_ok && pole_ok && (!best_valid || distance<best_distance);
    wire signed [8:0] low_request = $signed({applied_extra[7],applied_extra})-9'sd8;
    wire signed [8:0] high_request = $signed({applied_extra[7],applied_extra})+9'sd8;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            goal<=0;correction<=0;divider<=0;state<=0;stage<=0;term<=0;
            bit_index<=0;multiplier_bits<=0;multiplicand<=0;product<=0;accumulator<=0;
            candidate<=0;low_bound<=0;high_bound<=0;unconstrained<=0;best<=0;
            best_distance<=9'd511;candidate_ok<=0;best_valid<=0;extra_sum<=0;
            for(i=0;i<10;i=i+1) begin h0[i]<=0;h1[i]<=0;h2[i]<=0;h3[i]<=0;he[i]<=0;end
            for(i=0;i<9;i=i+1) feature[i]<=0;
        end else if(!running) begin
            goal<=0;correction<=0;divider<=0;state<=0;extra_sum<=0;
            for(i=0;i<10;i=i+1) begin h0[i]<=0;h1[i]<=0;h2[i]<=0;h3[i]<=0;he[i]<=0;end
        end else begin
            if(sample) begin
                h0[0]<=arm_error;h1[0]<=pole_angle;h2[0]<=arm_velocity;h3[0]<=pole_velocity;he[0]<=applied_extra;
                for(i=1;i<10;i=i+1) begin
                    h0[i]<=h0[i-1];h1[i]<=h1[i-1];h2[i]<=h2[i-1];h3[i]<=h3[i-1];he[i]<=he[i-1];
                end
                extra_sum<=extra_sum+{{4{applied_extra[7]}},applied_extra}-{{4{he[9][7]}},he[9]};
                if(!enabled || !eligible) begin goal<=0;state<=0;end
                if(correction<goal) correction<=correction+8'sd2;
                else if(correction>goal) correction<=correction-8'sd2;
                // Goals can be odd integers. Saturate the final 1 PWM step.
                if(correction==goal-8'sd1 || correction==goal+8'sd1) correction<=goal;
                if(divider==9) begin
                    divider<=0;
                    if(enabled && eligible && state==0) begin
                        feature[0]<=arm_error;feature[1]<=pole_angle;feature[2]<=arm_velocity;feature[3]<=pole_velocity;
                        feature[4]<=h0[9];feature[5]<=h1[9];feature[6]<=h2[9];feature[7]<=h3[9];
                        feature[8]<=$signed(extra_sum)/12'sd10;
                        low_bound<=low_request < -9'sd16 ? -8'sd16 : low_request[7:0];
                        high_bound<=high_request > 9'sd16 ? 8'sd16 : high_request[7:0];
                        stage<=0;state<=1;candidate<=0;best_valid<=0;best_distance<=511;
                    end
                end else divider<=divider+1'b1;
            end
            case(state)
                1:begin accumulator<=bias_value(stage);term<=0;state<=2;end
                2:begin
                    multiplier_bits<=c[31] ? -c : c;
                    multiplicand<=c[31] ? -$signed({{32{datum[31]}},datum}) : $signed({{32{datum[31]}},datum});
                    product<=0;bit_index<=0;state<=3;
                end
                3:begin
                    if(multiplier_bits[0]) product<=product+multiplicand;
                    multiplicand<=multiplicand<<<1;multiplier_bits<=multiplier_bits>>1;
                    if(bit_index==31) state<=4;else bit_index<=bit_index+1'b1;
                end
                4:begin
                    accumulator<=accumulator+product;
                    if(term==9) state<=5;else begin term<=term+1'b1;state<=2;end
                end
                5:begin
                    if(stage==0) begin
                        unconstrained<=result_value>64'sd16 ? 8'sd16 : (result_value < -64'sd16 ? -8'sd16 : result_value[7:0]);
                        candidate<=low_bound;candidate_ok<=1;stage<=1;state<=1;
                    end else if(stage<3) begin
                        if(!pole_ok) candidate_ok<=0;
                        stage<=stage+1'b1;state<=1;
                    end else begin
                        if(choose_current) begin best<=candidate;best_valid<=1;best_distance<=distance;end
                        if(candidate==high_bound) begin
                            goal<=choose_current ? candidate : (best_valid ? best : 8'sd0);
                            state<=0;
                        end else begin candidate<=candidate+1'b1;candidate_ok<=1;stage<=1;state<=1;end
                    end
                end
            endcase
            // An eligibility loss cancels a plan before it can be applied.
            if(!enabled || !eligible) begin goal<=0;state<=0;end
        end
    end
endmodule
'''.replace('@ROM@',rom).replace('@BIAS@',bias)
out=root/'furuta_lqr_ctrl/src/mode2_predictive_trim.v'
out.write_text(text,encoding='utf8')
print('Generated',out,'coefficients max',np.max(abs(fixed)))
