import os

path = 'furuta_lqr_ctrl/src/j280_hw_top.v'
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

old_code = """    wire signed [12:0] srv_dz_body  = (srv_ev_a < SRV_D_LO_Q16) ? 13'sd0 :
                                      (srv_ev_p4[31] ? -srv_dz_mag[12:0] : srv_dz_mag[12:0]);"""

new_code = """    // 物理极性确认 (2026-10-28 g15 实测铁证):
    // servo_zero_bias < 0 -> zero_eff < 3196 -> theta_err > 0 -> pwm_duty > 0 -> 转臂正向加速 (向 +45° 冲)
    // servo_zero_bias > 0 -> zero_eff > 3196 -> theta_err < 0 -> pwm_duty < 0 -> 转臂负向加速 (向 0° 退)
    // 故当 ev > 0 (v_des > v, 需要正向加速) 时, 必须输出 负偏置 (-srv_dz_mag); 反刹时输出 正偏置 (+srv_dz_mag)
    wire signed [12:0] srv_dz_body  = (srv_ev_a < SRV_D_LO_Q16) ? 13'sd0 :
                                      (srv_ev_p4[31] ? srv_dz_mag[12:0] : -srv_dz_mag[12:0]);"""

old_trim = """        } else if (!is_servo_mode || fsm_state != 2'd2) begin
            srv_z_trim   <= (traj_mode == 2'd2) ? -13'sd6 : (traj_mode == 2'd1 ? 13'sd6 : 13'sd0);
            srv_trim_div <= 8'd0;
        end else if (sample_done) begin
            if (srv_ae_p1 <= 32'd40 && srv_ev_a <= SRV_D_BIG_Q16) begin
                if (srv_trim_div >= 8'd255) begin
                    srv_trim_div <= 8'd0;
                    if (srv_pe_p1 < -32'sd3) begin
                        if (srv_z_trim < 13'sd12)
                            srv_z_trim <= srv_z_trim + 13'sd1;
                    end else if (srv_pe_p1 > 32'sd3) begin
                        if (srv_z_trim > -13'sd12)
                            srv_z_trim <= srv_z_trim - 13'sd1;
                    end
                end else begin
                    srv_trim_div <= srv_trim_div + 8'd1;
                end
            end else begin
                srv_trim_div <= 8'd0;
            end
        end"""

new_trim = """        } else if (!is_servo_mode || fsm_state != 2'd2) begin
            // 极性校准: Mode 1 向 +45° 推进需要负偏置 (-6 码); Mode 2 向 -45° 推进需要正偏置 (+6 码)
            srv_z_trim   <= (traj_mode == 2'd2) ? 13'sd6 : (traj_mode == 2'd1 ? -13'sd6 : 13'sd0);
            srv_trim_div <= 8'd0;
        end else if (sample_done) begin
            if (srv_ae_p1 <= 32'd40 && srv_ev_a <= SRV_D_BIG_Q16) begin
                if (srv_trim_div >= 8'd255) begin
                    srv_trim_div <= 8'd0;
                    // pe < -3 (转臂未到达 45°, 误差为负, 需要更多正推力 -> trim 需更负)
                    if (srv_pe_p1 < -32'sd3) begin
                        if (srv_z_trim > -13'sd12)
                            srv_z_trim <= srv_z_trim - 13'sd1;
                    end else if (srv_pe_p1 > 32'sd3) begin
                        // pe > +3 (转臂冲过 45°, 需要负拉力 -> trim 需更正)
                        if (srv_z_trim < 13'sd12)
                            srv_z_trim <= srv_z_trim + 13'sd1;
                    end
                end else begin
                    srv_trim_div <= srv_trim_div + 8'd1;
                end
            end else begin
                srv_trim_div <= 8'd0;
            end
        end"""

content_norm = content.replace('\r\n', '\n')
old_code_norm = old_code.replace('\r\n', '\n')
new_code_norm = new_code.replace('\r\n', '\n')
old_trim_norm = old_trim.replace('\r\n', '\n')
new_trim_norm = new_trim.replace('\r\n', '\n')

assert old_code_norm in content_norm, 'old_code not found'
assert old_trim_norm in content_norm, 'old_trim not found'

content_norm = content_norm.replace(old_code_norm, new_code_norm, 1)
content_norm = content_norm.replace(old_trim_norm, new_trim_norm, 1)

content_final = content_norm.replace('\n', '\r\n')
with open(path, 'wb') as f:
    f.write(content_final.encode('utf-8'))
print('Successfully fixed polarity in j280_hw_top.v')
