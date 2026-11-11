path = "furuta_lqr_ctrl/src/j280_hw_top.v"
with open(path, "r", encoding="utf-8") as f:
    text = f.read()

target = """    wire signed [12:0] real_pole_base = ({1'b0, zero_offset_reg}) + ({{6{zero_adapt_off[6]}}, zero_adapt_off});
    wire signed [12:0] real_pole_err  = ({1'b0, raw_adc_data}) - real_pole_base;
    wire signed [31:0] real_theta_rad_q16 = ($signed({{19{real_pole_err[12]}}, real_pole_err}) * 32'sd411775) >>> 12;"""

replacement = """    wire signed [12:0] real_pole_base = ({1'b0, zero_offset_reg}) + ({{6{zero_adapt_off[6]}}, zero_adapt_off});
    wire signed [12:0] real_pole_err  = ({1'b0, raw_adc_data}) - real_pole_base;
    // 插入打拍寄存器斩断 24.3ns 长乘法组合路径，确保 50MHz 时钟约束下零 Setup 违例 (Fmax >= 50MHz)
    reg signed [31:0] real_theta_rad_q16;
    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n)
            real_theta_rad_q16 <= 32'sd0;
        else
            real_theta_rad_q16 <= ($signed({{19{real_pole_err[12]}}, real_pole_err}) * 32'sd411775) >>> 12;
    end"""

assert target in text, "target not found"
text = text.replace(target, replacement, 1)

with open(path, "w", encoding="utf-8") as f:
    f.write(text)

print("Pipelined register added for real_theta_rad_q16 successfully!")
