path = "furuta_lqr_ctrl/src/uart_telemetry.v"
with open(path, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()

target = """    // 流水线 1b: 移位乘法器 (Q16 rad/s -> deg/s 0~99)
    wire        dbg_v_neg = dbg_arm_vel_r[31];
    wire [31:0] dbg_v_abs = dbg_v_neg ? (-dbg_arm_vel_r) : dbg_arm_vel_r;
    wire [35:0] dbg_v_x   = {18'd0, dbg_v_abs[17:0]};
    wire [35:0] dbg_v_prod = (dbg_v_x << 13) + (dbg_v_x << 12) + (dbg_v_x << 11) + (dbg_v_x << 8) + (dbg_v_x << 6) + (dbg_v_x << 3) + (dbg_v_x << 2);
    wire [7:0]  dbg_v_deg  = (dbg_v_prod[35:24] > 8'd99) ? 8'd99 : dbg_v_prod[31:24];

    reg [7:0] dbg_v_deg_reg;
    reg       dbg_v_neg_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_v_deg_reg <= 8'd0;
            dbg_v_neg_reg <= 1'b0;
        end else begin
            dbg_v_deg_reg <= dbg_v_deg;
            dbg_v_neg_reg <= dbg_v_neg;
        end
    end"""

replacement = """    // 流水线 1b: 移位乘法器 (打拍断链, 消除 20.25ns 路径违例)
    wire        dbg_v_neg = dbg_arm_vel_r[31];
    wire [31:0] dbg_v_abs = dbg_v_neg ? (-dbg_arm_vel_r) : dbg_arm_vel_r;
    wire [35:0] dbg_v_x   = {18'd0, dbg_v_abs[17:0]};
    reg  [35:0] dbg_v_prod_r;
    reg         dbg_v_neg_p1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_v_prod_r <= 36'd0;
            dbg_v_neg_p1 <= 1'b0;
        end else begin
            dbg_v_prod_r <= (dbg_v_x << 13) + (dbg_v_x << 12) + (dbg_v_x << 11) + (dbg_v_x << 8) + (dbg_v_x << 6) + (dbg_v_x << 3) + (dbg_v_x << 2);
            dbg_v_neg_p1 <= dbg_v_neg;
        end
    end
    wire [7:0]  dbg_v_deg  = (dbg_v_prod_r[35:24] > 8'd99) ? 8'd99 : dbg_v_prod_r[31:24];

    reg [7:0] dbg_v_deg_reg;
    reg       dbg_v_neg_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_v_deg_reg <= 8'd0;
            dbg_v_neg_reg <= 1'b0;
        end else begin
            dbg_v_deg_reg <= dbg_v_deg;
            dbg_v_neg_reg <= dbg_v_neg_p1;
        end
    end"""

assert "wire [35:0] dbg_v_prod =" in text, "dbg_v_prod line not found"
# Replace by finding the section
import re
pattern = r"    wire        dbg_v_neg = dbg_arm_vel_r\[31\];.*?dbg_v_neg_reg <= dbg_v_neg;\s+end\s+end"
sub_res = re.sub(pattern, replacement.strip(), text, flags=re.S)
assert sub_res != text, "regex substitution failed"

with open(path, "w", encoding="utf-8") as f:
    f.write(sub_res)

print("Applied uart_telemetry pipeline register successfully!")
