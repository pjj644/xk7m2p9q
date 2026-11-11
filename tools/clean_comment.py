path = "furuta_lqr_ctrl/src/j280_hw_top.v"
with open(path, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()

target = "localparam signed [31:0] SRV_DZ_MAX_N   = 32'sd24;      // 恢复 24 码全量回拉权限，提供 66 PWM 充足折返力矩       // 严格限幅在 8 码以内，彻底消除 -24 码造成的 64° 伪平衡卡死！"
replacement = "localparam signed [31:0] SRV_DZ_MAX_N   = 32'sd24;      // 恢复 24 码回拉权限 (66 PWM 折返力矩，克服 pk4 阻尼)"
assert target in text, "target not found"
text = text.replace(target, replacement, 1)

with open(path, "w", encoding="utf-8") as f:
    f.write(text)
