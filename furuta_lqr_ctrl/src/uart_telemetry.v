// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一 (J280 姿态控制系统)
// 模块名称: uart_telemetry
// 功能描述: 硬件调试串口遥测与参数查询回显模块 (115200 bps, 8-N-1)
//           支持双模式输出:
//           1. 周期性全状态物理级遥测帧 (20Hz / 50ms):
//              包含 FSM状态、按键、ADC码值、零位标定、摆杆角、转臂角、脉冲、
//              总输出PWM，以及 4 项 LQR 状态反馈瞬时 PWM 控制分量 (PK1~PK4)。
//              格式:
//              S=0 EN=0 CA=0 LM=0 K=1111 | ADC=2048 ZR=2048 | TH=+180 AL=+000 | PLS=+00000 PWM=+0000 | PK1=+0000 PK2=+0000 PK3=+0000 PK4=+0000\r\n
//
//           2. 动态参数查询即时回显 ('P' / '?' 指令触发):
//              以标准 ASCII 键值对格式回显当前生效的 6 项控制增益与零位物理寄存器值。
//              格式:
//              [PARAMS] K1=-12000 K2=-500 K3=-2400 K4_MIN=-600 K4_MAX=-3200 KICK=857222 ZERO=3200\r\n
// =============================================================================

module uart_telemetry #(
    parameter integer CLK_FREQ_HZ     = 50_000_000,
    parameter integer UART_BAUD       = 115_200,
    parameter integer REFRESH_RATE_HZ = 20          // 20Hz 发送频率 (每 50ms 发送一帧)
)(
    input  wire                   clk,
    input  wire                   rst_n,

    // 核心监控状态信号
    input  wire [1:0]             fsm_state,        // 0: HANGING, 1: SWINGUP, 2: BALANCE, 3: PROTECT
    input  wire                   motor_en,         // 电机使能锁存
    input  wire                   calib_done,       // 零位标定完成标志
    input  wire                   soft_limit_err,   // 软限位错误标志
    input  wire [1:0]             traj_mode,        // 轨迹模式 (0~3)
    input  wire [11:0]            raw_adc,          // 原始 12 位 ADC 采样值
    input  wire [11:0]            zero_offset,      // 垂直零位偏移值
    input  wire signed [31:0]     theta_err_q16,    // 摆杆偏角 (Q12.16)
    input  wire signed [31:0]     alpha_rad_q16,    // 转臂偏角 (Q12.16)
    input  wire signed [31:0]     pulse_count,      // 编码器绝对脉冲计数值
    input  wire signed [15:0]     pwm_duty,         // 电机最终输出占空比
    input  wire [3:0]             key_sw_raw,       // 板载 4 位按键当前原始电平 (低有效)

    // 4 项 LQR 状态反馈瞬时 PWM 控制分量输入 (signed [15:0])
    input  wire signed [15:0]     pwm_k1,           // 摆杆倾角恢复分量
    input  wire signed [15:0]     pwm_k2,           // 摆杆速度阻尼分量
    input  wire signed [15:0]     pwm_k3,           // 转臂位置回拉分量
    input  wire signed [15:0]     pwm_k4,           // 转臂速度刹车分量

    // 伺服调试扩展信号 (Mode 1/2 白盒监控)
    input  wire [7:0]             dbg_flags,        // [5]=traj_s_active, [4]=srv_allow_pos_fric, [3]=srv_gliding_to_tgt, [2]=stall_dalpha_mute, [1]=srv_locked, [0]=srv_arrived
    input  wire signed [12:0]     dbg_dz_body,      // 目标期望偏置 (例如 -32 ~ +31)
    input  wire signed [12:0]     dbg_dz_taper,     // 渐变限幅 (0 ~ 15)
    input  wire signed [31:0]     dbg_arm_vel,      // 转臂角速度 Q16 rad/s

    // 参数查询与即时回显交互接口
    input  wire                   query_state_trigger,
    input  wire [1631:0]          board_state_payload,
    input  wire                   query_params_trigger, // 来自 uart_cmd_rx 的单拍查询脉冲 ('P'/'?')
    input  wire                   query_mode1_trim_trigger,
    input  wire signed [7:0]      mode1_trim_requested,
    input  wire signed [7:0]      mode1_trim_applied,
    input  wire signed [17:0]     param_k1,
    input  wire signed [17:0]     param_k2,
    input  wire signed [17:0]     param_k3,
    input  wire signed [17:0]     param_k4_min,
    input  wire signed [17:0]     param_k4_max,
    input  wire signed [31:0]     param_kick_acc,

    // 物理 UART 输出
    output reg                    uart_tx
);

    // -------------------------------------------------------------------------
    // 1. 定时发送节拍发生器 (每 50ms 触发一次发送)
    // -------------------------------------------------------------------------
    localparam integer TIMER_50MS_LIMIT = CLK_FREQ_HZ / REFRESH_RATE_HZ;
    reg [23:0] tick_cnt;
    reg        send_trigger;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tick_cnt     <= 24'd0;
            send_trigger <= 1'b0;
        end else if (tick_cnt >= TIMER_50MS_LIMIT - 1) begin
            tick_cnt     <= 24'd0;
            send_trigger <= 1'b1;
        end else begin
            tick_cnt     <= tick_cnt + 1'b1;
            send_trigger <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 2. 数值预处理与角度/绝对值换算
    // -------------------------------------------------------------------------
    // 摆杆角度換算为度 (0 ~ 180): mag_theta * 14668 >>> 24
    // 采用移位加法 (8192 + 4096 + 2048 + 256 + 64 + 8 + 4) 替代 DSP 硬件乘法器，彻底避免遥测占用稀缺 DSP 资源
    wire        th_neg     = theta_err_q16[31];
    wire [31:0] th_abs_q16 = th_neg ? (-theta_err_q16) : theta_err_q16;
    wire [35:0] th_x       = {18'd0, th_abs_q16[17:0]};
    wire [35:0] th_prod    = (th_x << 13) + (th_x << 12) + (th_x << 11) + (th_x << 8) + (th_x << 6) + (th_x << 3) + (th_x << 2);
    wire [15:0] th_deg     = th_prod[35:24];

    // 转臂角度換算为度 (0 ~ 720): mag_alpha * 14668 >>> 24
    wire        al_neg     = alpha_rad_q16[31];
    wire [31:0] al_abs_q16 = al_neg ? (-alpha_rad_q16) : alpha_rad_q16;
    wire [35:0] al_x       = {18'd0, al_abs_q16[17:0]};
    wire [35:0] al_prod    = (al_x << 13) + (al_x << 12) + (al_x << 11) + (al_x << 8) + (al_x << 6) + (al_x << 3) + (al_x << 2);
    wire [15:0] al_deg     = al_prod[35:24];

    // 插入 1 拍流水打拍寄存器，彻底切断传感器跨模块乘加到 BCD 转换器的组合长路径 (保障 50MHz 时序收敛)
    reg [15:0] th_deg_reg, al_deg_reg;
    reg        th_neg_reg, al_neg_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            th_deg_reg <= 16'd0;
            al_deg_reg <= 16'd0;
            th_neg_reg <= 1'b0;
            al_neg_reg <= 1'b0;
        end else begin
            th_deg_reg <= th_deg;
            al_deg_reg <= al_deg;
            th_neg_reg <= th_neg;
            al_neg_reg <= al_neg;
        end
    end

    // 编码器脉冲绝对值 (0 ~ 32767)
    wire        pls_neg    = pulse_count[31];
    wire [15:0] pls_abs    = pls_neg ? (-pulse_count[15:0]) : pulse_count[15:0];

    // PWM 占空比绝对值 (0 ~ 1000)
    wire        pwm_neg    = pwm_duty[15];
    wire [15:0] pwm_abs    = pwm_neg ? (-pwm_duty) : pwm_duty;

    // 4 项 LQR 状态分量绝对值与符号
    wire        pk1_neg    = pwm_k1[15];
    wire [15:0] pk1_abs    = pk1_neg ? (-pwm_k1) : pwm_k1;

    wire        pk2_neg    = pwm_k2[15];
    wire [15:0] pk2_abs    = pk2_neg ? (-pwm_k2) : pwm_k2;

    wire        pk3_neg    = pwm_k3[15];
    wire [15:0] pk3_abs    = pk3_neg ? (-pwm_k3) : pwm_k3;

    wire        pk4_neg    = pwm_k4[15];
    wire [15:0] pk4_abs    = pk4_neg ? (-pwm_k4) : pwm_k4;

    // 参数查询回显寄存器绝对值与符号
    wire        pk1_param_neg  = param_k1[17];
    wire [15:0] pk1_param_abs  = pk1_param_neg ? (-param_k1[15:0]) : param_k1[15:0];

    wire        pk2_param_neg  = param_k2[17];
    wire [15:0] pk2_param_abs  = pk2_param_neg ? (-param_k2[15:0]) : param_k2[15:0];

    wire        pk3_param_neg  = param_k3[17];
    wire [15:0] pk3_param_abs  = pk3_param_neg ? (-param_k3[15:0]) : param_k3[15:0];

    wire        pk4m_param_neg = param_k4_min[17];
    wire [15:0] pk4m_param_abs = pk4m_param_neg ? (-param_k4_min[15:0]) : param_k4_min[15:0];

    wire        pk4x_param_neg = param_k4_max[17];
    wire [15:0] pk4x_param_abs = pk4x_param_neg ? (-param_k4_max[15:0]) : param_k4_max[15:0];

    wire [19:0] kick_abs       = (param_kick_acc[31]) ? (-param_kick_acc[19:0]) : param_kick_acc[19:0];

    // -------------------------------------------------------------------------
    // 2b. 调试扩展数据换算与辅助函数 (两级流水切断长组合路径，保障 50MHz 时序收敛)
    // -------------------------------------------------------------------------
    function [7:0] hex2ascii(input [3:0] nibble);
        begin
            hex2ascii = (nibble < 4'd10) ? (8'h30 + {4'd0, nibble}) : (8'h41 + {4'd0, nibble} - 8'd10);
        end
    endfunction

    function [15:0] dec2ascii(input [7:0] val);
        reg [7:0] tens, ones;
        begin
            tens = (val >= 8'd90) ? 8'd9 :
                   (val >= 8'd80) ? 8'd8 :
                   (val >= 8'd70) ? 8'd7 :
                   (val >= 8'd60) ? 8'd6 :
                   (val >= 8'd50) ? 8'd5 :
                   (val >= 8'd40) ? 8'd4 :
                   (val >= 8'd30) ? 8'd3 :
                   (val >= 8'd20) ? 8'd2 :
                   (val >= 8'd10) ? 8'd1 : 8'd0;
            ones = val - (tens * 8'd10);
            dec2ascii = {8'h30 + tens, 8'h30 + ones};
        end
    endfunction

    // 流水级 1: 源信号隔离打拍
    reg signed [12:0] dbg_dz_body_r;
    reg signed [12:0] dbg_dz_taper_r;
    reg [7:0]         dbg_flags_r;
    reg signed [31:0] dbg_arm_vel_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_dz_body_r  <= 13'sd0;
            dbg_dz_taper_r <= 13'sd0;
            dbg_flags_r    <= 8'd0;
            dbg_arm_vel_r  <= 32'sd0;
        end else begin
            dbg_dz_body_r  <= dbg_dz_body;
            dbg_dz_taper_r <= dbg_dz_taper;
            dbg_flags_r    <= dbg_flags;
            dbg_arm_vel_r  <= dbg_arm_vel;
        end
    end

    // 流水级 1b: 移位乘法器换算打拍 (Q16 rad/s -> deg/s 0~99)
// 流水线 1b: 移位乘法器 (打拍断链, 消除 20.25ns 路径违例)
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
    end

    // 流水级 2: ASCII 换算打拍 (输入源全部来自已锁存的上一级寄存器)
    wire [12:0] abs_dz_wire = dbg_dz_body_r[12] ? (-dbg_dz_body_r) : dbg_dz_body_r;
    wire [7:0]  dz_val_wire = (abs_dz_wire > 13'd99) ? 8'd99 : abs_dz_wire[7:0];

    wire [12:0] abs_tp_wire = dbg_dz_taper_r[12] ? (-dbg_dz_taper_r) : dbg_dz_taper_r;
    wire [7:0]  tp_val_wire = (abs_tp_wire > 13'd99) ? 8'd99 : abs_tp_wire[7:0];

    reg [7:0]  dbg_flags_reg;
    reg [15:0] dbg_dz_asc_reg;
    reg        dbg_dz_neg_reg;
    reg [15:0] dbg_tp_asc_reg;
    reg [15:0] dbg_v_asc_reg;
    reg        dbg_v_sign_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_flags_reg  <= 8'd0;
            dbg_dz_asc_reg <= 16'd0;
            dbg_dz_neg_reg <= 1'b0;
            dbg_tp_asc_reg <= 16'd0;
            dbg_v_asc_reg  <= 16'd0;
            dbg_v_sign_reg <= 1'b0;
        end else begin
            dbg_flags_reg  <= dbg_flags_r;
            dbg_dz_asc_reg <= dec2ascii(dz_val_wire);
            dbg_dz_neg_reg <= dbg_dz_body_r[12];
            dbg_tp_asc_reg <= dec2ascii(tp_val_wire);
            dbg_v_asc_reg  <= dec2ascii(dbg_v_deg_reg);
            dbg_v_sign_reg <= dbg_v_neg_reg;
        end
    end

    // -------------------------------------------------------------------------
    // 3. 二进制转 BCD 函数 (Double-Dabble, 两级流水)
    // -------------------------------------------------------------------------
    // 原实现把 16 轮迭代塞进单拍，Gowin 实测组合深度 20.36 ns，
    // 在 50 MHz 下产生 45 个 Setup 违例 (实际 Fmax 仅 49.034 MHz)。
    // 现拆成「高 8 位先转、低 8 位再转」两级，每级 8 轮，组合深度减半；
    // 源值在两拍之间用寄存器锁存，保证同一次采样的高/低字节一致。
    // 遥测刷新率仅 20 Hz，多出的 20 ns 转换时间无任何影响。
    function [19:0] dabble8(input [19:0] bcd_in, input [7:0] data);
        integer k;
        reg [19:0] b;
        begin
            b = bcd_in;
            for (k = 0; k < 8; k = k + 1) begin
                if (b[3:0]   >= 4'd5) b[3:0]   = b[3:0]   + 4'd3;
                if (b[7:4]   >= 4'd5) b[7:4]   = b[7:4]   + 4'd3;
                if (b[11:8]  >= 4'd5) b[11:8]  = b[11:8]  + 4'd3;
                if (b[15:12] >= 4'd5) b[15:12] = b[15:12] + 4'd3;
                if (b[19:16] >= 4'd5) b[19:16] = b[19:16] + 4'd3;
                b = {b[18:0], data[7 - k]};
            end
            dabble8 = b;
        end
    endfunction

    // 24 位 BCD 版本 (KICK 20 位参数, 分 8+8+4 三级)
    function [23:0] dabble8_24(input [23:0] bcd_in, input [7:0] data);
        integer k;
        reg [23:0] b;
        begin
            b = bcd_in;
            for (k = 0; k < 8; k = k + 1) begin
                if (b[3:0]   >= 4'd5) b[3:0]   = b[3:0]   + 4'd3;
                if (b[7:4]   >= 4'd5) b[7:4]   = b[7:4]   + 4'd3;
                if (b[11:8]  >= 4'd5) b[11:8]  = b[11:8]  + 4'd3;
                if (b[15:12] >= 4'd5) b[15:12] = b[15:12] + 4'd3;
                if (b[19:16] >= 4'd5) b[19:16] = b[19:16] + 4'd3;
                if (b[23:20] >= 4'd5) b[23:20] = b[23:20] + 4'd3;
                b = {b[22:0], data[7 - k]};
            end
            dabble8_24 = b;
        end
    endfunction

    function [23:0] dabble4_24(input [23:0] bcd_in, input [3:0] data);
        integer k;
        reg [23:0] b;
        begin
            b = bcd_in;
            for (k = 0; k < 4; k = k + 1) begin
                if (b[3:0]   >= 4'd5) b[3:0]   = b[3:0]   + 4'd3;
                if (b[7:4]   >= 4'd5) b[7:4]   = b[7:4]   + 4'd3;
                if (b[11:8]  >= 4'd5) b[11:8]  = b[11:8]  + 4'd3;
                if (b[15:12] >= 4'd5) b[15:12] = b[15:12] + 4'd3;
                if (b[19:16] >= 4'd5) b[19:16] = b[19:16] + 4'd3;
                if (b[23:20] >= 4'd5) b[23:20] = b[23:20] + 4'd3;
                b = {b[22:0], data[3 - k]};
            end
            dabble4_24 = b;
        end
    endfunction

    // 12 位传感器量统一扩展到 16 位，供两级流水取高/低字节
    wire [15:0] adc16 = {4'd0, raw_adc};
    wire [15:0] zr16  = {4'd0, zero_offset};

    // -------------------------------------------------------------------------
    // 4. 字符串帧缓冲区装载与打拍
    // -------------------------------------------------------------------------
    localparam FRAME_LEN = 160; // 周期遥测帧长 128 字节; 参数查询帧长 85 字节 (K4_MIN 4 位)
    reg [7:0] frame_buf [0:FRAME_LEN-1];

    reg [19:0] bcd_adc;
    reg [19:0] bcd_zr;
    reg [19:0] bcd_th;
    reg [19:0] bcd_al;
    reg [19:0] bcd_pls;
    reg [19:0] bcd_pwm;
    reg [19:0] bcd_pk1;
    reg [19:0] bcd_pk2;
    reg [19:0] bcd_pk3;
    reg [19:0] bcd_pk4;

    // 两级流水：源值锁存 + 第一级中间值 (高 8 位已转换)
    reg [15:0] s1_adc, s1_zr, s1_th, s1_al, s1_pls;
    reg [19:0] p1_adc, p1_zr, p1_th, p1_al, p1_pls;
    reg [15:0] s2_pwm, s2_pk1, s2_pk2, s2_pk3, s2_pk4;
    reg [19:0] p2_pwm, p2_pk1, p2_pk2, p2_pk3, p2_pk4;
    reg [15:0] sp_k1, sp_k2, sp_k3, sp_k4m, sp_k4x, sp_zr;
    reg [19:0] pp_k1, pp_k2, pp_k3, pp_k4m, pp_k4x, pp_zr;
    reg [19:0] sp_kick;
    reg [23:0] pp_kick0, pp_kick1;

    // 参数回显专用 BCD 寄存器
    reg [19:0] bcd_param_k1;
    reg [19:0] bcd_param_k2;
    reg [19:0] bcd_param_k3;
    reg [19:0] bcd_param_k4m;
    reg [19:0] bcd_param_k4x;
    reg [23:0] bcd_param_kick;
    reg [19:0] bcd_param_zr;

    reg [8:0] byte_idx;
    reg [8:0] tx_frame_len;
    reg       tx_busy;
    reg       param_query_pending;
    reg       mode1_trim_query_pending;
    wire [7:0] trim_req_abs = mode1_trim_requested[7] ? -mode1_trim_requested : mode1_trim_requested;
    wire [7:0] trim_ap_abs = mode1_trim_applied[7] ? -mode1_trim_applied : mode1_trim_applied;
    // Mode 1 base is 347 counts; +/-50 trim produces 297..397.
    wire signed [8:0] trim_target_delta = 9'sd47 + $signed({mode1_trim_applied[7],mode1_trim_applied});
    wire signed [8:0] trim_wrapped_remainder = trim_target_delta + 9'sd100;
    wire [7:0] trim_target_remainder = trim_target_delta[8] ? trim_wrapped_remainder[7:0] : trim_target_delta[7:0];
    reg [15:0] trim_req_ascii_r, trim_ap_ascii_r, trim_target_ascii_r;
    reg trim_req_neg_r, trim_ap_neg_r;
    reg trim_target_below_300_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            trim_req_ascii_r <= 16'h3030;
            trim_ap_ascii_r <= 16'h3030;
            trim_target_ascii_r <= 16'h3030;
            trim_req_neg_r <= 1'b0;
            trim_ap_neg_r <= 1'b0;
            trim_target_below_300_r <= 1'b0;
        end else begin
            trim_req_ascii_r <= dec2ascii(trim_req_abs);
            trim_ap_ascii_r <= dec2ascii(trim_ap_abs);
            trim_target_ascii_r <= dec2ascii(trim_target_remainder);
            trim_req_neg_r <= mode1_trim_requested[7];
            trim_ap_neg_r <= mode1_trim_applied[7];
            trim_target_below_300_r <= trim_target_delta[8];
        end
    end

    // Version 2 atomic snapshot, ASCII hex + CRC16/CCITT-FALSE.
    // 53 words = 212 bytes; 439 wire bytes at 5Hz. Legacy fields keep their indices.
    localparam SNAP_BITS = 1696;
    localparam SNAP_HEX_END = 432; // prefix 8 + 424 hex chars
    // CRC and transmission consume the same atomic image. Rotate exactly one
    // image length while computing CRC, restoring its original order for TX.
    reg [SNAP_BITS-1:0] snapshot_shift;
    reg [31:0] snapshot_seq;
    reg [15:0] snapshot_crc;
    reg [10:0] snapshot_crc_bit;
    reg snapshot_pending, snapshot_sending, telemetry_pending;
    reg [1:0] snapshot_div;
    reg [7:0] snapshot_ascii;
    wire snapshot_crc_feedback = snapshot_crc[15] ^ snapshot_shift[SNAP_BITS-1];
    always @(*) begin
        snapshot_ascii = 8'h20;
        case (byte_idx)
            9'd0: snapshot_ascii = "[";
            9'd1: snapshot_ascii = "S";
            9'd2: snapshot_ascii = "T";
            9'd3: snapshot_ascii = "A";
            9'd4: snapshot_ascii = "T";
            9'd5: snapshot_ascii = "E";
            9'd6: snapshot_ascii = "]";
            9'd7: snapshot_ascii = " ";
            9'd432: snapshot_ascii = "*";
            9'd433: snapshot_ascii = hex2ascii(snapshot_crc[15:12]);
            9'd434: snapshot_ascii = hex2ascii(snapshot_crc[11:8]);
            9'd435: snapshot_ascii = hex2ascii(snapshot_crc[7:4]);
            9'd436: snapshot_ascii = hex2ascii(snapshot_crc[3:0]);
            9'd437: snapshot_ascii = 8'h0D;
            9'd438: snapshot_ascii = 8'h0A;
            default: snapshot_ascii = hex2ascii(snapshot_shift[SNAP_BITS-1 -: 4]);
        endcase
    end

    // 格式装载与仲裁 FSM
    localparam [3:0] ST_IDLE       = 4'd0;
    localparam [3:0] ST_CONVERT_1  = 4'd1;
    localparam [3:0] ST_CONVERT_2  = 4'd2;
    localparam [3:0] ST_LOAD       = 4'd3;
    localparam [3:0] ST_SEND       = 4'd4;
    localparam [3:0] ST_PCONV_1    = 4'd5;
    localparam [3:0] ST_PCONV_2    = 4'd6;
    localparam [3:0] ST_PLOAD      = 4'd7;
    // 两级 BCD 流水的第二拍状态
    localparam [3:0] ST_CONVERT_1B = 4'd8;
    localparam [3:0] ST_CONVERT_2B = 4'd9;
    localparam [3:0] ST_PCONV_1B   = 4'd10;
    localparam [3:0] ST_PCONV_2B   = 4'd11;
    localparam [3:0] ST_PCONV_2C   = 4'd12;
    localparam [3:0] ST_TLOAD      = 4'd13;
    localparam [3:0] ST_SNAPSHOT   = 4'd14;
    localparam [3:0] ST_SCRC       = 4'd15;

    reg [3:0] state;

    // 单字节 UART 发送控制
    localparam integer BAUD_DIV = CLK_FREQ_HZ / UART_BAUD;
    reg [15:0] baud_cnt;
    reg [3:0]  bit_idx;
    reg [9:0]  tx_shift;
    reg        byte_sending;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            snapshot_shift <= {SNAP_BITS{1'b0}};
            snapshot_seq <= 32'd0;
            snapshot_crc <= 16'hFFFF;
            snapshot_crc_bit <= 11'd0;
            snapshot_pending <= 1'b0;
            snapshot_sending <= 1'b0;
            telemetry_pending <= 1'b0;
            snapshot_div <= 2'd0;
            state               <= ST_IDLE;
            byte_idx            <= 8'd0;
            tx_frame_len        <= 8'd0;
            tx_busy             <= 1'b0;
            param_query_pending <= 1'b0;
            mode1_trim_query_pending <= 1'b0;
            byte_sending        <= 1'b0;
            baud_cnt            <= 16'd0;
            bit_idx             <= 4'd0;
            tx_shift            <= 10'h3FF;
            uart_tx             <= 1'b1;
        end else begin
            // 异步查询请求锁存 (最高即时响应优先级)
            if (query_params_trigger) begin
                param_query_pending <= 1'b1;
            end
            if (query_mode1_trim_trigger)
                mode1_trim_query_pending <= 1'b1;

            if (send_trigger) begin
                telemetry_pending <= 1'b1;
                snapshot_div <= snapshot_div + 2'd1;
                if (snapshot_div == 2'd3) snapshot_pending <= 1'b1;
            end
            if (query_state_trigger) snapshot_pending <= 1'b1;

            case (state)
                ST_IDLE: begin
                    if (param_query_pending) begin
                        // 参数查询回显优先占用发送通道
                        param_query_pending <= 1'b0;
                        state               <= ST_PCONV_1;
                    end else if (mode1_trim_query_pending) begin
                        mode1_trim_query_pending <= 1'b0;
                        state <= ST_TLOAD;
                    end else if ((telemetry_pending || send_trigger) && !tx_busy) begin
                        telemetry_pending <= 1'b0;
                        // 周期性遥测发送
                        state               <= ST_CONVERT_1;
                    end else if (snapshot_pending && !tx_busy) begin
                        snapshot_pending <= 1'b0;
                        state <= ST_SNAPSHOT;
                    end
                end

                // --- 周期遥测数据转换 (每组拆两级, 每级 8 轮 Double-Dabble) ---
                ST_CONVERT_1: begin
                    s1_adc <= adc16;
                    s1_zr  <= zr16;
                    s1_th  <= th_deg_reg;
                    s1_al  <= al_deg_reg;
                    s1_pls <= pls_abs;
                    p1_adc <= dabble8(20'd0, adc16[15:8]);
                    p1_zr  <= dabble8(20'd0, zr16[15:8]);
                    p1_th  <= dabble8(20'd0, th_deg_reg[15:8]);
                    p1_al  <= dabble8(20'd0, al_deg_reg[15:8]);
                    p1_pls <= dabble8(20'd0, pls_abs[15:8]);
                    state  <= ST_CONVERT_1B;
                end

                ST_CONVERT_1B: begin
                    bcd_adc <= dabble8(p1_adc, s1_adc[7:0]);
                    bcd_zr  <= dabble8(p1_zr,  s1_zr[7:0]);
                    bcd_th  <= dabble8(p1_th,  s1_th[7:0]);
                    bcd_al  <= dabble8(p1_al,  s1_al[7:0]);
                    bcd_pls <= dabble8(p1_pls, s1_pls[7:0]);
                    state   <= ST_CONVERT_2;
                end

                ST_CONVERT_2: begin
                    s2_pwm <= pwm_abs;
                    s2_pk1 <= pk1_abs;
                    s2_pk2 <= pk2_abs;
                    s2_pk3 <= pk3_abs;
                    s2_pk4 <= pk4_abs;
                    p2_pwm <= dabble8(20'd0, pwm_abs[15:8]);
                    p2_pk1 <= dabble8(20'd0, pk1_abs[15:8]);
                    p2_pk2 <= dabble8(20'd0, pk2_abs[15:8]);
                    p2_pk3 <= dabble8(20'd0, pk3_abs[15:8]);
                    p2_pk4 <= dabble8(20'd0, pk4_abs[15:8]);
                    state  <= ST_CONVERT_2B;
                end

                ST_CONVERT_2B: begin
                    bcd_pwm <= dabble8(p2_pwm, s2_pwm[7:0]);
                    bcd_pk1 <= dabble8(p2_pk1, s2_pk1[7:0]);
                    bcd_pk2 <= dabble8(p2_pk2, s2_pk2[7:0]);
                    bcd_pk3 <= dabble8(p2_pk3, s2_pk3[7:0]);
                    bcd_pk4 <= dabble8(p2_pk4, s2_pk4[7:0]);
                    state   <= ST_LOAD;
                end

                ST_LOAD: begin
                    // "S=x EN=x CA=x LM=x K=xxxx | ADC=xxxx ZR=xxxx | TH=±xxx AL=±xxx | PLS=±xxxxx PWM=±xxxx | PK1=±xxxx PK2=±xxxx PK3=±xxxx PK4=±xxxx\r\n"
                    frame_buf[0]   <= "S";
                    frame_buf[1]   <= "=";
                    frame_buf[2]   <= 8'h30 + {6'd0, fsm_state};
                    frame_buf[3]   <= " ";
                    frame_buf[4]   <= "E";
                    frame_buf[5]   <= "N";
                    frame_buf[6]   <= "=";
                    frame_buf[7]   <= motor_en ? "1" : "0";
                    frame_buf[8]   <= " ";
                    frame_buf[9]   <= "C";
                    frame_buf[10]  <= "A";
                    frame_buf[11]  <= "=";
                    frame_buf[12]  <= calib_done ? "1" : "0";
                    frame_buf[13]  <= " ";
                    frame_buf[14]  <= "L";
                    frame_buf[15]  <= "M";
                    frame_buf[16]  <= "=";
                    frame_buf[17]  <= soft_limit_err ? "1" : "0";
                    frame_buf[18]  <= " ";
                    frame_buf[19]  <= "K";
                    frame_buf[20]  <= "=";
                    frame_buf[21]  <= key_sw_raw[0] ? "1" : "0";
                    frame_buf[22]  <= key_sw_raw[1] ? "1" : "0";
                    frame_buf[23]  <= key_sw_raw[2] ? "1" : "0";
                    frame_buf[24]  <= key_sw_raw[3] ? "1" : "0";
                    frame_buf[25]  <= " ";
                    frame_buf[26]  <= "|";
                    frame_buf[27]  <= " ";
                    frame_buf[28]  <= "A";
                    frame_buf[29]  <= "D";
                    frame_buf[30]  <= "C";
                    frame_buf[31]  <= "=";
                    frame_buf[32]  <= 8'h30 + bcd_adc[15:12];
                    frame_buf[33]  <= 8'h30 + bcd_adc[11:8];
                    frame_buf[34]  <= 8'h30 + bcd_adc[7:4];
                    frame_buf[35]  <= 8'h30 + bcd_adc[3:0];
                    frame_buf[36]  <= " ";
                    frame_buf[37]  <= "Z";
                    frame_buf[38]  <= "R";
                    frame_buf[39]  <= "=";
                    frame_buf[40]  <= 8'h30 + bcd_zr[15:12];
                    frame_buf[41]  <= 8'h30 + bcd_zr[11:8];
                    frame_buf[42]  <= 8'h30 + bcd_zr[7:4];
                    frame_buf[43]  <= 8'h30 + bcd_zr[3:0];
                    frame_buf[44]  <= " ";
                    frame_buf[45]  <= "|";
                    frame_buf[46]  <= " ";
                    frame_buf[47]  <= "T";
                    frame_buf[48]  <= "H";
                    frame_buf[49]  <= "=";
                    frame_buf[50]  <= th_neg_reg ? "-" : "+";
                    frame_buf[51]  <= 8'h30 + bcd_th[11:8];
                    frame_buf[52]  <= 8'h30 + bcd_th[7:4];
                    frame_buf[53]  <= 8'h30 + bcd_th[3:0];
                    frame_buf[54]  <= " ";
                    frame_buf[55]  <= "A";
                    frame_buf[56]  <= "L";
                    frame_buf[57]  <= "=";
                    frame_buf[58]  <= al_neg_reg ? "-" : "+";
                    frame_buf[59]  <= 8'h30 + bcd_al[11:8];
                    frame_buf[60]  <= 8'h30 + bcd_al[7:4];
                    frame_buf[61]  <= 8'h30 + bcd_al[3:0];
                    frame_buf[62]  <= " ";
                    frame_buf[63]  <= "|";
                    frame_buf[64]  <= " ";
                    frame_buf[65]  <= "P";
                    frame_buf[66]  <= "L";
                    frame_buf[67]  <= "S";
                    frame_buf[68]  <= "=";
                    frame_buf[69]  <= pls_neg ? "-" : "+";
                    frame_buf[70]  <= 8'h30 + bcd_pls[15:12];
                    frame_buf[71]  <= 8'h30 + bcd_pls[11:8];
                    frame_buf[72]  <= 8'h30 + bcd_pls[7:4];
                    frame_buf[73]  <= 8'h30 + bcd_pls[3:0];
                    frame_buf[74]  <= " ";
                    frame_buf[75]  <= "P";
                    frame_buf[76]  <= "W";
                    frame_buf[77]  <= "M";
                    frame_buf[78]  <= "=";
                    frame_buf[79]  <= pwm_neg ? "-" : "+";
                    // Applied duty is bounded to 1000. Use its latched binary
                    // magnitude for the thousands digit; keep the same sample.
                    frame_buf[80]  <= (s2_pwm >= 16'd1000) ? "1" : "0";
                    frame_buf[81]  <= 8'h30 + bcd_pwm[11:8];  // 百位
                    frame_buf[82]  <= 8'h30 + bcd_pwm[7:4];   // 十位
                    frame_buf[83]  <= 8'h30 + bcd_pwm[3:0];   // 个位
                    frame_buf[84]  <= " ";
                    frame_buf[85]  <= "|";
                    frame_buf[86]  <= " ";
                    frame_buf[87]  <= "P";
                    frame_buf[88]  <= "K";
                    frame_buf[89]  <= "1";
                    frame_buf[90]  <= "=";
                    frame_buf[91]  <= pk1_neg ? "-" : "+";
                    frame_buf[92]  <= 8'h30 + bcd_pk1[15:12];
                    frame_buf[93]  <= 8'h30 + bcd_pk1[11:8];
                    frame_buf[94]  <= 8'h30 + bcd_pk1[7:4];
                    frame_buf[95]  <= 8'h30 + bcd_pk1[3:0];
                    frame_buf[96]  <= " ";
                    frame_buf[97]  <= "P";
                    frame_buf[98]  <= "K";
                    frame_buf[99]  <= "2";
                    frame_buf[100] <= "=";
                    frame_buf[101] <= pk2_neg ? "-" : "+";
                    frame_buf[102] <= 8'h30 + bcd_pk2[15:12];
                    frame_buf[103] <= 8'h30 + bcd_pk2[11:8];
                    frame_buf[104] <= 8'h30 + bcd_pk2[7:4];
                    frame_buf[105] <= 8'h30 + bcd_pk2[3:0];
                    frame_buf[106] <= " ";
                    frame_buf[107] <= "P";
                    frame_buf[108] <= "K";
                    frame_buf[109] <= "3";
                    frame_buf[110] <= "=";
                    frame_buf[111] <= pk3_neg ? "-" : "+";
                    frame_buf[112] <= 8'h30 + bcd_pk3[15:12];
                    frame_buf[113] <= 8'h30 + bcd_pk3[11:8];
                    frame_buf[114] <= 8'h30 + bcd_pk3[7:4];
                    frame_buf[115] <= 8'h30 + bcd_pk3[3:0];
                    frame_buf[116] <= " ";
                    frame_buf[117] <= "P";
                    frame_buf[118] <= "K";
                    frame_buf[119] <= "4";
                    frame_buf[120] <= "=";
                    frame_buf[121] <= pk4_neg ? "-" : "+";
                    frame_buf[122] <= 8'h30 + bcd_pk4[15:12];
                    frame_buf[123] <= 8'h30 + bcd_pk4[11:8];
                    frame_buf[124] <= 8'h30 + bcd_pk4[7:4];
                    frame_buf[125] <= 8'h30 + bcd_pk4[3:0];
                    // 扩展调试字段: | DBG:FL=xx DZ=±xx TP=xx V=±xx (纯寄存器赋值，时序违例彻底归零)
                    frame_buf[126] <= " ";
                    frame_buf[127] <= "|";
                    frame_buf[128] <= " ";
                    frame_buf[129] <= "D";
                    frame_buf[130] <= "B";
                    frame_buf[131] <= "G";
                    frame_buf[132] <= ":";
                    frame_buf[133] <= "F";
                    frame_buf[134] <= "L";
                    frame_buf[135] <= "=";
                    frame_buf[136] <= hex2ascii(dbg_flags_reg[7:4]);
                    frame_buf[137] <= hex2ascii(dbg_flags_reg[3:0]);
                    frame_buf[138] <= " ";
                    frame_buf[139] <= "D";
                    frame_buf[140] <= "Z";
                    frame_buf[141] <= "=";
                    frame_buf[142] <= dbg_dz_neg_reg ? "-" : "+";
                    frame_buf[143] <= dbg_dz_asc_reg[15:8];
                    frame_buf[144] <= dbg_dz_asc_reg[7:0];
                    frame_buf[145] <= " ";
                    frame_buf[146] <= "T";
                    frame_buf[147] <= "P";
                    frame_buf[148] <= "=";
                    frame_buf[149] <= dbg_tp_asc_reg[15:8];
                    frame_buf[150] <= dbg_tp_asc_reg[7:0];
                    frame_buf[151] <= " ";
                    frame_buf[152] <= "V";
                    frame_buf[153] <= "=";
                    frame_buf[154] <= dbg_v_sign_reg ? "-" : "+";
                    frame_buf[155] <= dbg_v_asc_reg[15:8];
                    frame_buf[156] <= dbg_v_asc_reg[7:0];
                    frame_buf[157] <= " ";
                    frame_buf[158] <= 8'h0D; // \r
                    frame_buf[159] <= 8'h0A; // \n

                    tx_frame_len   <= 8'd160;
                    byte_idx       <= 8'd0;
                    tx_busy        <= 1'b1;
                    state          <= ST_SEND;
                end

                // --- 参数查询回显数据转换 (同样拆两级) ---
                ST_PCONV_1: begin
                    sp_k1  <= pk1_param_abs;
                    sp_k2  <= pk2_param_abs;
                    sp_k3  <= pk3_param_abs;
                    sp_k4m <= pk4m_param_abs;
                    pp_k1  <= dabble8(20'd0, pk1_param_abs[15:8]);
                    pp_k2  <= dabble8(20'd0, pk2_param_abs[15:8]);
                    pp_k3  <= dabble8(20'd0, pk3_param_abs[15:8]);
                    pp_k4m <= dabble8(20'd0, pk4m_param_abs[15:8]);
                    state  <= ST_PCONV_1B;
                end

                ST_PCONV_1B: begin
                    bcd_param_k1  <= dabble8(pp_k1,  sp_k1[7:0]);
                    bcd_param_k2  <= dabble8(pp_k2,  sp_k2[7:0]);
                    bcd_param_k3  <= dabble8(pp_k3,  sp_k3[7:0]);
                    bcd_param_k4m <= dabble8(pp_k4m, sp_k4m[7:0]);
                    state         <= ST_PCONV_2;
                end

                ST_PCONV_2: begin
                    sp_k4x   <= pk4x_param_abs;
                    sp_zr    <= zr16;
                    sp_kick  <= kick_abs;
                    pp_k4x   <= dabble8(20'd0, pk4x_param_abs[15:8]);
                    pp_zr    <= dabble8(20'd0, zr16[15:8]);
                    pp_kick0 <= dabble8_24(24'd0, kick_abs[19:12]);
                    state    <= ST_PCONV_2B;
                end

                ST_PCONV_2B: begin
                    bcd_param_k4x <= dabble8(pp_k4x, sp_k4x[7:0]);
                    bcd_param_zr  <= dabble8(pp_zr,  sp_zr[7:0]);
                    pp_kick1      <= dabble8_24(pp_kick0, sp_kick[11:4]);
                    state         <= ST_PCONV_2C;
                end

                ST_PCONV_2C: begin
                    bcd_param_kick <= dabble4_24(pp_kick1, sp_kick[3:0]);
                    state          <= ST_PLOAD;
                end

                ST_PLOAD: begin
                    // 格式: "[PARAMS] K1=-16500 K2=-500 K3=-2400 K4_MIN=-3200 K4_MAX=-3200 KICK=857222 ZERO=3200\r\n" (85 字节)
                    frame_buf[0]  <= "[";
                    frame_buf[1]  <= "P";
                    frame_buf[2]  <= "A";
                    frame_buf[3]  <= "R";
                    frame_buf[4]  <= "A";
                    frame_buf[5]  <= "M";
                    frame_buf[6]  <= "S";
                    frame_buf[7]  <= "]";
                    frame_buf[8]  <= " ";
                    frame_buf[9]  <= "K";
                    frame_buf[10] <= "1";
                    frame_buf[11] <= "=";
                    frame_buf[12] <= pk1_param_neg ? "-" : "+";
                    frame_buf[13] <= 8'h30 + bcd_param_k1[19:16];
                    frame_buf[14] <= 8'h30 + bcd_param_k1[15:12];
                    frame_buf[15] <= 8'h30 + bcd_param_k1[11:8];
                    frame_buf[16] <= 8'h30 + bcd_param_k1[7:4];
                    frame_buf[17] <= 8'h30 + bcd_param_k1[3:0];

                    frame_buf[18] <= " ";
                    frame_buf[19] <= "K";
                    frame_buf[20] <= "2";
                    frame_buf[21] <= "=";
                    frame_buf[22] <= pk2_param_neg ? "-" : "+";
                    frame_buf[23] <= 8'h30 + bcd_param_k2[11:8];
                    frame_buf[24] <= 8'h30 + bcd_param_k2[7:4];
                    frame_buf[25] <= 8'h30 + bcd_param_k2[3:0];

                    frame_buf[26] <= " ";
                    frame_buf[27] <= "K";
                    frame_buf[28] <= "3";
                    frame_buf[29] <= "=";
                    frame_buf[30] <= pk3_param_neg ? "-" : "+";
                    frame_buf[31] <= 8'h30 + bcd_param_k3[15:12];
                    frame_buf[32] <= 8'h30 + bcd_param_k3[11:8];
                    frame_buf[33] <= 8'h30 + bcd_param_k3[7:4];
                    frame_buf[34] <= 8'h30 + bcd_param_k3[3:0];

                    frame_buf[35] <= " ";
                    frame_buf[36] <= "K";
                    frame_buf[37] <= "4";
                    frame_buf[38] <= "_";
                    frame_buf[39] <= "M";
                    frame_buf[40] <= "I";
                    frame_buf[41] <= "N";
                    frame_buf[42] <= "=";
                    frame_buf[43] <= pk4m_param_neg ? "-" : "+";
                    frame_buf[44] <= 8'h30 + bcd_param_k4m[15:12];
                    frame_buf[45] <= 8'h30 + bcd_param_k4m[11:8];
                    frame_buf[46] <= 8'h30 + bcd_param_k4m[7:4];
                    frame_buf[47] <= 8'h30 + bcd_param_k4m[3:0];

                    frame_buf[48] <= " ";
                    frame_buf[49] <= "K";
                    frame_buf[50] <= "4";
                    frame_buf[51] <= "_";
                    frame_buf[52] <= "M";
                    frame_buf[53] <= "A";
                    frame_buf[54] <= "X";
                    frame_buf[55] <= "=";
                    frame_buf[56] <= pk4x_param_neg ? "-" : "+";
                    frame_buf[57] <= 8'h30 + bcd_param_k4x[15:12];
                    frame_buf[58] <= 8'h30 + bcd_param_k4x[11:8];
                    frame_buf[59] <= 8'h30 + bcd_param_k4x[7:4];
                    frame_buf[60] <= 8'h30 + bcd_param_k4x[3:0];

                    frame_buf[61] <= " ";
                    frame_buf[62] <= "K";
                    frame_buf[63] <= "I";
                    frame_buf[64] <= "C";
                    frame_buf[65] <= "K";
                    frame_buf[66] <= "=";
                    frame_buf[67] <= 8'h30 + bcd_param_kick[23:20];
                    frame_buf[68] <= 8'h30 + bcd_param_kick[19:16];
                    frame_buf[69] <= 8'h30 + bcd_param_kick[15:12];
                    frame_buf[70] <= 8'h30 + bcd_param_kick[11:8];
                    frame_buf[71] <= 8'h30 + bcd_param_kick[7:4];
                    frame_buf[72] <= 8'h30 + bcd_param_kick[3:0];

                    frame_buf[73] <= " ";
                    frame_buf[74] <= "Z";
                    frame_buf[75] <= "E";
                    frame_buf[76] <= "R";
                    frame_buf[77] <= "O";
                    frame_buf[78] <= "=";
                    frame_buf[79] <= 8'h30 + bcd_param_zr[15:12];
                    frame_buf[80] <= 8'h30 + bcd_param_zr[11:8];
                    frame_buf[81] <= 8'h30 + bcd_param_zr[7:4];
                    frame_buf[82] <= 8'h30 + bcd_param_zr[3:0];

                    frame_buf[83] <= 8'h0D; // \r
                    frame_buf[84] <= 8'h0A; // \n

                    tx_frame_len  <= 8'd85;
                    byte_idx      <= 8'd0;
                    tx_busy       <= 1'b1;
                    state         <= ST_SEND;
                end

                ST_TLOAD: begin
                    frame_buf[0] <= "[";
                    frame_buf[1] <= "M";
                    frame_buf[2] <= "1";
                    frame_buf[3] <= "T";
                    frame_buf[4] <= "R";
                    frame_buf[5] <= "I";
                    frame_buf[6] <= "M";
                    frame_buf[7] <= "]";
                    frame_buf[8] <= " ";
                    frame_buf[9] <= "S";
                    frame_buf[10] <= "E";
                    frame_buf[11] <= "T";
                    frame_buf[12] <= "=";
                    frame_buf[13] <= trim_req_neg_r ? "-" : "+";
                    frame_buf[14] <= trim_req_ascii_r[15:8];
                    frame_buf[15] <= trim_req_ascii_r[7:0];
                    frame_buf[16] <= " ";
                    frame_buf[17] <= "A";
                    frame_buf[18] <= "P";
                    frame_buf[19] <= "=";
                    frame_buf[20] <= trim_ap_neg_r ? "-" : "+";
                    frame_buf[21] <= trim_ap_ascii_r[15:8];
                    frame_buf[22] <= trim_ap_ascii_r[7:0];
                    frame_buf[23] <= " ";
                    frame_buf[24] <= "T";
                    frame_buf[25] <= "G";
                    frame_buf[26] <= "T";
                    frame_buf[27] <= "=";
                    frame_buf[28] <= "0";
                    frame_buf[29] <= trim_target_below_300_r ? "2" : "3";
                    frame_buf[30] <= trim_target_ascii_r[15:8];
                    frame_buf[31] <= trim_target_ascii_r[7:0];
                    frame_buf[32] <= 8'h0D;
                    frame_buf[33] <= 8'h0A;
                    tx_frame_len <= 8'd34;
                    byte_idx <= 8'd0;
                    tx_busy <= 1'b1;
                    state <= ST_SEND;
                end

                ST_SNAPSHOT: begin
                    snapshot_shift <= {32'h00020035, snapshot_seq + 32'd1, board_state_payload};
                    snapshot_seq <= snapshot_seq + 32'd1;
                    snapshot_crc <= 16'hFFFF;
                    snapshot_crc_bit <= 11'd0;
                    state <= ST_SCRC;
                end
                ST_SCRC: begin
                    snapshot_crc <= {snapshot_crc[14:0],1'b0} ^ (snapshot_crc_feedback ? 16'h1021 : 16'd0);
                    snapshot_shift <= {snapshot_shift[SNAP_BITS-2:0],snapshot_shift[SNAP_BITS-1]};
                    if (snapshot_crc_bit == SNAP_BITS-1) begin
                        snapshot_sending <= 1'b1;
                        tx_frame_len <= 9'd439;
                        byte_idx <= 9'd0;
                        tx_busy <= 1'b1;
                        state <= ST_SEND;
                    end else snapshot_crc_bit <= snapshot_crc_bit + 11'd1;
                end

                ST_SEND: begin
                    if (!byte_sending) begin
                        if (byte_idx < tx_frame_len) begin
                            // 启动发送当前字节 (1起始位 + 8数据位 + 1停止位)
                            tx_shift     <= {1'b1, (snapshot_sending ? snapshot_ascii : frame_buf[byte_idx[7:0]]), 1'b0};
                            if (snapshot_sending && byte_idx >= 9'd8 && byte_idx < SNAP_HEX_END)
                                snapshot_shift <= {snapshot_shift[SNAP_BITS-5:0],4'd0};
                            bit_idx      <= 4'd10;
                            baud_cnt     <= 16'd0;
                            byte_sending <= 1'b1;
                            byte_idx     <= byte_idx + 1'b1;
                        end else begin
                            tx_busy <= 1'b0;
                            snapshot_sending <= 1'b0;
                            state   <= ST_IDLE;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase

            // -----------------------------------------------------------------
            // 5. 波特率产生与移位寄存器串行输出
            // -----------------------------------------------------------------
            if (byte_sending) begin
                if (baud_cnt >= BAUD_DIV - 1) begin
                    baud_cnt <= 16'd0;
                    uart_tx  <= tx_shift[0];
                    tx_shift <= {1'b1, tx_shift[9:1]};
                    if (bit_idx <= 4'd1) begin
                        byte_sending <= 1'b0;
                    end else begin
                        bit_idx <= bit_idx - 1'b1;
                    end
                end else begin
                    baud_cnt <= baud_cnt + 1'b1;
                end
            end else begin
                uart_tx <= 1'b1; // 空闲态保持高电平
            end
        end
    end

endmodule
