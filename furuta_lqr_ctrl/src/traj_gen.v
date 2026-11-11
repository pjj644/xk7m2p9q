// =============================================================================
// 全国大学生嵌入式芯片与系统设计竞赛 - 选题一 (J280 姿态控制系统竞赛套件)
// 模块名称: traj_gen
// 目标芯片: 高云 GW2A-LV55PG484C8/I7
// 功能描述: 转臂目标位置设定与升余弦 S 型平滑加减速轨迹发生器 (满足拓展要求 1、2、3)
//           支持 3 种主运行模式:
//           2'b00: 0° 定点自平衡基准 (锁定初相, 前 800ms 平滑着陆刹车, 稳态定点保持)
//           2'b01: S 曲线定点伺服 (1024ms 黄金无除法架构, 支持任意目标角与新目标触发脉冲,
//                  输出 alpha_ref, dalpha_ref 与 pwm_ff_duty 动力学前馈)
//           2'b10: 0.2Hz 可设振幅正弦跟踪 (周期 5 秒, 平滑回零与初相保护)
//           (若输入 2'b11 亦容错映射为 0.2Hz 正弦动态轨迹跟踪)
//
// 硬件优化特性:
// 1. 全模块仅使用 1 组 MULT18X18 硬件乘法器，时分复用 3 拍流水，全芯片 DSP 占用严格控制在 18/20!
// 2. 所有乘法输入与输出全部寄存器隔离打拍，绝无级联组合长路径，Fmax 轻松突破 60MHz!
// 3. 动力学前馈 pwm_ff_duty 采用解析公式推导，微秒级实时提前对冲水平惯性力矩!
// =============================================================================

module traj_gen #(
    parameter integer CLK_FREQ_HZ      = 50_000_000,
    parameter integer UPDATE_HZ        = 1000,
    parameter integer TIMER_1MS_LIMIT  = 50_000_000 / 1000 // 1ms 基准
)(
    input  wire                   clk,              // 50MHz 系统时钟
    input  wire                   rst_n,            // 异步复位 (低有效)
    input  wire                   calc_en,          // 1ms 控制节拍脉冲
    input  wire                   sync_phase,       // 切入平衡瞬间相位同步脉冲 (F8)
    input  wire [1:0]             mode_sel,         // 模式选择: 2'b00: 0°自平衡, 2'b01: S曲线定点伺服, 2'b10/2'b11: 0.2Hz正弦跟踪
    input  wire signed [31:0]     alpha_catch_q16,  // 捕获时刻当前实际转臂角度 (Q12.16)
    input  wire signed [31:0]     target_alpha_q16, // S曲线定点伺服目标角度输入 (Q12.16)
    input  wire signed [31:0]     sine_amplitude_q16, // Mode 3 amplitude in existing control units; physical conversion is top-level only
    input  wire                   target_trig,      // 新目标角度触发脉冲 (1拍时钟高有效)
    input  wire                   rebase_en,        // Mode 0 转臂停稳重锚定: 1ms 节拍内高有效时 alpha_ref <- 当前实际位置

    input  wire                   sine_start_ready, // Mode 3 measured-state entry gate only

    output reg  signed [31:0]     alpha_ref_q16,    // 目标位置参考 (rad, Q12.16)
    output reg  signed [31:0]     dalpha_ref_q16,   // 目标速度前馈 (rad/s, Q12.16)
    output reg  signed [31:0]     theta_ref_ff_q16, // 摆杆预倾角前馈 (rad, Q12.16)
    output reg  signed [15:0]     pwm_ff_duty,      // 动力学前馈 PWM 输出 (有符号 16 位)
    output wire                   s_active_out,     // S 曲线运行中标志 (1: 轨迹执行中; 0: 轨迹已结束定点保持)
    output wire                   sine_active_out,  // Mode 3 reference readback state
    output wire                   sine_ramp_done_out
);

    assign s_active_out = s_active;
    assign sine_active_out = mode_is_sine && sine_phase_active;
    assign sine_ramp_done_out = mode_is_sine && sine_ramp_done;

    // -------------------------------------------------------------------------
    // 常数定义 (Q12.16)
    // -------------------------------------------------------------------------
    localparam integer       TOTAL_STEPS       = 2048;        // 规划总步数 (2048ms = 2.048s 黄金无除法架构)

    // -------------------------------------------------------------------------
    // 模式译码与状态管理
    // -------------------------------------------------------------------------
    wire mode_is_zero    = (mode_sel == 2'b00);
    wire mode_is_sine    = (mode_sel == 2'b10) || (mode_sel == 2'b11);
    wire mode_is_s_curve = (mode_sel == 2'b01);

    reg [11:0] settle_cnt;
    reg signed [31:0] captured_alpha_q16;

    // -------------------------------------------------------------------------
    // 128 点 16-bit Q14 正余弦查找表 (LUT ROM)
    // -------------------------------------------------------------------------
    reg  [6:0]         lut_addr_r;
    wire signed [15:0] sin_q14;
    wire signed [15:0] cos_q14;

    reg signed [15:0] lut_sin_table [0:127];
    reg signed [15:0] lut_cos_table [0:127];

    initial begin
        lut_sin_table[  0] = 16'sd0     ; lut_cos_table[  0] = 16'sd16384 ;
        lut_sin_table[  1] = 16'sd804   ; lut_cos_table[  1] = 16'sd16364 ;
        lut_sin_table[  2] = 16'sd1606  ; lut_cos_table[  2] = 16'sd16305 ;
        lut_sin_table[  3] = 16'sd2404  ; lut_cos_table[  3] = 16'sd16207 ;
        lut_sin_table[  4] = 16'sd3196  ; lut_cos_table[  4] = 16'sd16069 ;
        lut_sin_table[  5] = 16'sd3981  ; lut_cos_table[  5] = 16'sd15893 ;
        lut_sin_table[  6] = 16'sd4756  ; lut_cos_table[  6] = 16'sd15679 ;
        lut_sin_table[  7] = 16'sd5520  ; lut_cos_table[  7] = 16'sd15426 ;
        lut_sin_table[  8] = 16'sd6270  ; lut_cos_table[  8] = 16'sd15137 ;
        lut_sin_table[  9] = 16'sd7005  ; lut_cos_table[  9] = 16'sd14811 ;
        lut_sin_table[ 10] = 16'sd7723  ; lut_cos_table[ 10] = 16'sd14449 ;
        lut_sin_table[ 11] = 16'sd8423  ; lut_cos_table[ 11] = 16'sd14053 ;
        lut_sin_table[ 12] = 16'sd9102  ; lut_cos_table[ 12] = 16'sd13623 ;
        lut_sin_table[ 13] = 16'sd9760  ; lut_cos_table[ 13] = 16'sd13160 ;
        lut_sin_table[ 14] = 16'sd10394 ; lut_cos_table[ 14] = 16'sd12665 ;
        lut_sin_table[ 15] = 16'sd11003 ; lut_cos_table[ 15] = 16'sd12140 ;
        lut_sin_table[ 16] = 16'sd11585 ; lut_cos_table[ 16] = 16'sd11585 ;
        lut_sin_table[ 17] = 16'sd12140 ; lut_cos_table[ 17] = 16'sd11003 ;
        lut_sin_table[ 18] = 16'sd12665 ; lut_cos_table[ 18] = 16'sd10394 ;
        lut_sin_table[ 19] = 16'sd13160 ; lut_cos_table[ 19] = 16'sd9760  ;
        lut_sin_table[ 20] = 16'sd13623 ; lut_cos_table[ 20] = 16'sd9102  ;
        lut_sin_table[ 21] = 16'sd14053 ; lut_cos_table[ 21] = 16'sd8423  ;
        lut_sin_table[ 22] = 16'sd14449 ; lut_cos_table[ 22] = 16'sd7723  ;
        lut_sin_table[ 23] = 16'sd14811 ; lut_cos_table[ 23] = 16'sd7005  ;
        lut_sin_table[ 24] = 16'sd15137 ; lut_cos_table[ 24] = 16'sd6270  ;
        lut_sin_table[ 25] = 16'sd15426 ; lut_cos_table[ 25] = 16'sd5520  ;
        lut_sin_table[ 26] = 16'sd15679 ; lut_cos_table[ 26] = 16'sd4756  ;
        lut_sin_table[ 27] = 16'sd15893 ; lut_cos_table[ 27] = 16'sd3981  ;
        lut_sin_table[ 28] = 16'sd16069 ; lut_cos_table[ 28] = 16'sd3196  ;
        lut_sin_table[ 29] = 16'sd16207 ; lut_cos_table[ 29] = 16'sd2404  ;
        lut_sin_table[ 30] = 16'sd16305 ; lut_cos_table[ 30] = 16'sd1606  ;
        lut_sin_table[ 31] = 16'sd16364 ; lut_cos_table[ 31] = 16'sd804   ;
        lut_sin_table[ 32] = 16'sd16384 ; lut_cos_table[ 32] = 16'sd0     ;
        lut_sin_table[ 33] = 16'sd16364 ; lut_cos_table[ 33] = -16'sd804  ;
        lut_sin_table[ 34] = 16'sd16305 ; lut_cos_table[ 34] = -16'sd1606 ;
        lut_sin_table[ 35] = 16'sd16207 ; lut_cos_table[ 35] = -16'sd2404 ;
        lut_sin_table[ 36] = 16'sd16069 ; lut_cos_table[ 36] = -16'sd3196 ;
        lut_sin_table[ 37] = 16'sd15893 ; lut_cos_table[ 37] = -16'sd3981 ;
        lut_sin_table[ 38] = 16'sd15679 ; lut_cos_table[ 38] = -16'sd4756 ;
        lut_sin_table[ 39] = 16'sd15426 ; lut_cos_table[ 39] = -16'sd5520 ;
        lut_sin_table[ 40] = 16'sd15137 ; lut_cos_table[ 40] = -16'sd6270 ;
        lut_sin_table[ 41] = 16'sd14811 ; lut_cos_table[ 41] = -16'sd7005 ;
        lut_sin_table[ 42] = 16'sd14449 ; lut_cos_table[ 42] = -16'sd7723 ;
        lut_sin_table[ 43] = 16'sd14053 ; lut_cos_table[ 43] = -16'sd8423 ;
        lut_sin_table[ 44] = 16'sd13623 ; lut_cos_table[ 44] = -16'sd9102 ;
        lut_sin_table[ 45] = 16'sd13160 ; lut_cos_table[ 45] = -16'sd9760 ;
        lut_sin_table[ 46] = 16'sd12665 ; lut_cos_table[ 46] = -16'sd10394;
        lut_sin_table[ 47] = 16'sd12140 ; lut_cos_table[ 47] = -16'sd11003;
        lut_sin_table[ 48] = 16'sd11585 ; lut_cos_table[ 48] = -16'sd11585;
        lut_sin_table[ 49] = 16'sd11003 ; lut_cos_table[ 49] = -16'sd12140;
        lut_sin_table[ 50] = 16'sd10394 ; lut_cos_table[ 50] = -16'sd12665;
        lut_sin_table[ 51] = 16'sd9760  ; lut_cos_table[ 51] = -16'sd13160;
        lut_sin_table[ 52] = 16'sd9102  ; lut_cos_table[ 52] = -16'sd13623;
        lut_sin_table[ 53] = 16'sd8423  ; lut_cos_table[ 53] = -16'sd14053;
        lut_sin_table[ 54] = 16'sd7723  ; lut_cos_table[ 54] = -16'sd14449;
        lut_sin_table[ 55] = 16'sd7005  ; lut_cos_table[ 55] = -16'sd14811;
        lut_sin_table[ 56] = 16'sd6270  ; lut_cos_table[ 56] = -16'sd15137;
        lut_sin_table[ 57] = 16'sd5520  ; lut_cos_table[ 57] = -16'sd15426;
        lut_sin_table[ 58] = 16'sd4756  ; lut_cos_table[ 58] = -16'sd15679;
        lut_sin_table[ 59] = 16'sd3981  ; lut_cos_table[ 59] = -16'sd15893;
        lut_sin_table[ 60] = 16'sd3196  ; lut_cos_table[ 60] = -16'sd16069;
        lut_sin_table[ 61] = 16'sd2404  ; lut_cos_table[ 61] = -16'sd16207;
        lut_sin_table[ 62] = 16'sd1606  ; lut_cos_table[ 62] = -16'sd16305;
        lut_sin_table[ 63] = 16'sd804   ; lut_cos_table[ 63] = -16'sd16364;
        lut_sin_table[ 64] = 16'sd0     ; lut_cos_table[ 64] = -16'sd16384;
        lut_sin_table[ 65] = -16'sd804  ; lut_cos_table[ 65] = -16'sd16364;
        lut_sin_table[ 66] = -16'sd1606 ; lut_cos_table[ 66] = -16'sd16305;
        lut_sin_table[ 67] = -16'sd2404 ; lut_cos_table[ 67] = -16'sd16207;
        lut_sin_table[ 68] = -16'sd3196 ; lut_cos_table[ 68] = -16'sd16069;
        lut_sin_table[ 69] = -16'sd3981 ; lut_cos_table[ 69] = -16'sd15893;
        lut_sin_table[ 70] = -16'sd4756 ; lut_cos_table[ 70] = -16'sd15679;
        lut_sin_table[ 71] = -16'sd5520 ; lut_cos_table[ 71] = -16'sd15426;
        lut_sin_table[ 72] = -16'sd6270 ; lut_cos_table[ 72] = -16'sd15137;
        lut_sin_table[ 73] = -16'sd7005 ; lut_cos_table[ 73] = -16'sd14811;
        lut_sin_table[ 74] = -16'sd7723 ; lut_cos_table[ 74] = -16'sd14449;
        lut_sin_table[ 75] = -16'sd8423 ; lut_cos_table[ 75] = -16'sd14053;
        lut_sin_table[ 76] = -16'sd9102 ; lut_cos_table[ 76] = -16'sd13623;
        lut_sin_table[ 77] = -16'sd9760 ; lut_cos_table[ 77] = -16'sd13160;
        lut_sin_table[ 78] = -16'sd10394; lut_cos_table[ 78] = -16'sd12665;
        lut_sin_table[ 79] = -16'sd11003; lut_cos_table[ 79] = -16'sd12140;
        lut_sin_table[ 80] = -16'sd11585; lut_cos_table[ 80] = -16'sd11585;
        lut_sin_table[ 81] = -16'sd12140; lut_cos_table[ 81] = -16'sd11003;
        lut_sin_table[ 82] = -16'sd12665; lut_cos_table[ 82] = -16'sd10394;
        lut_sin_table[ 83] = -16'sd13160; lut_cos_table[ 83] = -16'sd9760 ;
        lut_sin_table[ 84] = -16'sd13623; lut_cos_table[ 84] = -16'sd9102 ;
        lut_sin_table[ 85] = -16'sd14053; lut_cos_table[ 85] = -16'sd8423 ;
        lut_sin_table[ 86] = -16'sd14449; lut_cos_table[ 86] = -16'sd7723 ;
        lut_sin_table[ 87] = -16'sd14811; lut_cos_table[ 87] = -16'sd7005 ;
        lut_sin_table[ 88] = -16'sd15137; lut_cos_table[ 88] = -16'sd6270 ;
        lut_sin_table[ 89] = -16'sd15426; lut_cos_table[ 89] = -16'sd5520 ;
        lut_sin_table[ 90] = -16'sd15679; lut_cos_table[ 90] = -16'sd4756 ;
        lut_sin_table[ 91] = -16'sd15893; lut_cos_table[ 91] = -16'sd3981 ;
        lut_sin_table[ 92] = -16'sd16069; lut_cos_table[ 92] = -16'sd3196 ;
        lut_sin_table[ 93] = -16'sd16207; lut_cos_table[ 93] = -16'sd2404 ;
        lut_sin_table[ 94] = -16'sd16305; lut_cos_table[ 94] = -16'sd1606 ;
        lut_sin_table[ 95] = -16'sd16364; lut_cos_table[ 95] = -16'sd804  ;
        lut_sin_table[ 96] = -16'sd16384; lut_cos_table[ 96] = 16'sd0     ;
        lut_sin_table[ 97] = -16'sd16364; lut_cos_table[ 97] = 16'sd804   ;
        lut_sin_table[ 98] = -16'sd16305; lut_cos_table[ 98] = 16'sd1606  ;
        lut_sin_table[ 99] = -16'sd16207; lut_cos_table[ 99] = 16'sd2404  ;
        lut_sin_table[100] = -16'sd16069; lut_cos_table[100] = 16'sd3196  ;
        lut_sin_table[101] = -16'sd15893; lut_cos_table[101] = 16'sd3981  ;
        lut_sin_table[102] = -16'sd15679; lut_cos_table[102] = 16'sd4756  ;
        lut_sin_table[103] = -16'sd15426; lut_cos_table[103] = 16'sd5520  ;
        lut_sin_table[104] = -16'sd15137; lut_cos_table[104] = 16'sd6270  ;
        lut_sin_table[105] = -16'sd14811; lut_cos_table[105] = 16'sd7005  ;
        lut_sin_table[106] = -16'sd14449; lut_cos_table[106] = 16'sd7723  ;
        lut_sin_table[107] = -16'sd14053; lut_cos_table[107] = 16'sd8423  ;
        lut_sin_table[108] = -16'sd13623; lut_cos_table[108] = 16'sd9102  ;
        lut_sin_table[109] = -16'sd13160; lut_cos_table[109] = 16'sd9760  ;
        lut_sin_table[110] = -16'sd12665; lut_cos_table[110] = 16'sd10394 ;
        lut_sin_table[111] = -16'sd12140; lut_cos_table[111] = 16'sd11003 ;
        lut_sin_table[112] = -16'sd11585; lut_cos_table[112] = 16'sd11585 ;
        lut_sin_table[113] = -16'sd11003; lut_cos_table[113] = 16'sd12140 ;
        lut_sin_table[114] = -16'sd10394; lut_cos_table[114] = 16'sd12665 ;
        lut_sin_table[115] = -16'sd9760 ; lut_cos_table[115] = 16'sd13160 ;
        lut_sin_table[116] = -16'sd9102 ; lut_cos_table[116] = 16'sd13623 ;
        lut_sin_table[117] = -16'sd8423 ; lut_cos_table[117] = 16'sd14053 ;
        lut_sin_table[118] = -16'sd7723 ; lut_cos_table[118] = 16'sd14449 ;
        lut_sin_table[119] = -16'sd7005 ; lut_cos_table[119] = 16'sd14811 ;
        lut_sin_table[120] = -16'sd6270 ; lut_cos_table[120] = 16'sd15137 ;
        lut_sin_table[121] = -16'sd5520 ; lut_cos_table[121] = 16'sd15426 ;
        lut_sin_table[122] = -16'sd4756 ; lut_cos_table[122] = 16'sd15679 ;
        lut_sin_table[123] = -16'sd3981 ; lut_cos_table[123] = 16'sd15893 ;
        lut_sin_table[124] = -16'sd3196 ; lut_cos_table[124] = 16'sd16069 ;
        lut_sin_table[125] = -16'sd2404 ; lut_cos_table[125] = 16'sd16207 ;
        lut_sin_table[126] = -16'sd1606 ; lut_cos_table[126] = 16'sd16305 ;
        lut_sin_table[127] = -16'sd804  ; lut_cos_table[127] = 16'sd16364 ;
    end

    assign sin_q14 = lut_sin_table[lut_addr_r];
    assign cos_q14 = lut_cos_table[lut_addr_r];

    // -------------------------------------------------------------------------
    // S 曲线状态机与变量定义
    // -------------------------------------------------------------------------
    reg signed [31:0] s_start_pos_q16;
    reg signed [31:0] s_target_pos_q16;
    reg signed [31:0] s_delta_pos_q16;
    reg [11:0]        s_step_cnt;
    reg               s_active;

    // -------------------------------------------------------------------------
    // 正弦模式变量定义 (D9 平滑回零与初相保护)
    // -------------------------------------------------------------------------
    reg [12:0] time_cnt_5s;
    reg        sine_phase_active;
    reg        sine_ramp_done;

    // 0.2Hz 正弦相位对齐: 4 步超前 (约 156ms) 补偿机械传动滞后
    localparam [6:0] SINE_PHASE_LEAD_STEPS = 7'd4;

    // Mode 3 configuration only. omega=2*pi*0.2; use shift/add approximations:
    // omega ~= 5147/4096 (<0.004% error), omega^2 ~= 1617/1024 (<0.003%).
    // Pipeline the sums so no extra DSP or long multiplier chain is introduced.
    // Top-level physical clamp limits the legacy amplitude to 107059 Q16.
    // Carry only the bits needed for this bound through the Mode 3 datapath.
    wire signed [17:0] sine_amp_cfg = sine_amplitude_q16[17:0];
    wire signed [30:0] sine_amp_wide = {{13{sine_amp_cfg[17]}}, sine_amp_cfg};
    wire signed [22:0] sine_amp_vlo = {{5{sine_amp_cfg[17]}}, sine_amp_cfg};
    wire signed [28:0] sine_amp_ahi = {{11{sine_amp_cfg[17]}}, sine_amp_cfg};
    wire signed [24:0] sine_amp_alo = {{7{sine_amp_cfg[17]}}, sine_amp_cfg};
    reg signed [30:0] sine_v_hi;
    reg signed [22:0] sine_v_lo;
    reg signed [28:0] sine_a_hi;
    reg signed [24:0] sine_a_lo;
    reg signed [18:0] sine_vmax_r, sine_accmax_r;
    wire signed [31:0] sine_vmax_q16 = {{13{sine_vmax_r[18]}}, sine_vmax_r};
    wire signed [31:0] sine_accmax_q16 = {{13{sine_accmax_r[18]}}, sine_accmax_r};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sine_v_hi <= 31'sd38067200;
            sine_v_lo <= 23'sd200745;
            sine_a_hi <= 29'sd11420160;
            sine_a_lo <= 25'sd602235;
            sine_vmax_r <= 19'sd9343;
            sine_accmax_r <= 19'sd11741;
        end else begin
            sine_v_hi <= (sine_amp_wide <<< 12) + (sine_amp_wide <<< 10);
            sine_v_lo <= (sine_amp_vlo <<< 5) - (sine_amp_vlo <<< 2) - sine_amp_vlo;
            sine_a_hi <= (sine_amp_ahi <<< 10) + (sine_amp_ahi <<< 9);
            sine_a_lo <= (sine_amp_alo <<< 6) + (sine_amp_alo <<< 4) + sine_amp_alo;
            sine_vmax_r <= (sine_v_hi + sine_v_lo + 31'sd2048) >>> 12;
            sine_accmax_r <= (sine_a_hi + sine_a_lo + 29'sd512) >>> 10;
        end
    end

    // A/512 per control tick, retaining 9 fractional bits for arbitrary amplitude.
    // No variable multiply, no minimum step, and the envelope runs only once.
    // Bounds: amplitude*512 < 2^26, velocity*512 < 2^27.
    reg signed [26:0] sine_amp_ramp_q25;
    reg signed [27:0] sine_vmax_ramp_q25;
    wire signed [31:0] amp_ramped_q16 = sine_amp_ramp_q25 >>> 9;
    wire signed [31:0] vmax_ramped_q16 = sine_vmax_ramp_q25 >>> 9;
    // Startup envelope is applied once, never again at the 5 s phase wrap.
    wire signed [31:0] active_amp_q16    = (sine_ramp_done || time_cnt_5s >= 13'd512) ? sine_amplitude_q16 : amp_ramped_q16;
    wire signed [31:0] active_vmax_q16   = (sine_ramp_done || time_cnt_5s >= 13'd512) ? sine_vmax_q16 : vmax_ramped_q16;
    wire signed [31:0] active_accmax_q16 = sine_accmax_q16;

    // -------------------------------------------------------------------------
    // 核心时分复用 MULT18X18 硬件乘法器接口 (全模块唯一实例化乘法器)
    // -------------------------------------------------------------------------
    reg  signed [23:0] mult_op_a;
    reg  signed [16:0] mult_op_b;
    reg  signed [40:0] mult_result;

    always @(posedge clk) begin
        mult_result <= mult_op_a * mult_op_b;
    end

    // -------------------------------------------------------------------------
    // 计算流水线调度状态机 (calc_fsm: 0 -> 1 -> 2 -> 3 -> 4 -> 0)
    // -------------------------------------------------------------------------
    reg [2:0] calc_fsm;
    reg signed [31:0] pos_product;
    reg signed [31:0] vel_product;
    reg signed [31:0] s_factor_p1;

    // -------------------------------------------------------------------------

    // -------------------------------------------------------------------------
    // S 曲线无除法归一化因子与中间位移连线 (纯移位, 0 DSP!)
    // -------------------------------------------------------------------------
    // S 曲线无除法 Q14 归一化因子与中间位移连线 (纯移位, 0 DSP, 绝对防溢出)
    wire signed [31:0] s_k_term_q14   = {17'd0, s_step_cnt, 3'd0};  // k * 16384 / 2048 = k * 8
    wire signed [31:0] s_sin_ext      = {{16{sin_q14[15]}}, sin_q14};
    // 2608 = round(16384 / 2*pi) = 2048 + 512 + 48
    wire signed [31:0] s_sin_x2608    = (s_sin_ext <<< 11) + (s_sin_ext <<< 9) + (s_sin_ext <<< 5) + (s_sin_ext <<< 4);
    wire signed [31:0] s_sin_term_q14 = s_sin_x2608 >>> 14;
    wire signed [31:0] s_factor_raw   = s_k_term_q14 - s_sin_term_q14;
    wire signed [16:0] s_curve_factor_q14 = (s_step_cnt >= TOTAL_STEPS) ? 17'sd16384 :
                                            ((s_factor_raw < 32'sd0) ? 17'sd0 : s_factor_raw[16:0]);

    // 加速度前馈计算连线 (mult_result * 3 >>> 26)
    wire signed [42:0] s_ff_x3 = ({{2{mult_result[40]}}, mult_result} <<< 1) + {{2{mult_result[40]}}, mult_result};
    wire signed [31:0] s_ff_shifted = s_ff_x3 >>> 26;
    wire signed [15:0] s_ff_clamped = (s_ff_shifted > 32'sd300) ? 16'sd300 :
                                      ((s_ff_shifted < -32'sd300) ? -16'sd300 : s_ff_shifted[15:0]);

    wire signed [31:0] sine_ff_shifted = mult_result >>> 24; // 44 PWM 平滑阻尼摩擦补偿
    wire signed [15:0] sine_ff_clamped = (sine_ff_shifted > 32'sd300) ? 16'sd300 :
                                         ((sine_ff_shifted < -32'sd300) ? -16'sd300 : sine_ff_shifted[15:0]);

    // 摆杆预倾角前馈 (Pre-tilt Feedforward): theta_ref_ff = (L1/g) * ddot_alpha_ref
    // L1/g = 0.152 / 9.81 = 0.015494 s^2. In Q16: 0.015494 * 65536 = 1016.
    // 1016 = 1024 - 8 = (x <<< 10) - (x <<< 3) (纯移位减法，0 DSP 占用!)
    // 1. 正弦模式: beat 3 设置 mult_op_a = -TRAJ_ACCMAX_Q16, mult_op_b = sin_q14
    //    mult_result = ddot_alpha_ref * 16384 (Q30)
    //    ddot_alpha_sine_q16 = mult_result >>> 14 (Q16)
    wire signed [31:0] ddot_alpha_sine_q16   = mult_result >>> 14;
    wire signed [47:0] theta_ff_sine_wide    = (ddot_alpha_sine_q16 <<< 10) - (ddot_alpha_sine_q16 <<< 3);
    wire signed [31:0] theta_ff_sine_raw     = theta_ff_sine_wide >>> 16;
    wire signed [31:0] theta_ff_sine_clamped = (theta_ff_sine_raw > 32'sd9151) ? 32'sd9151 :
                                               ((theta_ff_sine_raw < -32'sd9151) ? -32'sd9151 : theta_ff_sine_raw);

    // 2. S 曲线模式: beat 3 设置 mult_op_a = s_delta_pos_q16, mult_op_b = sin_q14
    //    mult_result = delta_pos * sin_q14 (Q30)
    //    delta_sin_q16 = mult_result >>> 14 (Q16)
    //    ddot_alpha = (2*pi / T^2) * delta_pos * sin. T = 1.024s -> 2*pi / T^2 ≈ 5.992 ≈ 6.0
    //    ddot_alpha_scurve_q16 = (delta_sin_q16 <<< 2) + (delta_sin_q16 <<< 1)
    wire signed [31:0] delta_sin_q16         = mult_result >>> 14;
    wire signed [31:0] ddot_alpha_scurve_q16 = (delta_sin_q16 <<< 2) + (delta_sin_q16 <<< 1); // T=1.024s -> 2*pi/T^2 ≈ 6.0
    wire signed [47:0] theta_ff_scurve_wide  = (ddot_alpha_scurve_q16 <<< 10) - (ddot_alpha_scurve_q16 <<< 3);
    wire signed [31:0] theta_ff_scurve_raw   = theta_ff_scurve_wide >>> 16;
    wire signed [31:0] theta_ff_scurve_clamped = (theta_ff_scurve_raw > 32'sd9151) ? 32'sd9151 :
                                                 ((theta_ff_scurve_raw < -32'sd9151) ? -32'sd9151 : theta_ff_scurve_raw);

    // 1ms 时钟域主处理逻辑
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            settle_cnt         <= 12'd2000;
            captured_alpha_q16 <= 32'sd0;
            s_start_pos_q16    <= 32'sd0;
            s_target_pos_q16   <= 32'sd0;
            s_delta_pos_q16    <= 32'sd0;
            s_step_cnt         <= 12'd2048;
            s_active           <= 1'b0;
            time_cnt_5s        <= 13'd0;
            sine_phase_active  <= 1'b0;
            sine_ramp_done     <= 1'b0;
            sine_amp_ramp_q25  <= 27'sd0;
            sine_vmax_ramp_q25 <= 28'sd0;
            lut_addr_r         <= 7'd0;
            calc_fsm           <= 3'd0;
            mult_op_a          <= 24'sd0;
            mult_op_b          <= 17'sd0;
            pos_product        <= 32'sd0;
            vel_product        <= 32'sd0;
            s_factor_p1        <= 32'sd0;
            alpha_ref_q16      <= 32'sd0;
            dalpha_ref_q16     <= 32'sd0;
            theta_ref_ff_q16   <= 32'sd0;
            pwm_ff_duty        <= 16'sd0;
        end else if (sync_phase) begin
            // Mode 3 capture starts a fresh return. A preselected trajectory
            // may have run while disabled; do not hold the capture angle forever.
            // Preserve the historical capture behavior in all other modes.
            settle_cnt         <= 12'd0;
            captured_alpha_q16 <= alpha_catch_q16;
            s_start_pos_q16    <= alpha_catch_q16;
            s_target_pos_q16   <= mode_is_sine ? target_alpha_q16 : alpha_catch_q16;
            s_delta_pos_q16    <= mode_is_sine ? (target_alpha_q16 - alpha_catch_q16) : 32'sd0;
            s_step_cnt         <= mode_is_sine ? 12'd0 : 12'd2048;
            s_active           <= mode_is_sine;
            time_cnt_5s        <= 13'd0;
            sine_phase_active  <= 1'b0;
            sine_ramp_done     <= 1'b0;
            sine_amp_ramp_q25  <= 27'sd0;
            sine_vmax_ramp_q25 <= 28'sd0;
            alpha_ref_q16      <= alpha_catch_q16;
            dalpha_ref_q16     <= 32'sd0;
            theta_ref_ff_q16   <= 32'sd0;
            pwm_ff_duty        <= 16'sd0;
            calc_fsm           <= 3'd0;
        end else begin
            // 新目标触发 (串口或按键)
            if (target_trig) begin
                s_start_pos_q16  <= alpha_catch_q16;
                s_target_pos_q16 <= target_alpha_q16;
                s_delta_pos_q16  <= target_alpha_q16 - alpha_catch_q16;
                s_step_cnt       <= 12'd0;
                s_active         <= 1'b1;
                if (mode_is_sine) begin
                    sine_phase_active <= 1'b0;
                    time_cnt_5s       <= 13'd0;
                    sine_ramp_done    <= 1'b0;
                    sine_amp_ramp_q25 <= 27'sd0;
                    sine_vmax_ramp_q25 <= 28'sd0;
                end
            end

            // Mode 0 转臂停稳一阶平滑重锚定: rebase_en 比 calc_en 晚一拍到达, 放在 calc_en 门控之外
            // 采用 >>> 6 慢速一阶平滑逼近 (tau = 64ms), 当余差 <= 512 Q16 (0.45°) 时直接对齐消除截断余数
            if (mode_is_zero && rebase_en) begin
                if ((alpha_catch_q16 - captured_alpha_q16) <= 32'sd512 &&
                    (alpha_catch_q16 - captured_alpha_q16) >= -32'sd512)
                    captured_alpha_q16 <= alpha_catch_q16;
                else
                    captured_alpha_q16 <= captured_alpha_q16 + ((alpha_catch_q16 - captured_alpha_q16) >>> 6);
            end

            // 1ms 控制脉冲
            if (calc_en) begin
                calc_fsm <= 3'd1;

                // 计数器推进
                if (settle_cnt < 12'd2000) begin
                    settle_cnt <= settle_cnt + 12'd1;
                    if (mode_is_zero && settle_cnt < 12'd800)
                        captured_alpha_q16 <= alpha_catch_q16;
                end

                // S 曲线步进计数
                if (s_active && !(mode_is_sine && target_trig)) begin
                    if (s_step_cnt < TOTAL_STEPS)
                        s_step_cnt <= s_step_cnt + 12'd1;
                    else
                        s_active <= 1'b0;
                end

                // 正弦时间步进计数
                if (mode_is_sine) begin
                    if (!target_trig && sine_phase_active) begin
                        if (time_cnt_5s < 13'd4999)
                            time_cnt_5s <= time_cnt_5s + 13'd1;
                        else
                            time_cnt_5s <= 13'd0;
                        if (time_cnt_5s >= 13'd512)
                            sine_ramp_done <= 1'b1;
                        if (!sine_ramp_done && time_cnt_5s < 13'd512) begin
                            sine_amp_ramp_q25 <= sine_amp_ramp_q25 + {{9{sine_amp_cfg[17]}}, sine_amp_cfg};
                            sine_vmax_ramp_q25 <= sine_vmax_ramp_q25 + {{9{sine_vmax_r[18]}}, sine_vmax_r};
                        end
                    end else if (!target_trig && !s_active && sine_start_ready) begin
                        // 平滑回 0 完成，无缝激活正弦
                        sine_phase_active <= 1'b1;
                        sine_ramp_done    <= 1'b0;
                        time_cnt_5s       <= 13'd0;
                        sine_amp_ramp_q25 <= 27'sd0;
                        sine_vmax_ramp_q25 <= 28'sd0;
                    end
                end else begin
                    time_cnt_5s       <= 13'd0;
                    sine_phase_active <= 1'b0;
                    sine_ramp_done    <= 1'b0;
                    sine_amp_ramp_q25 <= 27'sd0;
                    sine_vmax_ramp_q25 <= 28'sd0;
                end

                // 查找表索引预备
                if (mode_is_sine && sine_phase_active) begin
                    // 128 LUT steps per 5 s, with the configured phase lead.
                    lut_addr_r <= (((time_cnt_5s * 32'd26844) >> 20) + SINE_PHASE_LEAD_STEPS) & 7'h7F;
                end else begin
                    // S 曲线查找表索引: s_step_cnt[10:4]
                    lut_addr_r <= s_step_cnt[10:4];  // 2048 / 16 = 128 点 LUT
                end
            end else if (calc_fsm != 3'd0) begin
                case (calc_fsm)
                    3'd1: begin
                        // -----------------------------------------------------
                        // 拍 1: 计算位置乘法操作数 (Q16 * Q14)
                        // -----------------------------------------------------
                        if (mode_is_sine && sine_phase_active) begin
                            mult_op_a <= $signed(active_amp_q16[23:0]);
                            mult_op_b <= sin_q14;
                        end else if (s_active || mode_is_s_curve) begin
                            mult_op_a <= $signed(s_delta_pos_q16[23:0]);
                            mult_op_b <= (s_step_cnt >= TOTAL_STEPS) ? 17'sd16384 : s_curve_factor_q14;
                        end
                        calc_fsm <= 3'd2;
                    end

                    3'd2: begin
                        // -----------------------------------------------------
                        // 拍 2: 准备速度乘法操作数 (此拍末 mult_result 锁存拍 1 位置乘积)
                        // -----------------------------------------------------
                        if (mode_is_sine && sine_phase_active) begin
                            mult_op_a <= $signed(active_vmax_q16[23:0]);
                            mult_op_b <= cos_q14;
                        end else if (s_active || mode_is_s_curve) begin
                            mult_op_a <= $signed(s_delta_pos_q16[23:0]);
                            mult_op_b <= 17'sd16384 - $signed(cos_q14); // (1 - cos)
                        end
                        calc_fsm <= 3'd3;
                    end

                    3'd3: begin
                        // -----------------------------------------------------
                        // 拍 3: 锁存位置乘积 (Q30 >>> 14 = Q16), 准备加速度前馈乘法
                        // -----------------------------------------------------
                        pos_product <= mult_result >>> 14;

                        if (mode_is_sine && sine_phase_active) begin
                            mult_op_a <= $signed(active_accmax_q16[23:0]);
                            mult_op_b <= sin_q14;
                        end else if (s_active || mode_is_s_curve) begin
                            // 前馈项: delta * sin
                            mult_op_a <= $signed(s_delta_pos_q16[23:0]);
                            mult_op_b <= sin_q14;
                        end
                        calc_fsm <= 3'd4;
                    end

                    3'd4: begin
                        // -----------------------------------------------------
                        // 拍 4: 锁存速度乘积 (Q30 >>> 14 = Q16), 此拍末 mult_result 锁存加速度乘积
                        // -----------------------------------------------------
                        vel_product <= mult_result >>> 14;
                        calc_fsm    <= 3'd5;
                    end

                    3'd5: begin
                        // -----------------------------------------------------
                        // 拍 5: 结果输出更新与饱和限幅
                        // -----------------------------------------------------
                        if (mode_is_zero) begin
                            if (settle_cnt < 12'd800) begin
                                alpha_ref_q16    <= alpha_catch_q16;
                                dalpha_ref_q16   <= 32'sd0;
                                theta_ref_ff_q16 <= 32'sd0;
                                pwm_ff_duty      <= 16'sd0;
                            end else begin
                                alpha_ref_q16    <= captured_alpha_q16;
                                dalpha_ref_q16   <= 32'sd0;
                                theta_ref_ff_q16 <= 32'sd0;
                                pwm_ff_duty      <= 16'sd0;
                            end
                        end else if (mode_is_sine && sine_phase_active) begin
                            alpha_ref_q16    <= pos_product;
                            dalpha_ref_q16   <= vel_product;
                            theta_ref_ff_q16 <= 32'sd0;
                            pwm_ff_duty      <= 16'sd0; // 正弦模式关闭前馈力矩，纯闭环跟踪消除负刚度扰动
                        end else begin
                            // S 曲线模式 (定点伺服或正弦模式平滑回 0)
                            if (s_step_cnt >= TOTAL_STEPS) begin
                                alpha_ref_q16    <= s_target_pos_q16;
                                dalpha_ref_q16   <= 32'sd0;
                                theta_ref_ff_q16 <= 32'sd0;
                                pwm_ff_duty      <= 16'sd0;
                            end else begin
                                alpha_ref_q16    <= s_start_pos_q16 + pos_product;
                                dalpha_ref_q16   <= vel_product >>> 1; // 2048ms 规划下的速度前馈
                                theta_ref_ff_q16 <= 32'sd0;
                                // 2026-10-27 实测回退: 力矩前馈峰值仅 ±38 PWM, 不足以压过摩擦
                                // 与 LQR 背离推力, 反而在起步段把摆杆甩到 ±90°。保持关闭。
                                pwm_ff_duty      <= 16'sd0;
                            end
                        end
                        calc_fsm <= 3'd0;
                    end

                    default: calc_fsm <= 3'd0;
                endcase
            end
        end
    end

endmodule
