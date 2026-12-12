# 旋转倒立摆 FPGA 姿态控制与神经网络实机测试

基于高云 **GW2A-55C（GW2A-LV55PG484C8/I7）FPGA** 与 **J280 旋转倒立摆套件**的姿态控制系统。本仓库是在 2026 全国大学生嵌入式芯片与系统设计竞赛（FPGA 赛道选题一）原 LQR/LQI 工程基础上的赛后迭代版本，主要用于测试定点神经网络控制器在 FPGA 板端的部署与实机控制效果。

## 主要功能

- **经典控制与硬件底层（Verilog）**
  - 并行 ADC 摆杆角度采集、4000 CPR 正交编码器测速、20 kHz PWM 电机驱动。
  - 能量起摆、LQI/LQR 自平衡控制与看门狗保护逻辑。
- **Q8.8 定点神经网络推理核（`mlp_controller.v`）**
  - 网络结构：`12-dim -> HardGRU(24) -> FC1(48, ReLU) -> FC2(32, ReLU) -> FC_OUT(1)`，共 6,041 个 `int16` 参数。
  - 0 DSP 占用实现 16×16 有符号精确乘法，50 MHz 下单次推理约 134 μs（1 ms 控制周期）。
  - 双 Bank 乒乓 BSRAM 存储，支持通过串口在线写入权重与切换。
- **实机标定、GPU 训练与上位机工具（Python / PyTorch / Triton）**
  - 基于实机采集数据标定摩擦与传感器噪声参数（`simulation/calibrate_real_hw.py`）。
  - 使用自定义 Triton 融合算子在 GPU 上进行与 Verilog RTL 一致的 Q8.8 定点 BPTT 闭环训练（`simulation/triton_ops.py`、`simulation/train_nn_v2.py`）。
  - 3 Mbps / 1000 Hz 二进制串口遥测、权重导出与硬件在环测试脚本（`tools/`）。

## 目录结构

```text
.
├── furuta_lqr_ctrl/    # 高云 FPGA 工程、Verilog RTL 源码、权重 hex 及仿真文件
├── simulation/         # 动力学建模、实机参数标定、Triton 融合算子与定点网络训练
├── tools/              # 权重导出、3Mbps 二进制串口遥测、HIL 测试与上位机 GUI
└── run_gui.bat         # Windows 上位机快捷启动脚本
```

## 当前测试状态

- 定点神经网络控制器已完成综合、布局布线并烧录至 GW2A-55C 开发板实机运行。
- 当前实机控制效果与原 LQR 控制器相近，后续继续围绕抗扰动和稳态精度优化。
