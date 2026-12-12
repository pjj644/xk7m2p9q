"""Export deployed weights and ModelSim bit-exact test vectors for Step 3 v2 NN Controller.

Deployed model: StatefulMultiHorizonNNQ88
Parameters (int16):
  1. gru_z_w:  (24, 36) -> 864 words  [0..863]
  2. gru_z_b:  (24,)    -> 24 words   [864..887]
  3. gru_r_w:  (24, 36) -> 864 words  [888..1751]
  4. gru_r_b:  (24,)    -> 24 words   [1752..1775]
  5. gru_n_w:  (24, 36) -> 864 words  [1776..2639]
  6. gru_n_b:  (24,)    -> 24 words   [2640..2663]
  7. fc1_w:    (48, 36) -> 1728 words [2664..4391]
  8. fc1_b:    (48,)    -> 48 words   [4392..4439]
  9. fc2_w:    (32, 48) -> 1536 words [4440..5975]
  10. fc2_b:   (32,)    -> 32 words   [5976..6007]
  11. fc_out_w:(1, 32)  -> 32 words   [6008..6039]
  12. fc_out_b:(1,)     -> 1 word     [6040..6040]
Total: 6,041 words (int16), 12,082 bytes
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulation.nn_v2_ctrl import StatefulMultiHorizonNNQ88, MultiScalePreprocQ88


def export_weights_and_vectors():
    pt_path = "simulation/mlp_ctrl_v2_q88.pt"
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Model file {pt_path} not found")

    ckpt = torch.load(pt_path, map_location="cpu")
    model = StatefulMultiHorizonNNQ88()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    d = model.export_deployed_integer_dict()
    
    # Ordered list of layer tensors
    tensor_order = [
        ("gru_z_w", d["gru_z_w"]),
        ("gru_z_b", d["gru_z_b"]),
        ("gru_r_w", d["gru_r_w"]),
        ("gru_r_b", d["gru_r_b"]),
        ("gru_n_w", d["gru_n_w"]),
        ("gru_n_b", d["gru_n_b"]),
        ("fc1_w",   d["fc1_w"]),
        ("fc1_b",   d["fc1_b"]),
        ("fc2_w",   d["fc2_w"]),
        ("fc2_b",   d["fc2_b"]),
        ("fc_out_w",d["fc_out0_w"]),
        ("fc_out_b",d["fc_out0_b"]),
    ]

    flat_words = []
    offsets = {}
    curr_addr = 0
    for name, arr in tensor_order:
        flat = arr.flatten().astype(np.int32).tolist()
        offsets[name] = {"start": curr_addr, "len": len(flat), "end": curr_addr + len(flat) - 1}
        flat_words.extend(flat)
        curr_addr += len(flat)

    assert len(flat_words) == 6041, f"Expected 6041 words, got {len(flat_words)}"
    print(f"Total deployed words: {len(flat_words)}")
    for name, info in offsets.items():
        print(f"  {name:10s}: addr [{info['start']:4d} .. {info['end']:4d}], len={info['len']:4d}")

    # Write unified hex file
    hex_path = "furuta_lqr_ctrl/src/nn_v2_weights.hex"
    os.makedirs(os.path.dirname(hex_path), exist_ok=True)
    with open(hex_path, "w", encoding="utf-8") as f:
        for w in flat_words:
            w_u16 = int(w) & 0xFFFF
            f.write(f"{w_u16:04X}\n")
    print(f"Wrote unified hex weights to {hex_path}")

    # Generate ModelSim verification test vectors
    # 64 diverse test cases:
    # 1. Zero initial state
    # 2. Sequential closed-loop trajectory with continuous hidden state evolution
    # 3. Large angular deviations and bias sweeps
    # 4. Critical boundary cases (deadband boundaries, saturation boundaries)
    torch.manual_seed(42)
    np.random.seed(42)

    preproc = MultiScalePreprocQ88()
    preproc.reset(1, torch.device("cpu"))

    test_vectors = []
    h_curr = torch.zeros(1, 24, dtype=torch.int64)

    # 10 steps of random zero/near-zero initializations
    # 30 steps of continuous motion
    # 24 steps of corner cases
    test_cases_raw = []
    for step in range(64):
        if step < 5:
            # Clean upright zero-drift
            th = np.random.randint(-20, 21)
            dth = np.random.randint(-15, 16)
            al = np.random.randint(-50, 51)
            dal = np.random.randint(-5, 6)
            u_prev = np.random.randint(-14, 15)
        elif step < 40:
            # Dynamic movement
            th = np.random.randint(-3000, 3001)
            dth = np.random.randint(-2000, 2001)
            al = np.random.randint(-8000, 8001)
            dal = np.random.randint(-200, 201)
            u_prev = np.random.randint(-2000, 2001)
        else:
            # Edge / extreme cases
            th = np.random.choice([-32768, 32767, -4000, 4000, 0, 515, -515])
            dth = np.random.choice([-32768, 32767, -10000, 10000, 0])
            al = np.random.choice([-8922, 8922, -1024, 1024, 0])
            dal = np.random.choice([-1000, 1000, -2, 2, 0])
            u_prev = np.random.choice([-2560, 2560, -14, 14, 0, -358, 358])

        th_i = torch.tensor([int(th)], dtype=torch.int64)
        dth_i = torch.tensor([int(dth)], dtype=torch.int64)
        al_i = torch.tensor([int(al)], dtype=torch.int64)
        dal_i = torch.tensor([int(dal)], dtype=torch.int64)
        u_prev_i = torch.tensor([int(u_prev)], dtype=torch.int64)

        x_i64 = preproc.step_int_exact(th_i, dth_i, al_i, dal_i, u_prev_i)
        u0_i64, u_all_i64, h_new = model.forward_step_int_exact(x_i64, h_curr)

        # PWM calculation: (u0_i64 * 25) >> 6 clamped to [-1000, 1000]
        pwm_raw = (u0_i64[0].item() * 25) >> 6
        pwm_duty = max(-1000, min(1000, pwm_raw))

        test_vectors.append({
            "step": step,
            # Inputs to preproc
            "theta_in_q16": int(th_i[0].item()),
            "dtheta_in_q16": int(dth_i[0].item()),
            "alpha_err_q16": int(al_i[0].item()),
            "dalpha_in_q16": int(dal_i[0].item()),
            "u_prev_q88": int(u_prev_i[0].item()),
            # 12 outputs of preproc (inputs to mlp_controller)
            "x": [int(x_i64[0, i].item()) for i in range(12)],
            # h_prev input to mlp_controller
            "h_prev": [int(h_curr[0, i].item()) for i in range(24)],
            # h_new output from mlp_controller
            "h_new": [int(h_new[0, i].item()) for i in range(24)],
            # mlp outputs
            "u0": int(u0_i64[0].item()),
            "pwm_duty": int(pwm_duty)
        })

        h_curr = h_new

    # Write test vectors JSON & plain text for ModelSim $readmemh / $fscanf
    sim_dir = "furuta_lqr_ctrl/sim_modelsim"
    os.makedirs(sim_dir, exist_ok=True)
    tb_vec_json = os.path.join(sim_dir, "nn_v2_tb_vectors.json")
    with open(tb_vec_json, "w", encoding="utf-8") as f:
        json.dump({"offsets": offsets, "vectors": test_vectors}, f, indent=2)
    print(f"Wrote {len(test_vectors)} test vectors to {tb_vec_json}")

    # Write hex vector files for Verilog TB
    tb_vec_hex = os.path.join(sim_dir, "nn_v2_tb_vectors.hex")
    with open(tb_vec_hex, "w", encoding="utf-8") as f:
        # Each line:
        #   theta_in_q16(8h) dtheta_in_q16(8h) alpha_err_q16(8h) dalpha_in_q16(8h) u_prev_q88(4h)
        #   12x exp_x(4h) 24x exp_h_prev(4h) 24x exp_h_new(4h) u0(4h) pwm_duty(4h)
        for vec in test_vectors:
            items = []
            items.append(f"{vec['theta_in_q16'] & 0xFFFFFFFF:08X}")
            items.append(f"{vec['dtheta_in_q16'] & 0xFFFFFFFF:08X}")
            items.append(f"{vec['alpha_err_q16'] & 0xFFFFFFFF:08X}")
            items.append(f"{vec['dalpha_in_q16'] & 0xFFFFFFFF:08X}")
            items.append(f"{vec['u_prev_q88'] & 0xFFFF:04X}")
            for val in vec["x"]:
                items.append(f"{val & 0xFFFF:04X}")
            for val in vec["h_prev"]:
                items.append(f"{val & 0xFFFF:04X}")
            for val in vec["h_new"]:
                items.append(f"{val & 0xFFFF:04X}")
            items.append(f"{vec['u0'] & 0xFFFF:04X}")
            items.append(f"{vec['pwm_duty'] & 0xFFFF:04X}")
            f.write(" ".join(items) + "\n")
    print(f"Wrote ModelSim format test vectors to {tb_vec_hex}")


if __name__ == "__main__":
    export_weights_and_vectors()
