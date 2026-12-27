# compare_qkv_first3.py
import os
import glob
import argparse
import numpy as np

def load_float_bin(path):
    with open(path, "rb") as f:
        arr = np.fromfile(f, dtype=np.float32)
    return arr

def try_load_py_token(per_token_dir, L, t, kind, cols):
    """
    kind: 'q' / 'k' / 'v'
    支持多种命名：Lxx_q_t000.bin、Lxx_Q_t000.bin、q_Lxx_t000.bin 等常见格式
    """
    cand = [
        os.path.join(per_token_dir, f"L{L:02d}_{kind}_t{t:03d}.bin"),
        os.path.join(per_token_dir, f"L{L:02d}_{kind.upper()}_t{t:03d}.bin"),
        os.path.join(per_token_dir, f"{kind}_L{L:02d}_t{t:03d}.bin"),
        os.path.join(per_token_dir, f"{kind.upper()}_L{L:02d}_t{t:03d}.bin"),
    ]
    for p in cand:
        if os.path.exists(p):
            arr = load_float_bin(p)
            if arr.size != cols:
                raise ValueError(f"[PY] token file shape mismatch: {p} size={arr.size}, need {cols}")
            return arr
    return None

def load_py_matrix(py_dir, L, kind, T, cols):
    """
    优先读按 token 的文件；否则读整块 Lxx_{kind}.bin（大小= R×cols），截取前 T 行。
    返回形状 (T, cols)
    """
    rows = []
    # 先试按 token
    ok = True
    for t in range(T):
        arr = try_load_py_token(py_dir, L, t, kind, cols)
        if arr is None:
            ok = False
            break
        rows.append(arr)
    if ok and rows:
        return np.stack(rows, axis=0)

    # 再试整块
    cand = [
        os.path.join(py_dir, f"L{L:02d}_{kind}.bin"),
        os.path.join(py_dir, f"L{L:02d}_{kind.upper()}.bin"),
        os.path.join(py_dir, f"{kind}_L{L:02d}.bin"),
        os.path.join(py_dir, f"{kind.upper()}_L{L:02d}.bin"),
    ]
    for p in cand:
        if os.path.exists(p):
            flat = load_float_bin(p)
            if flat.size % cols != 0:
                raise ValueError(f"[PY] block file shape mismatch: {p} size={flat.size}, cols={cols}")
            R = flat.size // cols
            if R < T:
                raise ValueError(f"[PY] block file rows={R} < needed T={T} : {p}")
            mat = flat.reshape(R, cols)[:T, :]
            return mat

    raise FileNotFoundError(f"[PY] cannot find {kind} for L{L:02d} (token-wise or block)")

def load_cpp_matrix(cpp_dir, L, kind, T, cols):
    """
    C++ dump 通常是整块 Lxx_{kind}.bin，大小=R×cols（R 可能很大，比如 67）。
    这里自动截取前 T 行。
    """
    cand = [
        os.path.join(cpp_dir, f"L{L:02d}_{kind}.bin"),
        os.path.join(cpp_dir, f"L{L:02d}_{kind.upper()}.bin"),
        os.path.join(cpp_dir, f"{kind}_L{L:02d}.bin"),
        os.path.join(cpp_dir, f"{kind.upper()}_L{L:02d}.bin"),
    ]
    for p in cand:
        if os.path.exists(p):
            flat = load_float_bin(p)
            if flat.size % cols != 0:
                raise ValueError(f"[CPP] block file shape mismatch: {p} size={flat.size}, cols={cols}")
            R = flat.size // cols
            if R < T:
                raise ValueError(f"[CPP] rows={R} < needed T={T} : {p}")
            return flat.reshape(R, cols)[:T, :]
    raise FileNotFoundError(f"[CPP] cannot find {kind} for L{L:02d}")

def compare_block(name, A, B, atol, rtol):
    """
    A,B: shape (T, cols)
    返回：mismatches, max_abs, max_rel
    """
    if A.shape != B.shape:
        raise ValueError(f"{name} shape mismatch: {A.shape} vs {B.shape}")
    diff = np.abs(A - B)
    rel = diff / np.maximum(np.abs(B), 1e-12)
    mism = np.logical_and(diff > atol, rel > rtol)
    mismatches = int(mism.sum())
    max_abs = float(diff.max(initial=0.0))
    max_rel = float(rel.max(initial=0.0))
    return mismatches, max_abs, max_rel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", required=True, help="Python KV/Q dump dir")
    ap.add_argument("--cpp", required=True, help="C++ KV/Q dump dir")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=3, help="只比较前 T 个 token")
    ap.add_argument("--n-head", type=int, default=32)
    ap.add_argument("--n-kv-head", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--atol", type=float, default=7.8125e-3)
    ap.add_argument("--rtol", type=float, default=7e-3)
    args = ap.parse_args()

    T = args.seq_len
    q_dim = args.n_head * args.head_dim          # 32*128 = 4096
    kv_dim = args.n_kv_head * args.head_dim      # 8*128 = 1024

    total_mis = {"q":0, "k":0, "v":0}

    print(f"[INFO] Compare first {T} tokens  | q_dim={q_dim} kv_dim={kv_dim}  (atol={args.atol}, rtol={args.rtol})")

    for L in range(args.layers):
        # Q
        q_py  = load_py_matrix(args.py , L, "q", T, q_dim)
        q_cpp = load_cpp_matrix(args.cpp, L, "q", T, q_dim)
        q_m, q_ma, q_mr = compare_block(f"L{L:02d} Q", q_cpp, q_py, args.atol, args.rtol)

        # K
        k_py  = load_py_matrix(args.py , L, "k", T, kv_dim)
        k_cpp = load_cpp_matrix(args.cpp, L, "k", T, kv_dim)
        k_m, k_ma, k_mr = compare_block(f"L{L:02d} K", k_cpp, k_py, args.atol, args.rtol)

        # V
        v_py  = load_py_matrix(args.py , L, "v", T, kv_dim)
        v_cpp = load_cpp_matrix(args.cpp, L, "v", T, kv_dim)
        v_m, v_ma, v_mr = compare_block(f"L{L:02d} V", v_cpp, v_py, args.atol, args.rtol)

        total_mis["q"] += q_m
        total_mis["k"] += k_m
        total_mis["v"] += v_m

        print(f"[L{L:02d}] Q: mism={q_m}/{T*q_dim}  max_abs={q_ma:.6g}  max_rel={q_mr:.6g} | "
              f"K: mism={k_m}/{T*kv_dim}  max_abs={k_ma:.6g}  max_rel={k_mr:.6g} | "
              f"V: mism={v_m}/{T*kv_dim}  max_abs={v_ma:.6g}  max_rel={v_mr:.6g}")

    print(f"[SUMMARY] mismatches  Q={total_mis['q']}  K={total_mis['k']}  V={total_mis['v']} "
          f"(of total elements: Q={args.layers*T*q_dim}, K/V={args.layers*T*kv_dim})")

if __name__ == "__main__":
    main()