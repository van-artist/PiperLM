import struct
import sys

def read_model_config(file_path):
    fmt = "<7i" 
    config_size = struct.calcsize(fmt)

    with open(file_path, "rb") as f:
        data = f.read(config_size)
        if len(data) != config_size:
            raise ValueError("模型文件过小，无法读取 CModelConfig")

        dim, ffn, layers, heads, kv_heads, vocab_size, max_seq_len = struct.unpack(fmt, data)

        print("模型配置:")
        print(f"  dim             = {dim}")
        print(f"  feedForwardDim  = {ffn}")
        print(f"  numLayers       = {layers}")
        print(f"  numHeads        = {heads}")
        print(f"  numKvHeads      = {kv_heads}")
        print(f"  vocabSize       = {abs(vocab_size)} (shared: {'yes' if vocab_size > 0 else 'no'})")
        print(f"  maxSeqLen       = {max_seq_len}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python read_config.py <模型路径>")
        sys.exit(1)

    read_model_config(sys.argv[1])
