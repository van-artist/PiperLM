import struct
import sys

def read_tokenizer(tokenizer_path, vocab_size, show_all=False):
    with open(tokenizer_path, "rb") as f:
        max_token_length = struct.unpack("<i", f.read(4))[0]
        print(f"🧠 maxTokenLength = {max_token_length}")
        print(f"📦 vocabSize      = {vocab_size}")

        print("\n📑 Vocab entries:")
        for i in range(vocab_size):
            score_bytes = f.read(4)
            length_bytes = f.read(4)
            if not score_bytes or not length_bytes:
                print(f"[ERROR:] 文件在第 {i} 个 token 截断")
                break

            score = struct.unpack("<f", score_bytes)[0]
            length = struct.unpack("<i", length_bytes)[0]
            token = f.read(length).decode("utf-8", errors="replace")

            if show_all or i < 20:
                print(f"[{i:4d}] token: '{token}', score: {score:.5f}")

        if not show_all:
            print("\n🔍 ...（仅显示前20项，使用 --all 查看全部）")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python read_tokenizer.py <tokenizer.bin> <vocab_size> [--all]")
        sys.exit(1)

    tokenizer_path = sys.argv[1]
    vocab_size = int(sys.argv[2])
    show_all = len(sys.argv) > 3 and sys.argv[3] == "--all"

    read_tokenizer(tokenizer_path, vocab_size, show_all)
