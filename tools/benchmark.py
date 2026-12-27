import argparse
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from datasets import Dataset

def load_texts(path, k=5, seed=42):
    ds = Dataset.from_file(path)
    col = "text" if "text" in ds.column_names else ds.column_names[0]
    texts = [t for t in ds[col] if isinstance(t, str) and t.strip()]
    random.seed(seed)
    return random.sample(texts, min(k, len(texts)))

def run_bin(bin_path, args):
    p = subprocess.run([bin_path] + args, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout)
        sys.stderr.write(p.stderr)
        raise RuntimeError(f"command failed: {bin_path}")
    line = p.stdout.strip().splitlines()[-1].strip()
    return float(line)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    texts = load_texts(args.dataset)
    if not texts:
        parser.error("empty dataset")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt") as tmp:
        for text in texts:
            print(text.replace("\n", " ").strip(), file=tmp)
        tmp.flush()
        ppl = run_bin(args.build / "piperlm", ["ppl", args.model, "512", tmp.name])
        lat = run_bin(args.build / "piperlm", ["latency", args.model, "512", "8", tmp.name])
    print(f"Perplexity: {ppl:.4f}")
    print(f"Average Latency: {lat:.4f} seconds per sentence")

if __name__ == "__main__":
    main()
