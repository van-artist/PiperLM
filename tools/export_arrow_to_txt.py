#!/usr/bin/env python3
# tools/export_arrow_to_txt.py
# 用法示例：
# python tools/export_arrow_to_txt.py \
#   data/wikitext-test.arrow \
#   data/ppl_input.txt \
#   --column text --limit 100 --sample --seed 42

import argparse
import random
from datasets import Dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arrow_path", help=".arrow 文件路径（HF Dataset.from_file 可读）")
    ap.add_argument("out_txt", help="输出 txt 文件路径（每行一条样本）")
    ap.add_argument("--column", default="text", help="要导出的列名（默认 text）")
    ap.add_argument("--limit", type=int, default=None, help="最多导出多少条（默认全部）")
    ap.add_argument("--sample", action="store_true", help="随机采样（需配合 --limit）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    args = ap.parse_args()

    ds = Dataset.from_file(args.arrow_path)
    if args.column not in ds.column_names:
        print(f"[WARN] 列 '{args.column}' 不存在，改用 '{ds.column_names[0]}'")
        args.column = ds.column_names[0]

    texts = ds[args.column]

    # 基本清洗：合并换行、strip、过滤空白
    cleaned = []
    for t in texts:
        if not isinstance(t, str):
            continue
        s = t.replace("\r\n", " ").replace("\n", " ").strip()
        if s:
            cleaned.append(s)

    kept = len(cleaned)

    # 选择样本：优先无采样截断；如需随机则 sample
    if args.limit is not None:
        if args.sample:
            random.seed(args.seed)
            if args.limit <= kept:
                cleaned = random.sample(cleaned, args.limit)
            else:
                # 不够就有放回采样；若 cleaned 为空则结果为空
                cleaned = [random.choice(cleaned) for _ in range(args.limit)] if cleaned else []
        else:
            cleaned = cleaned[:args.limit]

    with open(args.out_txt, "w", encoding="utf-8") as f:
        for line in cleaned:
            f.write(line + "\n")

    print(f"[OK] loaded={len(texts)}, kept_nonempty={kept}, written={len(cleaned)} -> {args.out_txt}")

if __name__ == "__main__":
    main()