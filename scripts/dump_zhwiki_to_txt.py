import os
import argparse
from datasets import load_dataset


def normalize_text(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n").strip()
    return t


def guess_text_key(example: dict) -> str:
    # ROOTS 通常是 "text"，但做一个兜底
    for k in ("text", "content", "article", "raw", "document"):
        if k in example and isinstance(example[k], str):
            return k
    # 找不到就报错，提示 keys
    raise KeyError(f"Cannot find a text field in example keys: {list(example.keys())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data_cache/data.txt", help="Output txt path")
    ap.add_argument("--max_docs", type=int, default=50000, help="Max number of documents to dump")
    ap.add_argument("--max_chars", type=int, default=0, help="Stop after dumping this many characters (0=disable)")
    ap.add_argument("--print_every", type=int, default=1000, help="Print progress every N docs")
    ap.add_argument("--seed", type=int, default=1337, help="Seed for streaming shuffle")
    ap.add_argument("--shuffle_buffer", type=int, default=10000, help="Buffer size for streaming shuffle (0=disable)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # 1) streaming load
    ds = load_dataset(
        "bigscience-data/roots_zh-cn_wikipedia",
        split="train",
        streaming=True,
    )

    # 2) 可选：在 streaming 模式下做 shuffle（用 buffer 近似洗牌）
    if args.shuffle_buffer and args.shuffle_buffer > 0:
        ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    it = iter(ds)

    # 3) 探测 text 字段
    first = next(it)
    text_key = guess_text_key(first)

    docs_written = 0
    chars_written = 0

    with open(args.out, "w", encoding="utf-8") as f:
        # 先写第一条
        t0 = normalize_text(first.get(text_key, ""))
        if t0:
            f.write(t0)
            f.write("\n\n")
            docs_written += 1
            chars_written += len(t0) + 2

        # 4) 继续写后续
        for ex in it:
            if args.max_docs and docs_written >= args.max_docs:
                break
            if args.max_chars and args.max_chars > 0 and chars_written >= args.max_chars:
                break

            t = ex.get(text_key, "")
            if not t:
                continue
            t = normalize_text(t)
            if not t:
                continue

            f.write(t)
            f.write("\n\n")

            docs_written += 1
            chars_written += len(t) + 2

            if docs_written % args.print_every == 0:
                f.flush()
                print(f"[dump] docs={docs_written} chars={chars_written} out={args.out}")

        f.flush()

    print(f"[done] text_key='{text_key}' docs={docs_written} chars={chars_written} out={args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
