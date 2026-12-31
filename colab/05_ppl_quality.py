import os
"""
InferenceLab · 05_ppl_quality.py — quality proxy: wikitext-2 PPL
The table this produces is the deliverable — speed numbers mean nothing
without it. Runs the SAME workload on FP16 and the AWQ checkpoint.

Usage:
  python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct --tag fp16
  python colab/05_ppl_quality.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --tag awq
"""
import argparse, json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def build_windows(text, tok, seq_len, n_windows):
    ids = tok(text, return_tensors="pt").input_ids[0]
    step = seq_len
    return [ids[i:i + seq_len].unsqueeze(0) for i in range(0, len(ids) - seq_len, step)][:n_windows]

@torch.no_grad()
def perplexity(model, tok, windows, batch=4):
    nll, n_tok = 0.0, 0
    for i in range(0, len(windows), batch):
        inp = torch.cat(windows[i:i + batch]).cuda()
        out = model(inp, labels=inp)
        nll += out.loss.float().item() * inp.numel()
        n_tok += inp.numel()
        if i % (batch * 8) == 0:
            print(f"  {i + len(windows[i:i+batch])}/{len(windows)} windows, running ppl={torch.exp(torch.tensor(nll/n_tok)):.3f}")
    return float(torch.exp(torch.tensor(nll / n_tok)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-windows", type=int, default=256)
    ap.add_argument("--dtype", default="auto")  # fp16 path for both; AWQ ckpt handles its own quant
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {"torch_dtype": torch.float16, "device_map": "cuda"}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    model.eval()

    from datasets import load_dataset
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    windows = build_windows(text, tok, args.seq_len, args.n_windows)
    print(f"{len(windows)} windows of {args.seq_len} tok from wikitext-2 test")

    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    ppl = perplexity(model, tok, windows)
    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    res = {"model": args.model, "tag": args.tag, "ppl": round(ppl, 3),
           "seq_len": args.seq_len, "windows": len(windows),
           "vram_peak_gb": round(mem_gb, 2), "eval_seconds": round(time.time() - t0, 1)}
    print(json.dumps(res, indent=2))
    json.dump(res, open(f"results/ppl_{args.tag}.json", "w"), indent=2)

if __name__ == "__main__":
    main()
