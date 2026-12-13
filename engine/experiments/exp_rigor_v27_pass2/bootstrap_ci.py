#!/usr/bin/env python3
import csv
import math
import random
import sys

def bootstrap_ci(vals, n_boot=10000, seed=42, exp_mean=False):
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(math.exp(min(s, 700.0)) if exp_mean else s)
    means.sort()
    raw = sum(vals) / n
    pt = math.exp(min(raw, 700.0)) if exp_mean else raw
    return pt, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]

for path in sys.argv[1:]:
    nll_b, nll_a, kl_f, kl_c, t1, t5 = [], [], [], [], [], []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            nll_b.append(float(row["nll_base"]))
            nll_a.append(float(row["nll_asi"]))
            kl_f.append(float(row["kl_full"]))
            kl_c.append(float(row["kl_cut16"]))
            t1.append(float(row["top1"]))
            t5.append(float(row["top5"]))
    pb = bootstrap_ci(nll_b, exp_mean=True)
    pa = bootstrap_ci(nll_a, exp_mean=True)
    kf = bootstrap_ci(kl_f)
    kc = bootstrap_ci(kl_c)
    c1 = bootstrap_ci(t1)
    c5 = bootstrap_ci(t5)
    print(f"FILE={path} N={len(nll_a)}")
    print(f"  base_ppl = {pb[0]:.4f} (95% CI [{pb[1]:.4f}, {pb[2]:.4f}])")
    print(f"  asi_ppl  = {pa[0]:.4f} (95% CI [{pa[1]:.4f}, {pa[2]:.4f}])")
    print(f"  kl_cut16 = {kc[0]:.6f} (95% CI [{kc[1]:.6f}, {kc[2]:.6f}])")
    print(f"  kl_full  = {kf[0]:.6f} (95% CI [{kf[1]:.6f}, {kf[2]:.6f}])")
    print(f"  top1     = {100*c1[0]:.2f}% (95% CI [{100*c1[1]:.2f}%, {100*c1[2]:.2f}%])")
    print(f"  top5     = {100*c5[0]:.2f}% (95% CI [{100*c5[1]:.2f}%, {100*c5[2]:.2f}%])")
