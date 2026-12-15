import json

with open("/home/ticket/workspaces/lila/source/engine/bench/build/tuning/search.json") as f:
    s = json.load(f)

print("=== confirmation_profiles ===")
for p in s.get("confirmation_profiles", []):
    lbl = p.get("label", "")
    # inspect keys if needed
    runs = p.get("runs") or p.get("trials") or []
    if not runs and isinstance(p, dict):
        # maybe summary inside p
        print(" ", lbl, {k: v for k, v in p.items() if k in ("confirmed_durations_s", "median_metrics", "summary", "metrics")})
    else:
        def med(k):
            xs = sorted([r[k] for r in runs if k in r and r[k] is not None])
            return xs[len(xs)//2] if xs else 0.0
        print(f"  {lbl:55s} | load={med('load_s')*1000:6.1f}ms | t1_ttft={med('t1_ttft')*1000:6.1f}ms | pf939={med('long_prefill_tps'):5.2f} | t1_dec={med('t1_dec'):5.2f} | t2_dec={med('t2_dec'):5.2f} | rss={med('rss_mb'):.0f}")

if s.get("confirmation_profiles"):
    p0 = s["confirmation_profiles"][0]
    print("\nSample confirmation_profile[0] keys:", list(p0.keys()))
    for k, v in p0.items():
        if k != "runs" and not isinstance(v, (list, dict)):
            print(f"  {k}: {v}")
        elif isinstance(v, dict):
            print(f"  {k} (dict keys): {list(v.keys())[:10]}")
        elif isinstance(v, list) and len(v) > 0:
            print(f"  {k} (list len={len(v)}), [0] keys: {list(v[0].keys())[:12] if isinstance(v[0], dict) else type(v[0])}")
