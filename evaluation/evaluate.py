"""Paired evaluation on held-out seeds.

  python -m evaluation.evaluate                       # full run, updates results/
  python -m evaluation.evaluate --out /out --quick    # read-only image: write elsewhere
"""
import argparse, copy, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from environment.config import ROOT, load_config
from environment.delivery_env import DeliveryEnv
from environment.order_generator import DEMAND_LEVELS
from environment.routing import RoadNetwork
from agents.agent import load_model, make_dqn_policy
from agents.baselines import never_batch, always_batch, make_greedy, make_cost_compare, make_fleet_aware
from agents.rollout import run_episode
from evaluation.metrics import METRICS
from evaluation.statistics import summarise, paired

MAIN = ["no_batch", "greedy", "dqn"]
LABELS = {"no_batch": "No batching", "greedy": "Greedy batching", "dqn": "DQN",
          "always_batch": "Always batch (ref.)", "cost_compare": "Myopic cost rule (ref.)",
          "fleet_aware": "Fleet-aware greedy (ref.)"}
COLORS = {"no_batch": "#8a8f98", "greedy": "#e08a1e", "dqn": "#1f6fb2"}

def tune_greedy(cfg, env):
    """Grid search on validation seeds only."""
    v = cfg["seeds"]["validation"]
    grid = []
    for a in cfg["greedy_grid"]["max_added_min"]:
        for late in cfg["greedy_grid"]["max_late_min"]:
            costs = [run_episode(env, make_greedy(a, late), s, d)["cost"]
                     for d in DEMAND_LEVELS for s in range(v["start"], v["start"] + v["count"])]
            grid.append({"max_added_min": a, "max_late_min": late, "val_cost": float(np.mean(costs))})
    return min(grid, key=lambda g: g["val_cost"]), grid

def tune_fleet_aware(cfg, env, max_late):
    """Second reference rule, also tuned on validation seeds only."""
    v = cfg["seeds"]["validation"]
    grid = []
    for i in cfg["fleet_aware_grid"]["idle"]:
        for b in cfg["fleet_aware_grid"]["busy"]:
            p = make_fleet_aware(i, b, max_late)
            costs = [run_episode(env, p, s, d)["cost"]
                     for d in DEMAND_LEVELS for s in range(v["start"], v["start"] + v["count"])]
            grid.append({"max_added_idle": i, "max_added_busy": b, "max_late_min": max_late,
                         "val_cost": float(np.mean(costs))})
    return min(grid, key=lambda g: g["val_cost"])

def run(env, policy, name, seeds, demand, **tags):
    return [{"policy": name, "demand": demand, "seed": s, **tags, **run_episode(env, policy, s, demand)}
            for s in seeds]

def plot_training(results, out):
    log = pd.read_csv(results / "training_log.csv")
    val = pd.read_csv(results / "validation_log.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for seed, g in log.groupby("train_seed"):
        ax[0].plot(g.timestep, g.reward.rolling(200, min_periods=50).mean(), lw=1, label=f"seed {seed}")
    ax[0].set(title="Training episode return (200-episode mean)", xlabel="timestep", ylabel="return (= -J)")
    for seed, g in val.groupby("train_seed"):
        ax[1].plot(g.timestep, g.val_cost, marker="o", ms=3, lw=1, label=f"seed {seed}")
    ax[1].set(title="Greedy-policy cost on validation seeds", xlabel="timestep", ylabel="mean J (lower is better)")
    for a in ax:
        a.grid(alpha=.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training_curve.png", dpi=170)
    plt.close(fig)

def plot_comparison(df, out):
    panels = ["cost", "on_time_rate", "late_min", "batches"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    x = np.arange(3)
    for ax, m in zip(axes, panels):
        for i, p in enumerate(MAIN):
            s = [summarise(df[(df.policy == p) & (df.demand == d)][m]) for d in DEMAND_LEVELS]
            ax.bar(x + (i - 1) * .27, [v["mean"] for v in s], .25, color=COLORS[p], label=LABELS[p],
                   yerr=[v["mean"] - v["ci_low"] for v in s], capsize=2)
        ax.set_xticks(x, DEMAND_LEVELS)
        ax.set_title(METRICS[m][0])
        ax.grid(axis="y", alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Held-out scenarios: mean and 95% CI")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--quick", action="store_true",
                    help="main comparison only: skips greedy re-tuning, ablations and robustness")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    net = RoadNetwork(ROOT / "data")
    env = DeliveryEnv(cfg, net)
    t = cfg["seeds"]["test"]
    seeds = range(t["start"], t["start"] + t["count"])

    tuned_file = ROOT / "results" / "greedy_tuning.json"
    if args.quick and tuned_file.exists():
        tuning = json.load(open(tuned_file))
    else:
        best, grid = tune_greedy(cfg, env)
        tuning = {"best": best, "grid": grid,
                  "fleet_aware": tune_fleet_aware(cfg, env, best["max_late_min"])}
        json.dump(tuning, open(out / "greedy_tuning.json", "w"), indent=1)
    best = tuning["best"]
    policies = {"no_batch": never_batch,
                "greedy": make_greedy(best["max_added_min"], best["max_late_min"]),
                "dqn": make_dqn_policy(load_model())}
    if not args.quick:
        policies.update({"always_batch": always_batch, "cost_compare": make_cost_compare(cfg["reward"]),
                         "fleet_aware": make_fleet_aware(*(tuning["fleet_aware"][k] for k in
                                                          ("max_added_idle", "max_added_busy", "max_late_min")))})

    rows = [r for d in DEMAND_LEVELS for name, p in policies.items() for r in run(env, p, name, seeds, d)]
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)

    summary = {"data_source": net.meta["source"], "test_seeds": [seeds.start, seeds.stop - 1],
               "n_seeds": len(seeds), "greedy": best, "fleet_aware": tuning.get("fleet_aware"), "table": {}, "paired": {}, "overall": {}}
    for d in DEMAND_LEVELS:
        sub = df[df.demand == d]
        summary["table"][d] = {p: {m: summarise(sub[sub.policy == p][m]) for m in METRICS} for p in policies}
        dqn = sub[sub.policy == "dqn"].sort_values("seed")
        summary["paired"][d] = {p: {m: paired(dqn[m], sub[sub.policy == p].sort_values("seed")[m])
                                    for m in METRICS} for p in policies if p != "dqn"}
    wide = df.pivot_table(index=["demand", "seed"], columns="policy", values="cost")
    summary["overall"] = {"cost": {p: summarise(wide[p]) for p in policies},
                          "dqn_minus": {p: paired(wide.dqn, wide[p]) for p in policies if p != "dqn"}}

    if not args.quick:
        # every independently trained seed on the same test scenarios (training variance)
        per_seed = {}
        for path in sorted((ROOT / "models").glob("dqn_seed*.zip")):
            p = make_dqn_policy(load_model(path))
            r = pd.DataFrame([x for d in DEMAND_LEVELS for x in run(env, p, "dqn", seeds, d)])
            per_seed[path.stem.replace("dqn_seed", "")] = {
                "cost": float(r.cost.mean()), **{d: float(r[r.demand == d].cost.mean()) for d in DEMAND_LEVELS},
                "batches": float(r.batches.mean())}
        summary["per_train_seed"] = per_seed
        summary["robustness"] = robustness(cfg, net, policies, seeds)
        plot_training(ROOT / "results", out)
    violations = int(df.violations.sum())
    summary["total_violations"] = violations
    json.dump(summary, open(out / "evaluation_summary.json", "w"), indent=1)
    plot_comparison(df, out)
    print_tables(summary, policies)

def robustness(cfg, net, policies, seeds):
    """Conditions that differ from training, medium demand, no retraining."""
    def variant(**sim):
        c = copy.deepcopy(cfg)
        c["sim"].update(sim)
        return c
    cases = {
        "training conditions": (cfg, {}),
        "normal traffic all shift": (cfg, {"traffic": "normal"}),
        "peak traffic all shift": (cfg, {"traffic": "peak"}),
        "4 riders": (cfg, {"n_riders": 4}),
        "8 riders": (cfg, {"n_riders": 8}),
        "tighter deadlines (buffer 4-8 min)": (variant(buffer_min=[4, 8]), {}),
        "looser deadlines (buffer 15-25 min)": (variant(buffer_min=[15, 25]), {}),
        "noisier travel (sigma 0.4)": (variant(travel_noise_sigma=0.4), {}),
        "demand spike (80 orders)": (variant(demand_orders={"low": 30, "medium": 80, "high": 60}), {}),
    }
    out = {}
    for name, (c, kw) in cases.items():
        env = DeliveryEnv(c, net, **kw)
        res = {p: np.array([r["cost"] for r in run(env, policies[p], p, seeds, "medium")]) for p in MAIN}
        out[name] = {"cost": {p: float(v.mean()) for p, v in res.items()},
                     "dqn_minus_no_batch": paired(res["dqn"], res["no_batch"]),
                     "dqn_minus_greedy": paired(res["dqn"], res["greedy"])}
    return out

def print_tables(s, policies):
    print(f"\nRoad data: {s['data_source']} | {s['n_seeds']} paired test seeds per demand level")
    for d in DEMAND_LEVELS:
        print(f"\n[{d} demand]")
        cols = ["cost", "on_time_rate", "avg_delivery_min", "late_min", "unserved", "batches"]
        print(f"{'policy':22}" + "".join(f"{c[:12]:>14}" for c in cols))
        for p in policies:
            print(f"{LABELS[p]:22}" + "".join(f"{s['table'][d][p][c]['mean']:14.2f}" for c in cols))
    print("\nDQN minus baseline, cost J, all levels (negative = DQN cheaper):")
    for p, v in s["overall"]["dqn_minus"].items():
        print(f"  vs {LABELS[p]:22} {v['mean']:9.1f}  95% CI [{v['ci_low']:.1f}, {v['ci_high']:.1f}]  p={v['p_ttest']:.2g}")
    print(f"Constraint violations: {s['total_violations']}")

if __name__ == "__main__":
    main()
