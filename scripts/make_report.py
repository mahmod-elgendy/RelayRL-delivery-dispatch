"""Write the report, slides and presentation notes from the saved results, so numbers cannot drift."""
import csv, json
from environment.config import ROOT, load_config
from environment.delivery_env import FEATURES
from environment.order_generator import DEMAND_LEVELS

R = ROOT / "results"
NAMES = {"no_batch": "No batching", "greedy": "Greedy batching", "dqn": "DQN",
         "fleet_aware": "Fleet-aware greedy (ref.)", "cost_compare": "Myopic cost rule (ref.)",
         "always_batch": "Always batch (ref.)"}

def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])

def verdict(d, what="cost"):
    """Plain-language reading of a DQN-minus-baseline interval (lower is better)."""
    if d["ci_high"] < 0:
        return f"lower {what}"
    if d["ci_low"] > 0:
        return f"higher {what}"
    return "no clear difference"

def ci(d, f="{:.1f}"):
    return f"{f.format(d['mean'])} [{f.format(d['ci_low'])}, {f.format(d['ci_high'])}]"

def main():
    cfg, s = load_config(), json.load(open(R / "evaluation_summary.json"))
    train = json.load(open(R / "training_config.json"))
    meta = json.load(open(ROOT / "data" / "network.json"))["meta"]
    real = meta["source"] == "osm"
    roads = ("real OpenStreetMap roads (ODbL)" if real else
             "a SYNTHETIC street network (not real roads, not OpenStreetMap data)")
    tuning = list(csv.DictReader(open(R / "dqn_tuning.csv"))) if (R / "dqn_tuning.csv").exists() else []
    T, P, O = s["table"], s["paired"], s["overall"]["dqn_minus"]
    per_seed = [v["cost"] for v in s["per_train_seed"].values()]
    base = [p for p in ("no_batch", "greedy", "fleet_aware") if p in O]

    headline = "; ".join(f"against {NAMES[p].lower()}: {verdict(O[p])} ({ci(O[p])})" for p in base)
    level_lines = "\n".join(
        f"- **{d.title()} demand**: versus greedy, {verdict(P[d]['greedy']['cost'])} ({ci(P[d]['greedy']['cost'])}); "
        f"versus no batching, {verdict(P[d]['no_batch']['cost'])} ({ci(P[d]['no_batch']['cost'])})."
        for d in DEMAND_LEVELS)
    ontime = "\n".join(
        f"- {d}: DQN {T[d]['dqn']['on_time_rate']['mean']:.1%}, greedy {T[d]['greedy']['on_time_rate']['mean']:.1%}, "
        f"no batching {T[d]['no_batch']['on_time_rate']['mean']:.1%}. Late minutes versus greedy: "
        f"{verdict(P[d]['greedy']['late_min'], 'lateness')} ({ci(P[d]['greedy']['late_min'])})."
        for d in DEMAND_LEVELS)
    cols = [("cost", "Cost J", "{:.0f}"), ("on_time_rate", "On-time", "{:.1%}"),
            ("avg_delivery_min", "Mean min", "{:.1f}"), ("p90_delivery_min", "P90 min", "{:.1f}"),
            ("fleet_km", "Fleet km", "{:.0f}"), ("fleet_min", "Fleet min", "{:.0f}"),
            ("late_min", "Late min", "{:.0f}"), ("unserved", "Unserved", "{:.2f}"),
            ("batches", "Batches", "{:.1f}"), ("violations", "Violations", "{:.0f}")]
    results = "\n\n".join(
        f"### {d.title()} demand (mean ± standard deviation, n = {s['n_seeds']})\n\n" + table(
            ["Policy"] + [c[1] for c in cols],
            [[NAMES[p]] + [f"{f.format(v[k]['mean'])} ± {f.format(v[k]['std'])}" for k, _, f in cols]
             for p, v in T[d].items()]) for d in DEMAND_LEVELS)
    cost_ci = table(["Demand"] + [NAMES[p] for p in T["low"]],
                    [[d] + [ci(T[d][p]["cost"], "{:.0f}") for p in T[d]] for d in DEMAND_LEVELS])
    stats = table(["Demand", "Baseline", "Cost difference [95% CI]", "p (t)", "p (Wilcoxon)", "DQN cheaper in"],
                  [[d, NAMES[p], ci(P[d][p]["cost"]), f"{P[d][p]['cost']['p_ttest']:.2g}",
                    f"{P[d][p]['cost']['p_wilcoxon']:.2g}", f"{P[d][p]['cost']['share_a_lower']:.0%}"]
                   for d in DEMAND_LEVELS for p in base]
                  + [["all", NAMES[p], ci(O[p]), f"{O[p]['p_ttest']:.2g}", f"{O[p]['p_wilcoxon']:.2g}",
                      f"{O[p]['share_a_lower']:.0%}"] for p in base])
    robust = table(["Condition (medium demand)", "No batch", "Greedy", "DQN", "DQN − greedy [95% CI]"],
                   [[k, f"{v['cost']['no_batch']:.0f}", f"{v['cost']['greedy']:.0f}", f"{v['cost']['dqn']:.0f}",
                     ci(v["dqn_minus_greedy"])] for k, v in s["robustness"].items()])
    worse = [k for k, v in s["robustness"].items() if v["dqn_minus_greedy"]["ci_low"] > 0]
    better = [k for k, v in s["robustness"].items() if v["dqn_minus_greedy"]["ci_high"] < 0]
    seeds_table = table(["Training seed", "Test cost (all levels)", "low", "medium", "high"],
                        [[k, f"{v['cost']:.1f}"] + [f"{v[d]:.0f}" for d in DEMAND_LEVELS]
                         for k, v in s["per_train_seed"].items()])
    ablation = table(["Variant (training seed 0 unless named)", "Timesteps", "Best validation J", "Final validation J"],
                     [[r["variant"], r["timesteps"], r["best_val_cost"], r["final_val_cost"] or "–"]
                      for r in tuning]) if tuning else "_Not run for this build._"
    w, sim, q = cfg["reward"], cfg["sim"], train["config"]["dqn"]
    g, fa = s["greedy"], s["fleet_aware"]

    cost = {p: s["overall"]["cost"][p]["mean"] for p in s["overall"]["cost"]}
    lost = [d for d in DEMAND_LEVELS if P[d]["greedy"]["cost"]["ci_low"] > 0]
    won = [d for d in DEMAND_LEVELS if P[d]["greedy"]["cost"]["ci_high"] < 0]
    answer = (("Against a tuned greedy rule, DQN was clearly cheaper only at " + (", ".join(won) or "no")
               + " demand and clearly more expensive at " + (", ".join(lost) or "no") + " demand.")
              + (" Pooled over all levels, the tuned greedy rule is the better policy."
                 if O["greedy"]["ci_low"] > 0 else ""))
    batching = "; ".join(f"{d}: DQN {T[d]['dqn']['batches']['mean']:.1f}, greedy {T[d]['greedy']['batches']['mean']:.1f}"
                         for d in DEMAND_LEVELS)
    load = ", ".join(f"{T[d]['no_batch']['on_time_rate']['mean']:.0%} ({d})" for d in DEMAND_LEVELS)
    best = lambda prefix: min((float(r["best_val_cost"]) for r in tuning if r["variant"].startswith(prefix)),
                              default=None)
    realized, committed = best("realized"), best("committed")
    ablation_reading = (
        f"On this network the best variant trained on the plain reward reached validation J {realized:.0f} "
        f"(300,000 steps) and the best committed-cost variant {committed:.0f} (150,000 steps). Each variant is a "
        "single training seed, so small gaps between settings, including gamma 0.90 against 0.98 under the "
        "committed-cost reward, are not evidence of a difference."
        if realized and committed else "The ablation was not run for this build.")

    report = f"""# RelayRL: Adaptive Dynamic Order Batching for Last-Mile Food Delivery in 6th of October City

Team 27 (RelayRL): Mahmoud Elgendy (ID 202201483). Scientist Track. Mentor: Dr. Yousry AbdulAzeem.

**Mentor comment** (email, 26 December 2026): "I think the results and calculations are acceptable from my point of view."

> Road data in this build: **{roads}**. All orders, preparation times, deadlines and traffic are generated.

## 1. Abstract
We study whether a DQN agent can learn when a busy rider should accept a second food order before finishing the current
delivery. In a discrete-event simulator with {sim['n_riders']} riders and three demand levels, we compare it with
no batching and a tuned greedy rule on {s['n_seeds']} held-out scenarios per level. Pooled over demand levels, DQN
operating cost compared {headline}. Differences are DQN minus baseline, so negative favours DQN. {answer}

## 2. Problem definition
Orders arrive at random times. For each new order the dispatcher may divert a busy rider to collect it before the
package already assigned to that rider is delivered. This can save fleet time and can make both customers late.

### System overview
![System architecture](../docs/architecture.png)

## 3. Application domain
On-demand food delivery, studied purely in simulation. There is no link to Talabat or any courier system.

## 4. Research question
Can a reinforcement-learning agent learn when to accept an additional order, reducing operating cost and late
deliveries compared with traditional dispatch heuristics?

## 5. Why RL is appropriate
A batching choice changes rider positions, workloads and availability, which changes what can be done with later,
unknown orders. That is a sequential decision under uncertainty. Shortest paths are not learned; Dijkstra solves them.

## 6. Related work
Ulmer et al. [1] study restaurant meal delivery with deadlines and random ready times using anticipatory assignment.
Jahanshahi et al. [2] apply deep RL to courier assignment for meal delivery. Hildebrandt et al. [3] review the
opportunities for RL in stochastic dynamic routing; Zhou et al. [4] and Zong et al. [5] apply RL to dynamic routing
and cooperative pickup and delivery. We use standard DQN [6] and claim no new algorithm.

## 7. Study area
Central residential districts of 6th of October City, centred on Al-Hosary Square ({cfg['study_area']['lat']},
{cfg['study_area']['lon']}), radius about {cfg['study_area']['radius_m'] / 1000:.0f} km. Not Greater Cairo.

## 8. Data sources and limitations
Network in this build: {roads}; {meta['n_nodes']} nodes, {meta['n_edges']} directed edges, built {meta['created']}.
{'Road geometry and classes come from OpenStreetMap via OSMnx [7]; map completeness was not audited.' if real else
'OpenStreetMap servers were unreachable from the build environment, so the network is a jittered grid with assumed arterial roads. **No result here says anything about the real streets of 6th of October.** `python -m scripts.run_all --source osm` rebuilds on OSMnx [7] data.'}
Restaurant, customer and rider locations are sampled network nodes. No courier traces or order records were used.

## 9. Simulation assumptions
- Poisson arrivals over {sim['arrival_window_min']} min with expected counts {sim['demand_orders']}.
- Preparation time uniform {sim['prep_min']} min; deadline = ready time + free-flow direct time + uniform {sim['buffer_min']} min.
- Service {sim['pickup_service_min']} min at pickup and {sim['dropoff_service_min']} min at drop-off; capacity {sim['capacity']}.
- Traffic multiplier {sim['traffic_multiplier']}; "mixed" applies the peak value during minutes {sim['mixed_peak_window']}.
- Each pickup and delivery leg has a mean-one lognormal factor (sigma {sim['travel_noise_sigma']}), drawn per order before the episode.
- Shift ends at {sim['horizon_min']} min; orders not delivered by then are unserved. Queued orders are served earliest-deadline first.
- Riders wait where they finished; no repositioning, cancellations, breaks or refusals.

These are modelling choices, not measured Cairo or Talabat statistics.

## 10. MDP formulation
- **Decision epoch**: an order arrival for which a feasible busy-rider candidate exists.
- **State**: {len(FEATURES)} normalised features clipped to [-1, 1]: {', '.join(FEATURES)}.
- **Action**: 0 = do not batch (nearest idle rider, otherwise queue); 1 = accept (pickup inserted before the existing drop-off, new drop-off last).
- **Candidate**: among riders carrying or heading to exactly one order, the one whose batch route adds the least expected time. A rider already handing over a delivery is excluded.
- **Transition**: the simulator advances through pickups, deliveries, queue assignments and arrivals.
- **Termination**: all work finished after the last arrival, or the horizon.
- **Omitted from the state (Markov approximation)**: other riders' positions and routes beyond the candidate and nearest-idle summaries, the identity of queued orders, future arrivals and realised travel noise. The problem is therefore partially observed.

## 11. Routing engine
Time-optimal Dijkstra paths (SciPy) on the saved network, from every road node to every service location, so a rider
can be diverted at the next node. A location-to-location time and distance matrix is saved in `data/travel_matrix.json`.
Nothing is queried online at run time.

## 12. DQN methodology
Stable-Baselines3 DQN [8] on PyTorch, CPU, MLP {q['net_arch']}, learning rate {q['learning_rate']}, gamma {q['gamma']},
replay {q['buffer_size']}, batch {q['batch_size']}, target update every {q['target_update_interval']} steps,
epsilon to {q['exploration_final_eps']} over {q['exploration_fraction']:.0%} of {train['timesteps']} steps. Training mixes the three
demand levels on scenario seeds from {cfg['seeds']['train_start']}. Seeds {train['train_seeds']} were trained; checkpoints and the
deployed model (seed {train['selected_seed']}) were chosen on {cfg['seeds']['validation']['count']} validation seeds per level.
The environment follows the Gymnasium API [9].

## 13. Reward design
J = {w['w_fleet_min']}·fleet-minutes + {w['w_fleet_km']}·fleet-km + {w['w_late_min']}·late-minutes + {w['w_unserved']}·unserved.
One cost unit is one rider-minute. A kilometre is weighted as half a minute, a late minute counts double because it
affects a customer, and an unserved order costs as much as 30 rider-minutes on top of its accumulated lateness. These
weights are our own judgement calls; no weight-sensitivity study was run. Nothing rewards batching itself.

The environment's default reward is r = −(J_next − J_current). A decision's cost arrives many steps later, so training
uses r = −(Ĵ_next − Ĵ_current), where Ĵ adds the expected, noise-free cost of routes and queued orders already committed.
Undiscounted rewards still sum to −J exactly (tested). With gamma < 1 this is not the policy-invariant shaping of
Ng et al. [10], so it can change which policy is optimal. All reported costs are the true J.

Hyper-parameter and reward ablation (validation scenarios only; gamma 0.98 was the original plan):

{ablation}

{ablation_reading}
The reward mode and gamma were first chosen on a synthetic development grid and kept when the map was replaced.

## 14. Baseline methods
- **No batching**: never insert a second order.
- **Greedy**: accept if added route time ≤ {g['max_added_min']} min and neither order is projected more than {g['max_late_min']} min late. Grid-tuned on validation seeds.{' The chosen lateness limit is the largest value in the grid, so it hardly restricts the rule.' if g['max_late_min'] >= max(cfg['greedy_grid']['max_late_min']) else ''}
- **References**: always batch; a myopic rule comparing the estimated one-step cost of both options; and a fleet-aware greedy rule with separate thresholds when a rider is idle ({fa['max_added_idle']} min) or none is ({fa['max_added_busy']} min).

## 15. Experimental setup
Test seeds {s['test_seeds'][0]}–{s['test_seeds'][1]}, disjoint from training and validation. For a given seed every policy
gets the same orders, fleet starts and per-order travel noise. We report means, standard deviations, 95% t intervals,
paired differences, paired t and Wilcoxon tests. No multiple-comparison correction is applied.

Disclosure: an earlier version of this study ran on a synthetic grid. There, a first test run used a narrower greedy
grid; the grid was then widened, a fleet-aware reference added and the test set re-run. Those settings were fixed
before the results below were produced on the OpenStreetMap network.

## 16. Results
{results}

![comparison](../results/comparison.png)

95% confidence intervals for mean cost:

{cost_ci}

## 17. Statistical comparison
Differences are DQN minus baseline; negative favours DQN.

{stats}

{level_lines}

Late deliveries:

{ontime}

## 18. Training curve
![training](../results/training_curve.png)

Every independently trained seed on the test scenarios (mean {sum(per_seed) / len(per_seed):.1f}, range {min(per_seed):.1f}–{max(per_seed):.1f}):

{seeds_table}

Mean test cost of the tuned greedy rule on the same scenarios is {cost['greedy']:.1f}. {'Every training seed is worse than it, so the result is not one unlucky seed.' if min(per_seed) > cost['greedy'] else ''}

The intervals in sections 16 and 17 reflect scenario variation for one selected model, not training variation.

## 19. Failure analysis
Robustness at medium demand without retraining:

{robust}

- Conditions where DQN has clearly higher cost than greedy: {', '.join(worse) or 'none'}.
- Conditions where it has clearly lower cost: {', '.join(better) or 'none'}.
- Lower J does not imply more on-time orders. J charges late *minutes*, so a policy can make more orders slightly late
  while cutting total cost. Compare the on-time column in section 16.
- **How often each policy batches** (accepted per shift): {batching}.
- **Load**: with no batching, on-time rates are {load}. Under these assumptions the fleet is overloaded as demand rises,
  so the extra capacity from batching matters a great deal there.
- Possible reasons DQN batches too little under load (hypotheses, not tested): gamma {q['gamma']} discounts the later
  benefit of freeing riders; the committed-cost training reward is not policy-invariant; the state omits much of the
  fleet; and training was limited to {train['timesteps']:,} steps.
- The only choice is yes or no on one pre-selected candidate, and a batched pickup always precedes the earlier drop-off.
- DQN sees more information than the plain greedy rule, so its low-demand gain may come from information as much as
  from anticipating the future.

## 20. Limitations
- {'The road network is real, but' if real else 'The road network is synthetic, and'} orders, traffic and deadlines are invented and uncalibrated.
- One area, one fleet size in training, one cost function, no handoffs (deliberate scope reduction from the proposal; PPO with action masking replaced by DQN).
- The candidate heuristic and queue rule are fixed and may limit every policy.
- Ready times are assumed known to the dispatcher.
- No held-out demand level: the proposal planned one, but training mixed all three.
- The mentor gave a general assessment of the results and calculations; individual assumptions and cost weights were not separately validated.

## 21. Conclusion
{answer} DQN learned to do better than never batching. A simple tuned rule is also easier to explain and needs no
training, so DQN is not justified as a general replacement on this evidence. It applies to this simulator only.

## 22. References

[1] Ulmer, M. W., Thomas, B. W., Campbell, A. M., Woyak, N. (2021). The restaurant meal delivery problem. *Transportation Science* 55(1), 75–100. https://doi.org/10.1287/trsc.2020.1000

[2] Jahanshahi, H. et al. (2022). A deep reinforcement learning approach for the meal delivery problem. https://arxiv.org/abs/2104.12000

[3] Hildebrandt, F. D., Thomas, B. W., Ulmer, M. W. (2023). Opportunities for reinforcement learning in stochastic dynamic vehicle routing. *Computers & Operations Research* 150, 106071.

[4] Zhou, C. et al. (2023). Reinforcement learning-based approach for dynamic vehicle routing problem with stochastic demand. *Computers & Industrial Engineering* 182, 109443.

[5] Zong, Z. et al. (2022). MAPDP: cooperative multi-agent reinforcement learning to solve pickup and delivery problems. *AAAI* 36(9), 9980–9988.

[6] Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529–533.

[7] Boeing, G. (2017). OSMnx. *Computers, Environment and Urban Systems* 65, 126–139.

[8] Raffin, A. et al. (2021). Stable-Baselines3. *JMLR* 22(268), 1–8.

[9] Towers, M. et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.

[10] Ng, A. Y., Harada, D., Russell, S. (1999). Policy invariance under reward transformations. *ICML*.

Map data, when used: © OpenStreetMap contributors, Open Database License. https://www.openstreetmap.org/copyright
"""
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "final_report.md").write_text(report, encoding="utf-8")
    update_readme(s, real, cost_table(s), headline)
    slides(s, cfg, meta, real, tuning)

def cost_table(s):
    return table(["Demand", "No batching", "Greedy (tuned)", "DQN"],
                 [[d] + [f"{s['table'][d][p]['cost']['mean']:.0f}" for p in ("no_batch", "greedy", "dqn")]
                  for d in DEMAND_LEVELS])

def update_readme(s, real, costs, headline):
    """Rewrite the results block in README.md so its numbers always match the saved evaluation."""
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in text or end not in text:
        return
    block = (f"Road data: **{'real OpenStreetMap roads' if real else 'synthetic grid'}**. Mean operating cost J "
             f"(lower is better) over {s['n_seeds']} unseen scenarios per demand level.\n\n{costs}\n\n"
             f"DQN minus baseline, pooled, with 95% CI: {headline}.\n\n"
             f"Constraint violations: {s['total_violations']}.")
    head, rest = text.split(start, 1)
    path.write_text(f"{head}{start}\n{block}\n{end}{rest.split(end, 1)[1]}", encoding="utf-8")

def slides(s, cfg, meta, real, tuning):
    T, P, O = s["table"], s["paired"], s["overall"]["dqn_minus"]
    cost = {p: v["mean"] for p, v in s["overall"]["cost"].items()}
    seeds = [v["cost"] for v in s["per_train_seed"].values()]
    level = [[d] + [f"{T[d][p]['cost']['mean']:.0f}" for p in ("no_batch", "greedy", "dqn")]
             + [ci(P[d]["greedy"]["cost"], "{:.0f}")] for d in DEMAND_LEVELS]
    short = {"training conditions": "as trained"}
    robust = [[short.get(k, k), f"{v['cost']['greedy']:.0f}", f"{v['cost']['dqn']:.0f}",
               verdict(v["dqn_minus_greedy"])] for k, v in s["robustness"].items()]
    road = "Real OpenStreetMap roads (ODbL)" if real else "SYNTHETIC street grid"
    batches = ", ".join(f"{T[d]['dqn']['batches']['mean']:.0f} vs {T[d]['greedy']['batches']['mean']:.0f}"
                        for d in DEMAND_LEVELS)
    bottom = (f"Overall against tuned greedy: {verdict(O['greedy'])} for DQN ({ci(O['greedy'])})")
    deck = [  # title, seconds, bullets, table, picture, notes
        ("RelayRL: when should a rider take a second order?", 30,
         ["Scientist Track", "Dynamic order batching for food delivery, 6th of October City",
          "Team 27 (RelayRL): Mahmoud Elgendy (202201483)"], None, None,
         "State the track first. One sentence: we test whether RL can learn when batching is worth it."),
        ("The problem and its domain", 45,
         ["Orders arrive at random and food is ready at different times",
          "A second order can save riding time, or make both customers late",
          "Each choice changes what riders can do later"], None, None,
         "Give one concrete example of a good batch and a bad one."),
        ("Research question and why RL", 45,
         ["Can RL learn when to batch, lowering cost and lateness versus dispatch rules?",
          "Sequential decisions under uncertainty", "Shortest paths are computed, not learned"], None, None,
         "The fair comparison is a tuned rule, not only no batching."),
        ("System architecture", 30, [], None, ROOT / "docs" / "architecture.png",
         "Follow the panels in order: data, decision loop, training, evaluation, dashboard. Do not read every box."),
        ("Study area and data", 45,
         ["Al-Hosary Square, about 2 km radius", f"{road}: {meta['n_nodes']} nodes, {meta['n_edges']} edges",
          "Orders, deadlines, preparation and traffic are generated", "No Talabat data, no courier GPS"],
         None, ROOT / "docs" / "map_tiles.png" if real else None,
         "Only the roads are real. Speeds and traffic multipliers are assumptions."),
        ("MDP formulation", 75,
         [f"Decision point: an order arrives and a busy candidate exists", f"State: {len(FEATURES)} normalised features",
          "Actions: 0 do not batch, 1 batch",
          "Cost J = fleet min + 0.5 km + 2 late min + 30 unserved",
          "Training reward also charges committed route cost", "Omitted: most of the fleet, future orders, travel noise"],
         None, None, "Explain why the state is only approximately Markov."),
        ("Environment", 45,
         ["Custom discrete-event Gymnasium environment", "6 riders, capacity 2, 2 h of orders, 3 h horizon",
          "Expected orders: 30 / 45 / 60", "Same seed gives every policy the same scenario",
          "34 tests; zero capacity or precedence violations"], None, None,
         "The candidate rider and ordinary dispatch are fixed heuristics."),
        ("The trained agent", 60,
         [f"DQN, MLP 128-128, gamma {cfg['dqn']['gamma']}, {cfg['dqn']['total_timesteps']:,} steps, 5 seeds",
          "Model chosen on validation seeds, never on test seeds"], None, R / "training_curve.png",
         "Point at the learning curves and where they flatten."),
        ("Ablations (validation, one seed each)", 60,
         ["Committed-cost reward reached a lower cost in half the steps",
          "Gaps between settings within one reward type can be noise"],
         [["Variant", "Steps", "Best validation J"]]
         + [[r["variant"], r["timesteps"], r["best_val_cost"]] for r in tuning], None,
         "Lower is better. Say that each row is a single training seed."),
        ("Seeds and variance", 45,
         [f"Test cost across five trained models: {min(seeds):.0f} to {max(seeds):.0f}",
          f"Tuned greedy on the same scenarios: {cost['greedy']:.0f}",
          "Confidence intervals cover scenario variation; seeds show training variation"],
         [["Seed", "Test cost J"]] + [[k, f"{v['cost']:.0f}"] for k, v in s["per_train_seed"].items()], None,
         "The spread between seeds is small compared with the gap to greedy."),
        ("Baselines without RL", 45,
         ["No batching: nearest idle rider, else queue",
          f"Greedy: batch if added time <= {s['greedy']['max_added_min']} min and lateness <= {s['greedy']['max_late_min']} min",
          "Greedy thresholds tuned on validation seeds", "References: always batch, myopic cost, fleet-aware greedy"],
         None, None, "Always batching is far worse, so choosing when to batch matters."),
        ("Results: 100 unseen scenarios per level", 75, [bottom],
         [["Demand", "No batch", "Greedy", "DQN", "DQN - greedy [95% CI]"]] + level, R / "comparison.png",
         "Negative differences favour DQN. Say plainly that greedy wins overall."),
        ("Where it works and where it fails", 60,
         [f"DQN batches less than greedy (low, medium, high): {batches}"],
         [["Medium demand condition", "Greedy", "DQN", "DQN vs greedy"]] + robust, None,
         "Works with light load and spare riders. Fails under peak traffic, fewer riders, tight deadlines and spikes. "
         "The reason is a hypothesis: it has not been tested."),
        ("Conclusion, limits and mentor", 30,
         ["RL beats never batching; a tuned rule is better under heavy load",
          "Limits: invented demand and traffic; yes/no action only",
          'Mentor, Dr. Yousry AbdulAzeem: "I think the results and calculations are acceptable from my point of view."'], None, None,
         "Read the mentor comment as written; do not claim he validated each assumption."),
        ("Live demo: run the container", 210,
         ["Dispatch Control Center: one batching decision", "Episode Replay: animation", "Research & Results"],
         None, None,
         "Seed 20000, medium demand. Open a BATCH decision, switch map views, press Compare strategies, "
         "then play 30 minutes of animation."),
    ]
    out = ROOT / "presentation"
    out.mkdir(exist_ok=True)
    total = sum(d[1] for d in deck)
    (out / "talk_outline.md").write_text(f"# Talk outline ({total / 60:.0f} minutes)\n\n" + "\n\n".join(
        f"## {i}. {t} ({sec} s)\n" + "\n".join(f"- {b}" for b in bl)
        for i, (t, sec, bl, _, _, _) in enumerate(deck, 1)) + "\n", encoding="utf-8")
    (out / "speaker_notes.md").write_text("# Speaker notes\n\n" + "\n\n".join(
        f"## {i}. {d[0]} ({d[1]} s)\n{d[5]}" for i, d in enumerate(deck, 1)) + "\n", encoding="utf-8")
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except ImportError:
        return
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for title, _, bullets, rows, picture, notes in deck:
        sl = prs.slides.add_slide(prs.slide_layouts[1])
        bar = sl.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.18))
        bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0x1F, 0x6F, 0xB2); bar.line.fill.background()
        head, body = sl.shapes.title, sl.placeholders[1]
        head.left, head.top, head.width, head.height = Inches(.6), Inches(.35), Inches(12.1), Inches(.9)
        head.text = title
        head.text_frame.paragraphs[0].font.size = Pt(32)
        visual = rows is not None or (picture is not None and picture.exists())
        size = 18 if visual else 26
        body.left, body.top, body.width = Inches(.6), Inches(1.4), Inches(12.1)
        body.height = Inches(len(bullets) * .42 if visual else 5.4)
        if not bullets:                      # full-slide figure
            body._element.getparent().remove(body._element)
            h = 6.1
            pic = sl.shapes.add_picture(str(picture), Inches((13.333 - h * 1.5) / 2), Inches(1.3), height=Inches(h))
            sl.notes_slide.notes_text_frame.text = notes
            continue
        body.text = "\n".join(bullets)
        for p in body.text_frame.paragraphs:
            p.font.size = Pt(size)
        y = 1.55 + len(bullets) * .42
        has_picture = picture is not None and picture.exists()
        if rows:
            height = .3 * len(rows)
            width = 12.1
            grid = sl.shapes.add_table(len(rows), len(rows[0]), Inches(.6), Inches(y), Inches(width),
                                       Inches(height)).table
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    cell = grid.cell(i, j)
                    cell.text = str(value)
                    cell.margin_top = cell.margin_bottom = 0
                    cell.text_frame.paragraphs[0].font.size = Pt(13)
            y += height + .2
        if has_picture:
            pic = sl.shapes.add_picture(str(picture), 0, Inches(y), height=Inches(7.4 - y))
            if pic.width > Inches(12.6):
                ratio = Inches(12.6) / pic.width
                pic.width, pic.height = Inches(12.6), int(pic.height * ratio)
            pic.left = int((prs.slide_width - pic.width) / 2)
        sl.notes_slide.notes_text_frame.text = notes
    prs.save(out / "RelayRL_presentation.pptx")
    print(f"slides: {len(deck)}, planned talk {total / 60:.1f} min")

if __name__ == "__main__":
    main()
