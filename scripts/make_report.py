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

    report = f"""# RelayRL: Adaptive Dynamic Order Batching for Last-Mile Food Delivery in 6th of October City

Mahmoud Elgendy (ID 202201483). Scientist Track. Mentor: Dr. Yousry Abdelazem (invited; confirmation pending).

> Road data in this build: **{roads}**. All orders, preparation times, deadlines and traffic are generated.

## 1. Abstract
We study whether a DQN agent can learn when a busy rider should accept a second food order before finishing the current
delivery. In a discrete-event simulator with {sim['n_riders']} riders and three demand levels, we compare it with
no batching and a tuned greedy rule on {s['n_seeds']} held-out scenarios per level. Pooled over demand levels, DQN
operating cost compared {headline}. Differences are DQN minus baseline, so negative favours DQN.

## 2. Problem definition
Orders arrive at random times. For each new order the dispatcher may divert a busy rider to collect it before the
package already assigned to that rider is delivered. This can save fleet time and can make both customers late.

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
weights are judgement calls awaiting mentor review; no weight-sensitivity study was run. Nothing rewards batching itself.

The environment's default reward is r = −(J_next − J_current). On the synthetic development network, DQN trained on that
signal did not beat no batching on validation, because a decision's cost arrives many steps later. Training therefore uses
r = −(Ĵ_next − Ĵ_current), where Ĵ adds the expected, noise-free cost of routes and queued orders already committed.
Undiscounted rewards still sum to −J exactly (tested). With gamma < 1 this is not the policy-invariant shaping of
Ng et al. [10], so it can change which policy is optimal. All reported costs are the true J.

Hyper-parameter and reward ablation (validation scenarios only; gamma 0.98 was the original plan):

{ablation}

## 14. Baseline methods
- **No batching**: never insert a second order.
- **Greedy**: accept if added route time ≤ {g['max_added_min']} min and neither order is projected more than {g['max_late_min']} min late. Grid-tuned on validation seeds.
- **References**: always batch; a myopic rule comparing the estimated one-step cost of both options; and a fleet-aware greedy rule with separate thresholds when a rider is idle ({fa['max_added_idle']} min) or none is ({fa['max_added_busy']} min).

## 15. Experimental setup
Test seeds {s['test_seeds'][0]}–{s['test_seeds'][1]}, disjoint from training and validation. For a given seed every policy
gets the same orders, fleet starts and per-order travel noise. We report means, standard deviations, 95% t intervals,
paired differences, paired t and Wilcoxon tests. No multiple-comparison correction is applied.

Disclosure (development on the synthetic network): the first test run used a narrower greedy grid and showed a larger DQN advantage over greedy. The grid's
best value sat on its edge, so the grid was widened, the fleet-aware reference was added and the test set was re-run.
The DQN was not changed after the first test run.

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

The intervals in sections 16 and 17 reflect scenario variation for one selected model, not training variation.

## 19. Failure analysis
Robustness at medium demand without retraining:

{robust}

- Conditions where DQN has clearly higher cost than greedy: {', '.join(worse) or 'none'}.
- Conditions where it has clearly lower cost: {', '.join(better) or 'none'}.
- Lower J does not imply more on-time orders. J charges late *minutes*, so a policy can make more orders slightly late
  while cutting total cost. Compare the on-time column in section 16.
- Possible reasons for limited gains over tuned rules (hypotheses, not tested): the only choice is yes/no on one
  pre-selected candidate; a batched pickup always precedes the earlier drop-off; the state omits much of the fleet;
  and a two-threshold rule already captures the main trade-off.
- The DQN sees more information than the plain greedy rule, so any advantage may come from information as much as from
  anticipating the future. The fleet-aware reference only partly controls for this.

## 20. Limitations
- {'The road network is real, but' if real else 'The road network is synthetic, and'} orders, traffic and deadlines are invented and uncalibrated.
- One area, one fleet size in training, one cost function, no handoffs (deliberate scope reduction from the proposal; PPO with action masking replaced by DQN).
- The candidate heuristic and queue rule are fixed and may limit every policy.
- Ready times are assumed known to the dispatcher.
- No held-out demand level: the proposal planned one, but training mixed all three.
- No mentor validation has been received.

## 21. Conclusion
Pooled over demand levels, DQN cost compared {headline}. The evidence applies to this simulator only. Where a tuned
rule performs as well, it is the better choice because it is simpler and easier to explain.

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
    slides(s, cfg, meta, real, headline)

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

def slides(s, cfg, meta, real, headline):
    T, O = s["table"], s["paired"]
    fmt = lambda d, p: f"{d}: " + ", ".join(f"{n} {T[d][p_]['cost']['mean']:.0f}" for n, p_ in p)
    trio = [("no batching", "no_batch"), ("greedy", "greedy"), ("DQN", "dqn")]
    per_level = "; ".join(f"{d}: {verdict(O[d]['greedy']['cost'])}" for d in DEMAND_LEVELS)
    overall = s["overall"]["dqn_minus"]["greedy"]
    road = "Real OpenStreetMap roads (ODbL)" if real else "SYNTHETIC street grid (OSM unreachable at build time)"
    deck = [  # title, seconds, bullets, notes
        ("RelayRL: when should a rider take a second order?", 40,
         ["Scientist Track", "Dynamic order batching for food delivery, 6th of October City",
          "Question: can RL lower cost and lateness versus dispatch rules?", "Mahmoud Elgendy (202201483)"],
         "A second order can save riding time, but it can make both customers late. We test whether an agent can learn when it is worth it."),
        ("Study area and data", 40,
         ["Al-Hosary Square, about 2 km radius", f"{road}: {meta['n_nodes']} nodes, {meta['n_edges']} edges",
          "Orders, deadlines, preparation and traffic are generated", "No Talabat data, no courier GPS"],
         ("The roads are from OpenStreetMap. " if real else "Be clear: this build uses a synthetic grid, not real streets. ")
         + "Everything about orders and traffic is our assumption."),
        ("MDP formulation", 55,
         [f"Decision: an order arrives and a busy candidate exists; state has {len(FEATURES)} features",
          "Actions: 0 do not batch, 1 accept", "Cost J = fleet min + 0.5 km + 2 late min + 30 unserved",
          "Training reward includes already-committed cost", "Episode: 2 h of orders, 3 h horizon"],
         "Routing and candidate choice are fixed heuristics. RL only answers yes or no. The plain incremental reward failed to learn, so training also charges committed cost."),
        ("Environment and DQN", 45,
         ["Custom discrete-event Gymnasium environment", "Stable-Baselines3 DQN, MLP 128-128, CPU",
          f"gamma {cfg['dqn']['gamma']}, {cfg['dqn']['total_timesteps']:,} steps, 5 seeds",
          "Selection on validation seeds; test seeds separate"],
         "Gamma was lowered from the planned 0.98 based on validation ablations."),
        ("Results on held-out scenarios", 65,
         [f"{s['n_seeds']} paired scenarios per level; mean cost J", fmt("low", trio), fmt("medium", trio),
          fmt("high", trio), f"Versus greedy by level: {per_level}",
          f"Overall versus greedy: {verdict(overall)} ({ci(overall)})"],
         "State the honest reading: compare with tuned greedy, not only with no batching. Mention on-time rate is a separate measure."),
        ("Demo, limitations, mentor", 55,
         ["Live: control center, replay, results page", "Limits: generated demand and traffic; yes/no action only",
          "Mentor: Dr. Yousry Abdelazem, invited; confirmation pending"],
         "Demo seed 20000, medium demand. Open a decision, switch the map between batched and not batched, then press Compare strategies."),
    ]
    out = ROOT / "presentation"
    out.mkdir(exist_ok=True)
    (out / "five_minute_outline.md").write_text("# Five-minute outline\n\n" + "\n\n".join(
        f"## {i}. {t} ({sec} s)\n" + "\n".join(f"- {b}" for b in bl) for i, (t, sec, bl, _) in enumerate(deck, 1)) + "\n", encoding="utf-8")
    (out / "speaker_notes.md").write_text("# Speaker notes\n\n" + "\n\n".join(
        f"## {i}. {t}\n{n}" for i, (t, _, _, n) in enumerate(deck, 1)) + "\n", encoding="utf-8")
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except ImportError:
        return
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    pictures = {4: R / "training_curve.png", 5: R / "comparison.png"}
    if real:
        pictures[2] = ROOT / "docs" / "map_tiles.png"
    for i, (title, _, bullets, notes) in enumerate(deck, 1):
        sl = prs.slides.add_slide(prs.slide_layouts[1])
        bar = sl.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.18))
        bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0x1F, 0x6F, 0xB2); bar.line.fill.background()
        head, body = sl.shapes.title, sl.placeholders[1]
        head.left, head.top, head.width, head.height = Inches(.6), Inches(.4), Inches(12.1), Inches(1)
        head.text = title
        head.text_frame.paragraphs[0].font.size = Pt(32)
        body.left, body.top, body.width = Inches(.6), Inches(1.6), Inches(12.1)
        body.height = Inches(2.7 if i in pictures else 5.2)
        body.text = "\n".join(bullets)
        for p in body.text_frame.paragraphs:
            p.font.size = Pt(18 if i in pictures else 24)
        if i in pictures and pictures[i].exists():
            pic = sl.shapes.add_picture(str(pictures[i]), 0, Inches(4.4), height=Inches(2.95))
            if pic.width > Inches(12.6):
                ratio = Inches(12.6) / pic.width
                pic.width, pic.height = Inches(12.6), int(pic.height * ratio)
            pic.left = int((prs.slide_width - pic.width) / 2)
        sl.notes_slide.notes_text_frame.text = notes
    prs.save(out / "RelayRL_presentation.pptx")

if __name__ == "__main__":
    main()
