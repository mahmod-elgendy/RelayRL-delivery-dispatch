"""RelayRL dashboard. Loads the saved network, model and results; never trains or downloads."""
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from environment.config import ROOT, load_config
from environment.delivery_env import DeliveryEnv
from environment.routing import RoadNetwork
from environment.order_generator import DEMAND_LEVELS
from agents.agent import load_model, q_values, make_dqn_policy
from agents.baselines import never_batch, make_greedy
from agents.rollout import run_episode
from evaluation.metrics import METRICS
import viz

st.set_page_config(page_title="RelayRL Dispatch", page_icon="🛵", layout="wide")
torch.set_num_threads(1)
OUT = Path(os.environ.get("RELAYRL_OUT", "/out"))
RESULTS = ROOT / "results"
ALGOS = {"DQN": "dqn", "Greedy batching": "greedy", "No batching": "no_batch"}

@st.cache_resource
def resources():
    return load_config(), RoadNetwork(ROOT / "data"), load_model()

cfg, net, model = resources()
summary = json.load(open(RESULTS / "evaluation_summary.json"))
REAL = net.meta["source"] == "osm"

def policy(key):
    if key == "dqn":
        return make_dqn_policy(model)
    if key == "greedy":
        return make_greedy(summary["greedy"]["max_added_min"], summary["greedy"]["max_late_min"])
    return never_batch

def new_env(s):
    return DeliveryEnv(cfg, net, traffic=s["traffic"], n_riders=s["riders"])

@st.cache_data(show_spinner="Simulating shift…")
def simulate(demand, riders, seed, traffic, algo):
    """Run one episode, keeping a snapshot of the simulator at every decision point."""
    env = new_env({"traffic": traffic, "riders": riders})
    env.reset(seed=seed, options={"demand": demand})
    act, snapshots, done = policy(algo), [], False
    while not done:
        a = 0
        if env.decision is not None:
            a = act(env)
            snapshots.append({"env": env.clone(), "obs": env._observe(), "action": a})
        _, _, done, _, info = env.step(a)
    return env, snapshots, info["metrics"]

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛵 RelayRL")
page = st.sidebar.radio("Section", ["Dispatch Control Center", "Episode Replay", "Research & Results"])
st.sidebar.divider()
demand = st.sidebar.selectbox("Demand level", DEMAND_LEVELS, index=1)
riders = st.sidebar.slider("Number of riders", 3, 10, cfg["sim"]["n_riders"])
seed = int(st.sidebar.number_input("Random seed", 0, 10_000_000, 20000, step=1))
traffic = st.sidebar.selectbox("Traffic condition", ["mixed", "normal", "peak"],
                               help="mixed = peak multiplier during a fixed window of the shift")
algo_label = st.sidebar.selectbox("Algorithm", list(ALGOS))
run_clicked = st.sidebar.button("Run simulation", type="primary", width="stretch")
compare_clicked = st.sidebar.button("Compare strategies", width="stretch")
if run_clicked or "settings" not in st.session_state:
    st.session_state.settings = (demand, riders, seed, traffic, ALGOS[algo_label])
settings = st.session_state.settings

road = "OpenStreetMap road data" if REAL else "a SYNTHETIC street network (not real roads)"
st.info(f"Research simulation using {road} and synthetically generated orders. "
        "Not connected to Talabat or live courier GPS.", icon="ℹ️")
if not REAL:
    st.warning("This build has no OpenStreetMap data. Run `python -m scripts.run_all --source osm` "
               "to rebuild on real 6th of October roads.", icon="⚠️")
tiles = st.sidebar.toggle("Online map tiles", False, disabled=not REAL,
                          help="Optional background tiles. Roads are always drawn from local data.")

def show_compare():
    st.subheader("Strategy comparison on the same scenario")
    rows = []
    for label, key in ALGOS.items():
        m = simulate(demand, riders, seed, traffic, key)[2]
        rows.append({"Strategy": label, **{METRICS[k][0]: m[k] for k in METRICS}})
    st.dataframe(pd.DataFrame(rows).set_index("Strategy").style.format("{:.2f}"), width="stretch")
    st.caption(f"One scenario only (seed {seed}, {demand} demand, {riders} riders, {traffic} traffic). "
               "See Research & Results for the 100-seed evaluation.")

if compare_clicked:
    show_compare()

# ------------------------------------------------------------------ page 1
def control_center():
    st.title("Dispatch Control Center")
    env, snaps, final = simulate(*settings)
    st.caption("Showing: {} demand · {} riders · seed {} · {} traffic · {}. "
               "Press Run simulation to apply sidebar changes.".format(*settings[:4], settings[4].upper()))
    if not snaps:
        st.write("No batching decision arose in this scenario.")
        return
    def label(i):
        e = snaps[i]["env"]
        return (f"t = {e.now:6.1f} min · order #{e.decision['order']} · candidate rider "
                f"R{e.decision['rider'] + 1} · {'BATCH' if snaps[i]['action'] else 'no batch'}")
    i = st.selectbox("Incoming order (decision point)", range(len(snaps)), format_func=label)
    e, obs = snaps[i]["env"], snaps[i]["obs"]
    d = e.decision
    order, old = e.orders[d["order"]], e.orders[d["existing"]]

    c = st.columns(5)
    c[0].metric("Simulation time", f"{e.now:.0f} min")
    c[1].metric("Demand", settings[0])
    c[2].metric("Traffic multiplier", f"×{e.traffic_at(e.now):.2f}")
    c[3].metric("Idle riders", f"{sum(r.idle for r in e.riders)} / {e.n_riders}")
    c[4].metric("Queued orders", len(e.pending))

    left, right = st.columns([3, 2])
    with left:
        view = st.radio("Map view", ["Current routes", "If batched", "If not batched"], horizontal=True)
        st.plotly_chart(viz.state_map(e, view=view, tiles=tiles), width="stretch")
    with right:
        st.subheader("Batching decision")
        q = q_values(model, obs)
        dqn_a, greedy_a = int(q.argmax()), policy("greedy")(e)
        a, b = st.columns(2)
        for col, who, act in ((a, "DQN recommendation", dqn_a), (b, "Greedy would", greedy_a)):
            col.caption(who)
            col.markdown(f"#### {'✅ BATCH' if act else '⛔ DO NOT BATCH'}")
        st.table(pd.DataFrame({
            "Candidate rider": [f"R{d['rider'] + 1}"],
            "Current active order": [f"#{old.id} ({'on board' if old.picked_at is not None else 'not yet collected'})"],
            "New order": [f"#{order.id}, ready in {max(0, order.ready - e.now):.0f} min"],
            "Added route time": [f"{d['added_min']:+.1f} min / {d['added_km']:+.2f} km"],
            "Existing order slack (now → batched)": [f"{d['existing_slack_now']:+.1f} → {d['existing_slack_batch']:+.1f} min"],
            "New order slack (batched)": [f"{d['new_slack_batch']:+.1f} min"],
            "New order slack (not batched)": [f"{d['new_slack_alt']:+.1f} min"],
        }, index=["Value"]).T)
        st.markdown(explain(e, d, q))
    st.subheader("Fleet and open orders")
    a, b = st.columns(2)
    a.dataframe(pd.DataFrame([{
        "Rider": f"R{r.id + 1}", "Load": f"{len(r.active_orders())}/{cfg['sim']['capacity']}",
        "Orders": ", ".join(f"#{x}" for x in r.active_orders()) or "idle",
        "Route left (min)": round(e.project(r, r.stops)["end"] - e.now, 1) if r.stops else 0.0,
        "Distance (km)": round(r.km, 1)} for r in e.riders]), hide_index=True, width="stretch")
    open_orders = [o for o in e.orders if o.status != "not_arrived" and o.delivered_at is None]
    b.dataframe(pd.DataFrame([{
        "Order": f"#{o.id}", "Status": o.status, "Ready at": round(o.ready, 1),
        "Deadline": round(o.deadline, 1), "Minutes to deadline": round(o.deadline - e.now, 1)}
        for o in open_orders]), hide_index=True, width="stretch")

    with st.expander("Decision sandbox: edit the inputs and see how the DQN responds"):
        st.caption("Hypothetical what-if on the network's input features. It does not change the simulation.")
        x = obs.copy()
        cols = st.columns(3)
        for col, (name, text, scale, lo, hi) in zip(cols * 2, [
                ("added_route_min", "Added route time (min)", 20, 0.0, 20.0),
                ("existing_slack_batch", "Existing order slack if batched (min)", 30, -30.0, 30.0),
                ("new_slack_batch", "New order slack if batched (min)", 30, -30.0, 30.0),
                ("new_slack_alternative", "New order slack if not batched (min)", 30, -30.0, 30.0),
                ("idle_share", "Share of riders idle", 1, 0.0, 1.0),
                ("pending", "Queued orders", 10, 0.0, 10.0)]):
            k = viz.FEATURES.index(name)
            start = float(min(max(obs[k] * scale, lo), hi))
            x[k] = col.slider(text, lo, hi, start, key=f"sb_{name}_{i}_{settings}") / scale
        qx = q_values(model, x)
        st.write(f"**DQN: {'BATCH' if qx.argmax() else 'DO NOT BATCH'}** · Q(no batch) = {qx[0]:.2f}, Q(batch) = {qx[1]:.2f}")

def explain(e, d, q):
    late_batch = max(0, -d["existing_slack_batch"]) + max(0, -d["new_slack_batch"])
    late_alone = max(0, -d["new_slack_alt"]) + max(0, -d["existing_slack_now"])
    return (f"**Inputs behind this choice**\n"
            f"- Batching adds **{d['added_min']:.1f} min** of route; serving the order separately takes about "
            f"**{d['alt_min']:.1f} min** of another rider's time"
            f"{'' if d['idle_rider'] is not None else ' (estimate: no rider is idle)'}.\n"
            f"- Projected lateness: **{late_batch:.1f} min** if batched, **{late_alone:.1f} min** if not.\n"
            f"- Q(no batch) = {q[0]:.2f}, Q(batch) = {q[1]:.2f}; gap {q[1] - q[0]:+.2f}. "
            "The network picks the larger value. These bullets describe its inputs; "
            "they are not a causal explanation of the network.")

# ------------------------------------------------------------------ page 2
def replay():
    st.title("Episode Replay")
    env, snaps, m = simulate(*settings)
    st.caption("Episode: {} demand · {} riders · seed {} · {} traffic · {}".format(*settings[:4], settings[4].upper()))
    c = st.columns(5)
    c[0].metric("Cost J", f"{m['cost']:.0f}")
    c[1].metric("On-time", f"{m['on_time_rate']:.0%}")
    c[2].metric("Late minutes", f"{m['late_min']:.0f}")
    c[3].metric("Batches accepted", f"{m['batches']} / {m['decisions']}")
    c[4].metric("Unserved", m["unserved"])

    st.subheader("Live animation")
    a, b, c_ = st.columns(3)
    end = int(env.now) + 1
    first = a.slider("Start at minute", 0, max(end - 10, 1), 0, 5)
    length = b.select_slider("Minutes to animate", [15, 30, 60, 90, 180], 60)
    speed = c_.select_slider("Speed", ["slow", "normal", "fast"], "normal")
    st.plotly_chart(viz.animated_map(env, first, min(length, end - first), tiles=tiles,
                                     frame_ms={"slow": 260, "normal": 130, "fast": 60}[speed]),
                    width="stretch", key=f"anim_{settings}_{first}_{length}_{speed}_{tiles}")
    st.caption("Press Play. Rider labels show orders carried; a red star marks a newly batched pickup.")

    st.subheader("Inspect one moment")
    t = st.slider("Simulation time (min)", 0.0, float(round(env.now + 0.5)), 30.0, 1.0)
    left, right = st.columns([3, 2])
    left.plotly_chart(viz.replay_map(env, t, tiles=tiles), width="stretch")
    text = {"arrival": "Order arrived", "assign": "Assigned", "batch": "BATCH accepted",
            "reject_batch": "Batch rejected", "queued": "Queued (no idle rider)",
            "pickup": "Picked up", "delivery": "Delivered"}
    rows = []
    for when, kind, order, rider in sorted(env.events, key=lambda x: x[0]):
        note = text[kind]
        if kind == "delivery":
            late = when - env.orders[order].deadline
            note += f" LATE by {late:.1f} min" if late > 0 else " on time"
        rows.append({"Time": round(when, 1), "Event": note, "Order": f"#{order}",
                     "Rider": "" if rider is None else f"R{rider + 1}"})
    log = pd.DataFrame(rows)
    right.subheader("Events so far")
    right.dataframe(log[log.Time <= t].iloc[::-1], hide_index=True, height=520, width="stretch")
    st.subheader("Rider timeline")
    st.plotly_chart(viz.timeline(env, t), width="stretch")
    if st.button("Export this episode to the output folder"):
        payload = {"settings": settings, "metrics": m, "events": rows}
        name = f"episode_{datetime.now():%Y%m%d_%H%M%S}.json"
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / name).write_text(json.dumps(payload, indent=1))
            st.success(f"Saved {OUT / name}")
        except OSError as err:
            st.warning(f"Could not write to {OUT}: {err}")
        st.download_button("Download JSON", json.dumps(payload), name)

# ------------------------------------------------------------------ page 3
def research():
    st.title("Research & Results")
    s = summary
    st.write(f"Held-out evaluation: **{s['n_seeds']} paired scenarios per demand level** "
             f"(seeds {s['test_seeds'][0]}–{s['test_seeds'][1]}). Road data: **{s['data_source']}**. "
             f"Constraint violations: **{s['total_violations']}**.")
    tabs = st.tabs(["Comparison", "Training", "Statistics", "Robustness", "Failure analysis", "Architecture"])
    df = pd.read_csv(RESULTS / "comparison.csv")
    with tabs[0]:
        metric = st.selectbox("Metric", list(METRICS), format_func=lambda k: METRICS[k][0])
        st.plotly_chart(viz.comparison_bars(s, metric), width="stretch")
        level = st.radio("Demand level", DEMAND_LEVELS, horizontal=True, index=1, key="table_level")
        table = df[df.demand == level].groupby("policy")[list(METRICS)].mean()
        table = table.rename(index={**{v: k for k, v in ALGOS.items()}, "always_batch": "Always batch (ref.)",
                                    "cost_compare": "Myopic cost rule (ref.)",
                                    "fleet_aware": "Fleet-aware greedy (ref.)"},
                             columns={k: v[0] for k, v in METRICS.items()})
        st.dataframe(table.T.style.format("{:.2f}"),
                     width="stretch")
    with tabs[1]:
        st.image(str(RESULTS / "training_curve.png"))
        st.write("Cost on the test seeds for every independently trained model:")
        st.dataframe(pd.DataFrame(s["per_train_seed"]).T.style.format("{:.1f}"))
        tuning = RESULTS / "dqn_tuning.csv"
        if tuning.exists():
            st.write("Hyper-parameter ablation (validation seeds only):")
            st.dataframe(pd.read_csv(tuning), hide_index=True)
    with tabs[2]:
        st.write("Paired differences DQN − baseline (same scenarios).")
        rows = [{"Demand": d, "Baseline": p, "Metric": METRICS[m][0], "Mean diff": v["mean"],
                 "CI low": v["ci_low"], "CI high": v["ci_high"], "p (t)": v["p_ttest"],
                 "p (Wilcoxon)": v["p_wilcoxon"]}
                for d, ps in s["paired"].items() for p, ms in ps.items() for m, v in ms.items()
                if m in ("cost", "on_time_rate", "late_min", "avg_delivery_min", "fleet_km")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with tabs[3]:
        st.write("Medium demand, trained model unchanged, conditions altered.")
        st.dataframe(pd.DataFrame([{
            "Condition": k, "No batching": v["cost"]["no_batch"], "Greedy": v["cost"]["greedy"],
            "DQN": v["cost"]["dqn"], "DQN − greedy": v["dqn_minus_greedy"]["mean"],
            "CI low": v["dqn_minus_greedy"]["ci_low"], "CI high": v["dqn_minus_greedy"]["ci_high"]}
            for k, v in s["robustness"].items()]).round(1), hide_index=True, width="stretch")
    with tabs[5]:
        st.image(str(ROOT / "docs" / "architecture.png"), width="stretch")
    with tabs[4]:
        wide = df.pivot_table(index=["demand", "seed"], columns="policy", values="cost")
        diff = (wide.dqn - wide.greedy).rename("DQN − greedy cost").reset_index()
        st.plotly_chart(viz.difference_hist(diff), width="stretch")
        a, b = st.columns(2)
        a.metric("Scenarios where DQN is worse than greedy", f"{(diff.iloc[:, 2] > 0).mean():.0%}")
        b.metric("Scenarios where DQN is worse than no batching", f"{(wide.dqn > wide.no_batch).mean():.0%}")
        st.write("Ten worst scenarios for DQN relative to greedy (reload them with the sidebar seed):")
        st.dataframe(diff.sort_values("DQN − greedy cost", ascending=False).head(10), hide_index=True)

{"Dispatch Control Center": control_center, "Episode Replay": replay, "Research & Results": research}[page]()
if REAL:
    st.caption("Road data © OpenStreetMap contributors, available under the Open Database License (ODbL).")
else:
    st.caption("Synthetic road network generated by this project. Real-data builds use "
               "OpenStreetMap (© OpenStreetMap contributors, ODbL).")
