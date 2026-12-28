"""Write docs/demo_animation.html: a self-contained, auto-playing example shift (works offline).

  python -m scripts.make_demo
"""
import viz
from environment.config import ROOT
from environment.delivery_env import DeliveryEnv
from agents.agent import load_model, make_dqn_policy
from agents.rollout import run_episode

SEED, DEMAND, MINUTES = 20000, "medium", 60

def main():
    env = DeliveryEnv()
    metrics = run_episode(env, make_dqn_policy(load_model()), SEED, DEMAND)
    fig = viz.animated_map(env, 0, MINUTES, frame_ms=130)
    fig.update_layout(margin=dict(t=50), title=dict(
        text=f"RelayRL example: DQN dispatcher, {DEMAND} demand, seed {SEED}, first {MINUTES} minutes "
             "(simulated orders, not live data)<br><sup>Road data © OpenStreetMap contributors (ODbL)</sup>"))
    out = ROOT / "docs" / "demo_animation.html"
    fig.write_html(out, include_plotlyjs=True, auto_play=True,
                   animation_opts=dict(frame=dict(duration=130, redraw=True), transition=dict(duration=0)))
    batched = [(round(t, 1), o, r + 1) for t, kind, o, r in env.events if kind == "batch" and t <= MINUTES]
    print(f"wrote {out}\nbatches in view (minute, order, rider): {batched}\nfull-shift cost {metrics['cost']:.0f}")

if __name__ == "__main__":
    main()
