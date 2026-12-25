"""Rebuild everything: map -> training -> evaluation -> report and slides -> tests.

  python -m scripts.run_all --source osm      # real OpenStreetMap roads (needs internet once)
"""
import argparse, subprocess, sys
from environment.config import ROOT

def step(*args):
    print("\n>>>", *args, flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "osm", "file", "synthetic"], default="auto")
    ap.add_argument("--osm-file")
    ap.add_argument("--skip-tuning", action="store_true", help="skip the DQN ablation (about 30 min)")
    args = ap.parse_args()
    step("scripts.prepare_map", "--source", args.source,
         *(["--osm-file", args.osm_file] if args.osm_file else []))
    (ROOT / "results" / "dqn_tuning.csv").unlink(missing_ok=True)    # old map's ablation is stale
    if not args.skip_tuning:
        step("scripts.tune_dqn", "--round", "realized")
        step("scripts.tune_dqn", "--round", "committed")
    step("agents.train_dqn")
    step("evaluation.evaluate")
    step("scripts.make_report")
    step("pytest", "-q", "tests")

if __name__ == "__main__":
    main()
