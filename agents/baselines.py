"""Hand-designed policies. Each maps the current decision of an env to action 0 or 1."""

def never_batch(env):
    return 0

def always_batch(env):
    return 1

def make_greedy(max_added_min, max_late_min):
    """Accept if the extra route time is small and neither order is projected too late."""
    def policy(env):
        d = env.decision
        return int(d["added_min"] <= max_added_min
                   and -d["existing_slack_batch"] <= max_late_min
                   and -d["new_slack_batch"] <= max_late_min)
    return policy

def make_fleet_aware(max_added_idle, max_added_busy, max_late_min):
    """Greedy with a separate threshold for when no rider is idle (reference)."""
    with_idle = make_greedy(max_added_idle, max_late_min)
    none_idle = make_greedy(max_added_busy, max_late_min)
    def policy(env):
        return (none_idle if env.decision["idle_rider"] is None else with_idle)(env)
    return policy

def make_cost_compare(weights):
    """Stronger one-step heuristic (reference only): compare the estimated marginal cost of both options."""
    def policy(env):
        d = env.decision
        late = lambda slack: max(0.0, -slack)
        batch = (weights["w_fleet_min"] * d["added_min"] + weights["w_fleet_km"] * d["added_km"]
                 + weights["w_late_min"] * (late(d["existing_slack_batch"]) - late(d["existing_slack_now"])
                                            + late(d["new_slack_batch"])))
        alone = (weights["w_fleet_min"] * d["alt_min"] + weights["w_fleet_km"] * d["alt_km"]
                 + weights["w_late_min"] * late(d["new_slack_alt"]))
        return int(batch < alone)
    return policy
