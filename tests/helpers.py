def play(env, seed, demand, policy):
    """Play one episode; returns (summed reward, final info)."""
    env.reset(seed=seed, options={"demand": demand})
    total, done, steps = 0.0, False, 0
    while not done:
        _, r, done, _, info = env.step(policy(env) if env.decision is not None else 0)
        total += r
        steps += 1
        assert steps < 500, "episode did not terminate"
    return total, info
