def run_episode(env, policy, seed, demand):
    env.reset(seed=seed, options={"demand": demand})
    done = False
    while not done:
        action = policy(env) if env.decision is not None else 0
        _, _, done, _, info = env.step(action)
    return info["metrics"]
