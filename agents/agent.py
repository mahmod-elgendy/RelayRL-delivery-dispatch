"""Load a saved DQN and expose it as a policy. Never trains."""
from stable_baselines3 import DQN
from environment.config import ROOT

def load_model(path=ROOT / "models" / "dqn_agent.zip"):
    return DQN.load(path, device="cpu")

def q_values(model, obs):
    tensor, _ = model.policy.obs_to_tensor(obs)
    return model.q_net(tensor).detach().numpy()[0]

def make_dqn_policy(model):
    def policy(env):
        action, _ = model.predict(env._observe(), deterministic=True)
        return int(action)
    return policy
