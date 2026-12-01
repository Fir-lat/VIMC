from .policy_core import STATE_DIM, N_ACTIONS
from .expert_init import load_experts
from .mc_core import MCContext


def initialize_context(cfg):
    training = dict(
        cfg,
        expert=dict(cfg["warm_start"], episodes=5, rows=980),
        reward_family=cfg["arm"],
        actions=N_ACTIONS,
        features=STATE_DIM,
    )
    trajectories = load_experts(training)
    context = MCContext(cfg["budget"], N_ACTIONS, strategy="fifo", admission_rule="all")
    for episode, trajectory in enumerate(trajectories, -5):
        context.add(episode, trajectory, cfg["gamma"])
    return context, dict(
        episodes=5,
        rows=len(context),
        manifest_sha256=cfg["warm_start"]["manifest_sha256"],
    )
