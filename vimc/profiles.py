"""Small training and evaluation budgets used by the smoke matrix."""

SMOKE_EPISODES = 4
SMOKE_EVALUATION_LEVELS = 1
DONKEY_FINAL_SEEDS = (20000,)


def discrete_smoke(cfg: dict) -> None:
    cfg.update(
        episodes=SMOKE_EPISODES,
        max_steps=4,
        evaluation_levels=SMOKE_EVALUATION_LEVELS,
        n_estimators=1,
        buffer_size=128,
        learning_starts=1,
        batch_size=2,
        train_freq=1,
        rollout_steps=4,
        n_epochs=1,
        n_critic_updates=1,
        fqi_iterations=2,
    )


def driving_smoke(cfg: dict, shared: bool) -> None:
    cfg["smoke_steps"] = 2
    cfg["evaluation"].update(after_episodes=[], final_seeds=list(DONKEY_FINAL_SEEDS))
    if shared:
        cfg.update(
            total_training_episodes=SMOKE_EPISODES, rounds=1, initial_context_rows=10
        )
        cfg["tabpfn"]["n_estimators"] = 1
    else:
        cfg.update(
            episodes=SMOKE_EPISODES,
            n_estimators=1,
            fqi_iterations=2,
            learning_starts=1,
            buffer_size=1200,
            train_freq=1,
            batch_size=4,
        )
