import numpy as np


class Agent:
    def observe(self, transition):
        pass

    def end_episode(self, trajectory, episode, flush=False):
        raise NotImplementedError

    def state_dict(self):
        raise NotImplementedError

    def load_state_dict(self, state):
        raise NotImplementedError


def returns_to_go(rewards, gamma):
    result = np.empty(len(rewards), np.float64)
    value = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        value = float(rewards[i]) + gamma * value
        result[i] = value
    return result


def q_features(states, actions, count=4):
    states = np.asarray(states, np.float32)
    actions = np.asarray(actions, np.int64)
    return np.concatenate((states, np.eye(count, dtype=np.float32)[actions]), axis=1)


def q_queries(states, count=4):
    states = np.asarray(states, np.float32)
    return q_features(
        np.repeat(states, count, axis=0), np.tile(np.arange(count), len(states)), count
    )
