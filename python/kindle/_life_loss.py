"""Raw-frame life-loss monitor for life-terminal training and life-reset evaluation."""

import gymnasium as gym


class LifeLossMonitor(gym.Wrapper):
    """Count lives lost on raw frames, so frame pooling cannot hide a loss followed by a gain.

    Rewards, observations and episode flags pass through unchanged."""

    def __init__(self, env):
        super().__init__(env)
        self.losses = 0

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.losses = 0
        return result

    def step(self, action):
        before = self.unwrapped.ale.lives()
        result = self.env.step(action)
        self.losses += max(before - self.unwrapped.ale.lives(), 0)
        return result

    def take_losses(self):
        losses, self.losses = self.losses, 0
        return losses
