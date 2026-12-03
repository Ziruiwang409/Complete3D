"""Frozen navigation agents: the released DD-PPO PointNav policies and the navmesh oracle.

DD-PPO checkpoints (habitat_baselines/rl/ddppo README, Gibson-trained): depth = ResNet50 + 2-layer
LSTM(512) on 256² depth; rgb = SE-ResNeXt50 + 2-layer LSTM(512) on 256² RGB with running-mean/var
input normalisation. Both take `pointgoal_with_gps_compass` (polar, 2-d) and emit one of
[stop, move_forward, turn_left, turn_right]. Checkpoints store `state_dict` under an `actor_critic.`
prefix; loading is strict — a key mismatch is reported, never silently ignored.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gym import spaces

AGENT_SPECS = {
    "ddppo_depth": {"visual": "depth", "backbone": "resnet50", "normalize": False},
    "ddppo_depth_4plus": {"visual": "depth", "backbone": "resnet50", "normalize": False},
    "ddppo_rgb": {"visual": "rgb", "backbone": "se_resneXt50", "normalize": True},
}
ACTIONS = ["stop", "move_forward", "turn_left", "turn_right"]
HIDDEN = 512
RNN_LAYERS = 2


def observation_space(visual: str) -> spaces.Dict:
    if visual == "depth":
        vis = spaces.Box(low=0.0, high=1.0, shape=(256, 256, 1), dtype=np.float32)
    else:
        vis = spaces.Box(low=0, high=255, shape=(256, 256, 3), dtype=np.uint8)
    goal = spaces.Box(low=np.finfo(np.float32).min, high=np.finfo(np.float32).max, shape=(2,), dtype=np.float32)
    return spaces.Dict({visual: vis, "pointgoal_with_gps_compass": goal})


def build_policy(agent: str, ckpt: str | Path, device: torch.device):
    """PointNavResNetPolicy with the checkpoint's architecture, weights loaded strictly."""
    from habitat_baselines.rl.ddppo.policy.resnet_policy import PointNavResNetPolicy

    spec = AGENT_SPECS[agent]
    obs_space = observation_space(spec["visual"])
    act_space = spaces.Discrete(len(ACTIONS))
    policy = PointNavResNetPolicy(
        obs_space,
        act_space,
        hidden_size=HIDDEN,
        num_recurrent_layers=RNN_LAYERS,
        rnn_type="LSTM",
        backbone=spec["backbone"],
        normalize_visual_inputs=spec["normalize"],
    )
    # the released checkpoints pickle an argparse.Namespace config, so torch >= 2.6 needs weights_only=False; load only the official files
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    sd = {(k[len("actor_critic."):] if k.startswith("actor_critic.") else k): v for k, v in sd.items()}
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{agent}: state-dict mismatch — missing {sorted(missing)[:20]} … ({len(missing)}), "
                           f"unexpected {sorted(unexpected)[:20]} … ({len(unexpected)})")
    policy.to(device).eval()
    return policy


class PolicyRunner:
    """Recurrent-state bookkeeping for one env (batch of 1); greedy actions."""

    def __init__(self, agent: str, policy, device: torch.device):
        self.agent, self.policy, self.device = agent, policy, device
        self.visual = AGENT_SPECS[agent]["visual"]
        self.reset()

    def reset(self) -> None:
        n_layers = getattr(self.policy, "num_recurrent_layers", RNN_LAYERS)
        self.h = torch.zeros(1, n_layers, HIDDEN, device=self.device)
        self.prev = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.mask = torch.zeros(1, 1, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def act(self, obs: dict) -> int:
        from habitat_baselines.utils.common import batch_obs

        filtered = {self.visual: obs[self.visual], "pointgoal_with_gps_compass": obs["pointgoal_with_gps_compass"]}
        batch = batch_obs([filtered], device=self.device)
        out = self.policy.act(batch, self.h, self.prev, self.mask, deterministic=True)
        actions = out.actions if hasattr(out, "actions") else out[1]
        self.h = out.rnn_hidden_states if hasattr(out, "rnn_hidden_states") else out[3]
        self.prev.copy_(actions)
        self.mask.fill_(True)
        return int(actions.item())


class OracleRunner:
    """Navmesh shortest-path follower (habitat-lab): the map-only control, no perception."""

    def __init__(self, sim, goal_radius: float = 0.2):
        from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

        self.follower = ShortestPathFollower(sim, goal_radius, return_one_hot=False, stop_on_error=True)
        self.goal = None

    def reset(self, goal_position=None) -> None:
        self.goal = np.asarray(goal_position, dtype=np.float32) if goal_position is not None else None

    def act(self, obs: dict) -> int:
        a = self.follower.get_next_action(self.goal)
        return 0 if a is None else int(a)
