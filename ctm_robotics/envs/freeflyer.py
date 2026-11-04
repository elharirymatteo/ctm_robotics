"""
envs/freeflyer.py

2-D free-flyer (planar spacecraft) proxy for an IsaacLab floating platform.

State (world frame): (x, y, theta, vx, vy, omega). Body-frame velocity
(vx_b, vy_b) is the world velocity rotated into the body frame.

Tasks:
  goto     — reach origin with heading 0 (GoToPose).
  trackvel — track a body-frame velocity / yaw-rate command resampled every
             200 steps (TrackVel).

PO variants zero the (vx_b, vy_b, omega) observation dims; `last_full_obs`
and info["full_obs"] keep the true values.

trackvel_drop — trackvel full obs plus a final `vel_visible` flag (index 17);
             the velocity dims are zeroed whenever the flag is 0. Visibility is a
             two-state Markov chain (stay with prob drop_p_stay, start visible).

Observation entries dist (goto) and x_rel, y_rel (trackvel) are in metres
(× POS_SCALE).

Default disturbance: Gaussian body force std disturbance_std = 0.3 N per axis
(torque std 0.3/5), ~30 % of per-step control authority, mirroring IsaacLab
wrench randomisation; pass disturbance_std=0.0 for deterministic dynamics.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

MASS = 5.0       # kg
INERTIA = 0.1    # kg m^2
DT = 0.1         # s
THRUST = 1.0     # N
TORQUE = 0.2     # N m
N_ACTIONS = 7
BOUNDARY = 6.0   # m (goto only)
SEGMENT_STEPS = 200  # trackvel target resample period
POS_SCALE = 0.2  # metres -> observation units (keeps positions O(1))

# action -> (body fx, body fy, torque) in units of THRUST / TORQUE
_ACTION_TABLE = np.array([
    [0, 0, 0],    # 0 none
    [1, 0, 0],    # 1 +x body
    [-1, 0, 0],   # 2 -x body
    [0, 1, 0],    # 3 +y body
    [0, -1, 0],   # 4 -y body
    [0, 0, 1],    # 5 +yaw
    [0, 0, -1],   # 6 -yaw
], dtype=np.float64)

_ONEHOT_NAMES = [f"a{i}" for i in range(N_ACTIONS)]
_GOTO_NAMES = ["dist", "cos_hdg_to_target", "sin_hdg_to_target",
               "cos_hdg_err", "sin_hdg_err", "vx_b", "vy_b", "omega"] + _ONEHOT_NAMES
_TRACKVEL_NAMES = ["vx_star", "vy_star", "omega_star", "x_rel", "y_rel",
                   "cos_theta_rel", "sin_theta_rel"] + _ONEHOT_NAMES + ["vx_b", "vy_b", "omega"]
_DROP_NAMES = _TRACKVEL_NAMES + ["vel_visible"]
_HIDDEN_IDX = {"goto": [5, 6, 7], "trackvel": [14, 15, 16], "trackvel_drop": [14, 15, 16]}
_NAMES = {"goto": _GOTO_NAMES, "trackvel": _TRACKVEL_NAMES, "trackvel_drop": _DROP_NAMES}


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rot(theta, v):
    """Rotate 2-vector v by angle theta."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class FreeFlyerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: str = "goto", partial_obs: bool = False,
                 disturbance_std: float = 0.3, seed: int | None = None,
                 drop_p_stay: float = 0.9):
        assert task in ("goto", "trackvel", "trackvel_drop"), task
        self.task = task
        self.partial_obs = partial_obs
        self.disturbance_std = disturbance_std
        self.drop_p_stay = drop_p_stay
        self.hidden_idx = _HIDDEN_IDX[task]
        obs_dim = len(_NAMES[task])
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)

    # ------------------------------------------------------------------ helpers
    def _body_vel(self):
        vx_b, vy_b = _rot(-self.state[2], self.state[3:5])
        return np.array([vx_b, vy_b, self.state[5]])

    def _sample_target(self):
        speed = self.np_random.uniform(0.05, 0.3)
        direction = self.np_random.uniform(-np.pi, np.pi)
        self._target = np.array([speed * np.cos(direction), speed * np.sin(direction),
                                 self.np_random.uniform(-0.3, 0.3)])
        self._seg_start_pose = self.state[:3].copy()
        self._seg_step = 0

    def _full_obs(self):
        x, y, theta = self.state[:3]
        hidden = self._body_vel()
        onehot = np.zeros(N_ACTIONS)
        onehot[self._last_action] = 1.0
        if self.task == "goto":
            dist = np.hypot(x, y)
            hdg_to_target = np.arctan2(-y, -x) - theta
            hdg_err = -theta
            obs = np.concatenate([[POS_SCALE * dist, np.cos(hdg_to_target), np.sin(hdg_to_target),
                                   np.cos(hdg_err), np.sin(hdg_err)], hidden, onehot])
        else:
            x0, y0, theta0 = self._seg_start_pose
            x_rel, y_rel = _rot(-theta0, np.array([x - x0, y - y0]))
            theta_rel = theta - theta0
            obs = np.concatenate([self._target, [POS_SCALE * x_rel, POS_SCALE * y_rel, np.cos(theta_rel),
                                                 np.sin(theta_rel)], onehot, hidden])
            if self.task == "trackvel_drop":
                obs = np.append(obs, float(self._vel_visible))
        return obs.astype(np.float32), hidden

    def _observe(self):
        full, hidden = self._full_obs()
        self.last_full_obs = full
        obs = full.copy()
        if self.partial_obs or (self.task == "trackvel_drop" and not self._vel_visible):
            obs[self.hidden_idx] = 0.0
        return obs, {"full_obs": full.copy(), "hidden": hidden}

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        heading = self.np_random.uniform(-np.pi, np.pi)
        if self.task == "goto":
            r = self.np_random.uniform(1.0, 3.0)
            bearing = self.np_random.uniform(-np.pi, np.pi)
            self.state = np.array([r * np.cos(bearing), r * np.sin(bearing), heading, 0.0, 0.0, 0.0])
        else:
            self.state = np.array([0.0, 0.0, heading, 0.0, 0.0, 0.0])
            self._sample_target()
        self._last_action = 0
        self._vel_visible = True
        return self._observe()

    def step(self, action):
        action = int(action)
        fx_b, fy_b, tq = _ACTION_TABLE[action]
        force = _rot(self.state[2], np.array([fx_b, fy_b]) * THRUST)
        torque = tq * TORQUE
        if self.disturbance_std > 0.0:
            force = force + self.np_random.normal(0.0, self.disturbance_std, size=2)
            torque = torque + self.np_random.normal(0.0, self.disturbance_std / 5)

        # semi-implicit Euler: velocities first, then positions with new velocities
        self.state[3:5] += force / MASS * DT
        self.state[5] += torque / INERTIA * DT
        self.state[0:2] += self.state[3:5] * DT
        self.state[2] = _wrap(self.state[2] + self.state[5] * DT)
        self._last_action = action

        terminated = False
        action_cost = 0.01 * float(action != 0)
        if self.task == "goto":
            dist = np.hypot(self.state[0], self.state[1])
            if dist > BOUNDARY:
                reward, terminated = -10.0, True
            else:
                hdg_err = _wrap(-self.state[2])
                reward = (np.exp(-dist / 1.0) + 0.5 * np.exp(-abs(hdg_err) / 0.5)
                          - 0.05 * (abs(self.state[3]) + abs(self.state[4]))
                          - 0.05 * abs(self.state[5]) - action_cost)
        else:
            v = self._body_vel()
            reward = (np.exp(-np.linalg.norm(v[:2] - self._target[:2]) / 0.1)
                      + 0.5 * np.exp(-abs(v[2] - self._target[2]) / 0.1) - action_cost)
            self._seg_step += 1
            if self._seg_step >= SEGMENT_STEPS:
                self._sample_target()
            if self.task == "trackvel_drop" and self.np_random.random() >= self.drop_p_stay:
                self._vel_visible = not self._vel_visible

        obs, info = self._observe()
        return obs, float(reward), terminated, False, info


_ENVS = {
    "FreeFlyer-GoToPose-v0": ("goto", False, 500),
    "FreeFlyer-GoToPose-PO-v0": ("goto", True, 500),
    "FreeFlyer-TrackVel-v0": ("trackvel", False, 1000),
    "FreeFlyer-TrackVel-PO-v0": ("trackvel", True, 1000),
    "FreeFlyer-TrackVel-Drop-v0": ("trackvel_drop", False, 1000),
}

# hidden_idx / visible_idx are the same for full and PO variants: they name the
# velocity dims of full_obs (hidden in PO) and the remaining always-visible dims.
META = {}
for _env_id, (_task, _po, _max_steps) in _ENVS.items():
    _names = _NAMES[_task]
    _flag = _names.index("vel_visible") if "vel_visible" in _names else None
    META[_env_id] = {
        "obs_names": list(_names),
        "visible_idx": [i for i in range(len(_names)) if i not in _HIDDEN_IDX[_task] and i != _flag],
        "hidden_idx": list(_HIDDEN_IDX[_task]),
        "hidden_names": ["vx_b", "vy_b", "omega"],
        "brake_actions": {"vx_b": (1, 2), "vy_b": (3, 4), "omega": (5, 6)},
        "mask_flag_idx": _flag,
    }
    gym.register(
        id=_env_id,
        entry_point="ctm_robotics.envs.freeflyer:FreeFlyerEnv",
        kwargs={"task": _task, "partial_obs": _po},
        max_episode_steps=_max_steps,
    )

# Drop variant with longer masked bursts (mean burst ~33 steps); same META indices.
META["FreeFlyer-TrackVel-Drop97-v0"] = dict(META["FreeFlyer-TrackVel-Drop-v0"])
gym.register(
    id="FreeFlyer-TrackVel-Drop97-v0",
    entry_point="ctm_robotics.envs.freeflyer:FreeFlyerEnv",
    kwargs={"task": "trackvel_drop", "partial_obs": False, "drop_p_stay": 0.97},
    max_episode_steps=1000,
)
