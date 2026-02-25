import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import pandas as pd
from collections import defaultdict

# ── Tile types ──
ICE   = 0
TREE  = 1
CAVE  = 2
START = 3
GOAL  = 4

TILE_SYMBOLS = {ICE: '.', TREE: 'T', CAVE: 'C', START: 'S', GOAL: 'I'}
TILE_COLORS  = {ICE: '#a8d8ea', TREE: '#2d6a4f', CAVE: '#6b4226', START: '#f9c74f', GOAL: '#f4a261'}

# ── Actions ──
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
ACTION_NAMES  = {UP: '↑', DOWN: '↓', LEFT: '←', RIGHT: '→'}

ROWS, COLS  = 10, 12
SLIP_PROB   = 0.3
MAX_STEPS   = 250

class IceTravelerEnv(gym.Env):
    """
    Grid world: Nesy the Ice Traveler navigates slippery ice from
    top-left (START) to bottom-right (GOAL).

    Slip mechanic:
      - With SLIP_PROB, after the intended move, Nesy slides
        one more step in the same direction (no stacking).
      - Sliding into a TREE  → dead (terminated, penalty).
      - Sliding into a CAVE  → blocked at the 1-step position.
      - Sliding out of bounds → blocked at the 1-step position.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, grid=None, slip_prob=SLIP_PROB,
                 render_mode=None, seed=None):
        super().__init__()
        self.slip_prob   = slip_prob
        self.render_mode = render_mode
        self.grid        = grid if grid is not None else self._default_grid()
        self.rows        = self.grid.shape[0]
        self.cols        = self.grid.shape[1]

        # Gym spaces
        self.observation_space = spaces.Discrete(self.rows * self.cols)
        self.action_space      = spaces.Discrete(4)

        self._start = (0, 0)
        self._goal  = (self.rows - 1, self.cols - 1)
        self._rng   = np.random.default_rng(seed)

        self.state  = self._start
        self.steps  = 0
        self.done   = False

    # ── Grid construction ─────────────────────────────────────────────────────
    def _default_grid(self):
        grid = np.full((ROWS, COLS), ICE, dtype=np.int32)

        # Trees — dangerous
        trees = [
            (0,7),
            (1,2),(1,7),(2,4),(2,9),
            (3,1),(3,6),(4,3),(4,8),
            (5,2),(5,5),(5,10),(6,4),
            (6,7),(7,1),(7,9),(8,3),
            (8,6),(8,10),(9,2)
        ]
        # Caves — safe blockers
        caves = [
            (1,5),(2,2),(3,9),(4,6),
            (5,8),(6,1),(6,10),(7,5),
            (8,8),(9,5)
        ]

        for (r, c) in trees:
            grid[r][c] = TREE
        for (r, c) in caves:
            grid[r][c] = CAVE

        grid[0][0]           = START
        grid[ROWS-1][COLS-1] = GOAL
        return grid

    # ── Core helpers ──────────────────────────────────────────────────────────
    def _rc_to_obs(self, r, c):
        return r * self.cols + c

    def _obs_to_rc(self, obs):
        return divmod(obs, self.cols)

    def _in_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _apply_move(self, r, c, action):
        """
        Returns (new_r, new_c, dead).
        dead=True if Nesy walked into a tree (intentional step only).
        """
        dr, dc  = ACTION_DELTAS[action]
        nr, nc  = r + dr, c + dc

        # Out of bounds → stay
        if not self._in_bounds(nr, nc):
            return r, c, False

        tile = self.grid[nr][nc]

        if tile == TREE:
            return nr, nc, True    # intentional walk into tree → dead
        if tile == CAVE:
            return r, c, False     # blocked by cave

        return nr, nc, False

    def _apply_slip(self, r, c, action):
        """
        Applies the slip (second forced move). Different rules:
          - Tree  → dead
          - Cave  → stay at (r, c)
          - OOB   → stay at (r, c)
        """
        dr, dc  = ACTION_DELTAS[action]
        nr, nc  = r + dr, c + dc

        if not self._in_bounds(nr, nc):
            return r, c, False     # blocked by wall

        tile = self.grid[nr][nc]

        if tile == TREE:
            return nr, nc, True    # slide into tree → dead
        if tile == CAVE:
            return r, c, False     # slide into cave → stay

        return nr, nc, False

    # ── Gym API ───────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.state = self._start
        self.steps = 0
        self.done  = False
        return self._rc_to_obs(*self.state), {}

    def step(self, action):
        assert not self.done, "Call reset() before stepping."

        r, c = self.state
        self.steps += 1

        # ── Intended move ──
        r, c, dead = self._apply_move(r, c, action)

        if dead:
            self.done  = True
            self.state = (r, c)
            return self._rc_to_obs(r, c), -10.0, True, False, {"cause": "tree"}

        # ── Check goal ───
        if self.grid[r][c] == GOAL:
            self.done  = True
            self.state = (r, c)
            return self._rc_to_obs(r, c), +20.0, True, False, {"cause": "goal"}

        # ── Slip ────
        if self._rng.random() < self.slip_prob:
            r, c, dead = self._apply_slip(r, c, action)
            if dead:
                self.done  = True
                self.state = (r, c)
                return self._rc_to_obs(r, c), -10.0, True, False, {"cause": "slip_tree"}

            # Check goal after slip
            if self._in_bounds(r, c) and self.grid[r][c] == GOAL:
                self.done  = True
                self.state = (r, c)
                return self._rc_to_obs(r, c), +20.0, True, False, {"cause": "goal_slip"}

        self.state = (r, c)

        # ── Timeout ─────
        truncated = self.steps >= MAX_STEPS

        return self._rc_to_obs(r, c), -0.1, False, truncated, {"cause": "step"}

    # ── Rendering ─────────────────────────────────────────────────────────────
    def render(self):
        grid_display = np.array(self.grid, dtype=object)
        for r in range(self.rows):
            row_str = ""
            for c in range(self.cols):
                if (r, c) == self.state:
                    row_str += " N "   # Nesy
                else:
                    row_str += f" {TILE_SYMBOLS[self.grid[r][c]]} "
            print(row_str)
        print()

    def render_matplotlib(self, ax=None, title="Nesy's World"):
        show = ax is None
        if show:
            fig, ax = plt.subplots(figsize=(14, 10))

        color_grid = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                color_grid[r][c] = self.grid[r][c]

        cmap = ListedColormap([
            TILE_COLORS[ICE], TILE_COLORS[TREE], TILE_COLORS[CAVE],
            TILE_COLORS[START], TILE_COLORS[GOAL]
        ])
        ax.imshow(color_grid, cmap=cmap, vmin=0, vmax=4)

        for r in range(self.rows):
            for c in range(self.cols):
                sym = TILE_SYMBOLS[self.grid[r][c]]
                if (r, c) == self.state:
                    ax.text(c, r, 'N', ha='center', va='center',
                            fontsize=14, fontweight='bold', color='white')
                else:
                    ax.text(c, r, sym, ha='center', va='center',
                            fontsize=10, color='white')

        ax.set_xticks(range(self.cols))
        ax.set_yticks(range(self.rows))
        ax.set_title(title, fontsize=14)

        legend = [
            mpatches.Patch(color=TILE_COLORS[ICE],   label='Ice (.)'),
            mpatches.Patch(color=TILE_COLORS[TREE],  label='Tree T — deadly'),
            mpatches.Patch(color=TILE_COLORS[CAVE],  label='Cave C — blocker'),
            mpatches.Patch(color=TILE_COLORS[START], label='Start S'),
            mpatches.Patch(color=TILE_COLORS[GOAL],  label='Igloo I — goal'),
        ]
        ax.legend(handles=legend, loc='upper right', fontsize=9)

        if show:
            plt.tight_layout()
            plt.show()

def evaluate_policy(env, policy_fn, n_episodes=1000, seed=41232):
    """
    policy_fn(obs) → action
    Returns a dict of metrics + per-episode log as DataFrame.
    """
    logs = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        cause        = "timeout"

        while True:
            action        = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated:
                cause = info["cause"]
                break
            if truncated:
                cause = "timeout"
                break

        logs.append({
            "episode":      ep,
            "total_reward": total_reward,
            "steps":        env.steps,
            "cause":        cause,
        })

    df = pd.DataFrame(logs)

    metrics = {
        "success_rate":       (df["cause"].isin(["goal","goal_slip"])).mean(),
        "death_rate":         (df["cause"].isin(["tree","slip_tree"])).mean(),
        "timeout_rate":       (df["cause"] == "timeout").mean(),
        "mean_reward":        df["total_reward"].mean(),
        "mean_steps_success": df[df["cause"].isin(["goal","goal_slip"])]["steps"].mean(),
    }

    return metrics, df