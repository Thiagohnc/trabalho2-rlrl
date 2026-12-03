"""Compact Breakout state parsed from the 210x160 RGB frame.

Features (float32):
    0  ball_x       (0..1, 0 if not visible)
    1  ball_y       (0..1)
    2  ball_dx      displacement since the previous frame (pixels / 10)
    3  ball_dy
    4  ball_visible (0/1)
    5  paddle_x     (0..1)
    6.. 6+108       brick bits, 6 rows x 18 columns (1 = brick present)
"""

from __future__ import annotations

import numpy as np

# Layout of the ALE Breakout frame (rows, cols in pixels).
BRICK_TOP, BRICK_H, BRICK_ROWS = 57, 6, 6
BRICK_LEFT, BRICK_W, BRICK_COLS = 8, 8, 18
PLAY_TOP, PLAY_BOTTOM = 32, 189  # rows where the ball can be (between top wall and paddle)
PADDLE_TOP, PADDLE_BOTTOM = 189, 193
WALL_LEFT, WALL_RIGHT = 8, 152
BALL_COLOR = np.array([200, 72, 72], dtype=np.uint8)  # ball and paddle share the red brick color

N_FEATURES = 6 + BRICK_ROWS * BRICK_COLS


def brick_bits(frame: np.ndarray) -> np.ndarray:
    """(6, 18) bool: brick present if most of its 8x6 cell is non-black."""
    area = frame[BRICK_TOP : BRICK_TOP + BRICK_ROWS * BRICK_H, BRICK_LEFT : BRICK_LEFT + BRICK_COLS * BRICK_W]
    filled = area.any(axis=2).reshape(BRICK_ROWS, BRICK_H, BRICK_COLS, BRICK_W)
    return filled.mean(axis=(1, 3)) > 0.75


def paddle_x(frame: np.ndarray) -> float | None:
    band = frame[PADDLE_TOP:PADDLE_BOTTOM, WALL_LEFT:WALL_RIGHT]
    cols = np.nonzero((band == BALL_COLOR).all(axis=2).any(axis=0))[0]
    return None if cols.size == 0 else WALL_LEFT + cols.mean()


def ball_position(frame: np.ndarray, bricks: np.ndarray | None = None) -> tuple[float, float] | None:
    """Center of the ball pixels, ignoring pixels that belong to intact bricks."""
    if bricks is None:
        bricks = brick_bits(frame)
    mask = (frame[PLAY_TOP:PLAY_BOTTOM, WALL_LEFT:WALL_RIGHT] == BALL_COLOR).all(axis=2)
    brick_mask = np.zeros_like(mask)
    cells = np.repeat(np.repeat(bricks, BRICK_H, axis=0), BRICK_W, axis=1)
    r0 = BRICK_TOP - PLAY_TOP
    brick_mask[r0 : r0 + cells.shape[0], : cells.shape[1]] = cells
    rows, cols = np.nonzero(mask & ~brick_mask)
    if rows.size == 0:
        return None
    return WALL_LEFT + cols.mean(), PLAY_TOP + rows.mean()


class CompactParser:
    """Stateful frame -> feature vector (keeps the previous ball position for the velocity)."""

    def __init__(self):
        self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        bricks = brick_bits(frame)
        ball = ball_position(frame, bricks)
        px = paddle_x(frame)
        f = np.zeros(N_FEATURES, dtype=np.float32)
        if ball is not None:
            f[0], f[1], f[4] = ball[0] / 160, ball[1] / 210, 1.0
            if self.prev is not None:
                f[2], f[3] = (ball[0] - self.prev[0]) / 10, (ball[1] - self.prev[1]) / 10
        self.prev = ball
        f[5] = 0.5 if px is None else px / 160
        f[6:] = bricks.ravel()
        return f
