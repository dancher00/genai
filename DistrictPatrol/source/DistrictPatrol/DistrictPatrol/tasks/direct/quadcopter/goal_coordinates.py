# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Goal position for the quadcopter task (world frame: x, y, z)."""

# Fixed goal (x, y, z) in meters. Set to None in env config to use random goals.
GOAL_POSITION: tuple[float, float, float] = (0.0, 0.0, 10.0)
