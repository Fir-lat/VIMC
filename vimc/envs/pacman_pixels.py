"""CPU array implementation of the pinned PacMan viewer's pixel construction."""

import types

import numpy as np


def create_grid_image(state):
    grid = np.asarray(state.grid)
    walls = (1 - grid).astype(np.float32)
    rgb = np.zeros((*grid.shape, 3), dtype=np.float32)
    rgb[:, :, 2] = walls * np.float32(0.6)
    power = np.asarray(state.power_up_locations)
    ghosts = np.asarray(state.ghost_locations)
    pellets = np.asarray(state.pellet_locations)
    player_x = int(state.player_locations.x)
    player_y = int(state.player_locations.y)
    scared = int(state.frightened_state_time) > 0
    colours = np.asarray([(1, 0, 0), (1, 0.7, 1), (0, 1, 1), (1, 0.5, 0)], np.float32)
    pellet_colour = np.asarray((1, 0.8, 0.6), np.float32)
    for x, y in power:
        rgb[y, x] = pellet_colour
    rgb[player_x, player_y] = (1, 1, 0)
    for i, (y, x) in enumerate(ghosts):
        rgb[x, y] = (0, 0, 1) if scared else colours[i]
    rgb[0, 0] = (0, 0, 0.6)
    rgb = np.repeat(np.repeat(rgb, 3, axis=0), 3, axis=1)
    # The pinned viewer draws every pellet entry, including the zero sentinel.
    rgb[pellets[:, 1] * 3 + 1, pellets[:, 0] * 3 + 1] = pellet_colour
    for i, (y, x) in enumerate(ghosts):
        c, r = int(x) * 3 + 1, int(y) * 3 + 1
        rgb[c, r] = (0, 0, 1) if scared else colours[i]
        rgb[c - 1, r - 1] = (0, 0, 0)
        rgb[c - 1, r + 1] = (0, 0, 0)
        rgb[c, r + 1] = (1, 0.6, 0.2) if scared else (1, 1, 1)
        rgb[c, r - 1] = (1, 0.6, 0.2) if scared else (1, 1, 1)
    for x, y in power:
        rgb[y * 3 + 2, x * 3 + 1, 0] = 1
        rgb[y * 3 + 1, x * 3 + 1, 1] = 0.8
        rgb[y * 3 + 1, x * 3 + 1, 2] = 0.6
    rgb[player_x * 3 + 1, player_y * 3 + 1] = (1, 1, 0)
    return rgb


def _add_grid_image(viewer, state, ax):
    ax.set_axis_off()
    return ax.imshow(create_grid_image(state))


def install(viewer):
    from jumanji.environments.routing.pac_man.viewer import PacManViewer

    if type(viewer) is not PacManViewer:
        raise ValueError("Fast pixels require the pinned native PacManViewer")
    viewer._add_grid_image = types.MethodType(_add_grid_image, viewer)
