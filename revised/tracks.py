import numpy as np
from reference_env import initial

def generate_tracks(n, cases):
    m = n // 2
    targets = [(0, k) for k in range(1, m//2+1)] + [(k, 0) for k in range(1, m//2+1)]
    if m % 2:
        targets.append((1, 1))
    starts, paths = [], []
    for case in cases:
        rng = np.random.default_rng([n, case])
        starts.append(initial(n) + rng.uniform(-.15, .15, (n, 2)))
        first = np.asarray(targets) + rng.uniform(-.15, .15, (m, 2))
        speed = rng.uniform(.07, .1, m)
        heading = rng.uniform(-np.pi, np.pi, m)
        turn = rng.uniform(-.065, .065, m)
        angles = heading + np.arange(30)[:, None] * turn
        move = speed[:, None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        paths.append(np.concatenate((first[None], first + np.cumsum(move, axis=0))))
    return np.stack(starts), np.stack(paths)
