import numpy as np


def initial(n):
    positions = [(-1, k) for k in range(n // 2)] + [(k, -1) for k in range(n // 2)]
    if n % 2:
        positions.append((-1, -1))
    return np.array(positions, dtype=np.float64)


def layouts(n, cases):
    m = n // 2
    targets = [(0, k) for k in range(1, m//2+1)] + [(k, 0) for k in range(1, m//2+1)]
    if m % 2:
        targets.append((1, 1))
    starts, positions = [], []
    for case in cases:
        rng = np.random.default_rng([n, case])
        starts.append(initial(n) + rng.uniform(-.15, .15, (n, 2)))
        first = np.asarray(targets) + rng.uniform(-.15, .15, (m, 2))
        positions.append(first)
    return np.stack(starts), np.repeat(np.stack(positions)[:, None], 31, axis=1)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def advance_reactive_targets(targets, boats, speed=1.):
    count = targets.shape[1]
    attraction = (targets.sum(axis=1, keepdims=True) - count * targets) / max(1, count - 1)
    delta = targets[:, :, None] - boats[:, None]
    distance = norm(delta)[..., None]
    repulsion = (delta / np.where(distance > 1e-6, distance**3, np.inf)).sum(axis=2)
    force = (attraction / np.where(norm(attraction) > 1e-6, norm(attraction), np.inf)[..., None]
             + 3 * repulsion / np.where(norm(repulsion) > 1e-6, norm(repulsion), np.inf)[..., None])
    return targets + (.1 * speed) * force / (norm(force)[..., None] + 1e-6)


def geometry(boats, ref, radii, active):
    count, n, _ = boats.shape
    other = np.where(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)
    near = boats[:, other] - boats[:, :, None]
    far = ref[:, None] - boats[:, :, None]
    pos = np.concatenate((near, far), axis=2)
    present = np.concatenate((active[:, other], np.ones((count, n, ref.shape[1]), bool)), axis=2)
    mask = (norm(pos) < radii[None, :, None]) & present & active[:, :, None]
    return pos, mask


def observe(relative, mask, previous):
    count, n, slots, _ = relative.shape
    z = np.zeros((count, n, slots, 4), dtype=np.float32)
    z[..., :2] = np.where(mask[..., None], relative, 0)
    z[:, :, n-1:, 2] = mask[:, :, n-1:]
    z[..., 3] = mask
    return np.concatenate((z.reshape(count, n, -1), previous.astype(np.float32)), axis=-1)


def mean_visible(x, mask):
    return np.where(mask, x, 0).sum(axis=-1) / np.maximum(1, mask.sum(axis=-1))


def score(relative, mask, action, previous, radii, flat=True):
    n = action.shape[1]
    neighbors, targets = relative[:, :, :n-1], relative[:, :, n-1:]
    spacing = norm(neighbors)
    direction = neighbors / np.where(spacing > 0, spacing, 1)[..., None]
    desired = neighbors - .2 * radii[None, :, None, None] * direction

    def shape(x):
        if flat:
            r2 = (x * x).sum(axis=-1)
            return -r2 ** 2 / np.sqrt(1 + r2 ** 3)
        return -norm(x)

    smooth = shape(action - previous) - shape(previous)
    near_mask, far_mask = mask[:, :, :n-1], mask[:, :, n-1:]
    near = shape(action[:, :, None] - desired)
    far = shape(action[:, :, None] - targets)
    formation = mean_visible(near - shape(desired), near_mask)
    shaped = .1 * smooth + .8 * mean_visible(far - shape(targets), far_mask) + .1 * formation
    base = .1 * smooth + .1 * (.8 * mean_visible(far, far_mask) + .1 * mean_visible(near, near_mask))
    return shaped, base, formation


def executed(command, measured, mask, gain, active):
    centroid = np.where(mask[..., None], measured, 0).sum(axis=2)
    length = norm(centroid)[..., None]
    bias = .2 * centroid / np.where(length > 1e-12, length, 1)
    move = (1 - gain) * command + gain * bias
    return active[..., None] * move / np.maximum(1, norm(move)[..., None] / (.1 * np.sqrt(2)))
