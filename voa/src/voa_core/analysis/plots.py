"""Plot helpers: belief heatmaps per step. matplotlib only; callers choose the backend."""

from __future__ import annotations

import numpy as np

from voa_core.belief import Belief, ParticleBelief


def belief_density_grid(belief: Belief, ws, bins: int, rng: np.random.Generator, n_samples: int = 4000):
    """Total belief mass of all alive objects per grid cell over the workspace. Returns (H (bins, bins), xedges, yedges).

    ParticleBelief: exact weighted histogram of the alive particles. Other beliefs: a histogram of
    `n_samples` marginal samples per alive slot, weighted by alive_prob.
    """
    xe = np.linspace(ws.x[0], ws.x[1], bins + 1)
    ye = np.linspace(ws.y[0], ws.y[1], bins + 1)
    h = np.zeros((bins, bins))
    for j in belief.alive_slots():
        if isinstance(belief, ParticleBelief):
            wa = belief.w * belief.alive[:, j]
            hj, _, _ = np.histogram2d(belief.pos[:, j, 0], belief.pos[:, j, 1], bins=[xe, ye], weights=wa)
        else:
            s = belief.marginal_samples(j, n_samples, rng)
            hj, _, _ = np.histogram2d(s[:, 0], s[:, 1], bins=[xe, ye])
            hj *= belief.alive_prob(j) / n_samples
        h += hj
    return h, xe, ye


def draw_belief(ax, belief: Belief, lab, rng, bins: int = 60, truth=None, actions=(), title: str = ""):
    """Heatmap of the belief, with true positions (optional) and the actions so far (filled = positive outcome)."""
    ws = lab.workspace
    h, xe, ye = belief_density_grid(belief, ws, bins, rng)
    ax.imshow(h.T, origin="lower", extent=(xe[0], xe[-1], ye[0], ye[-1]), cmap="viridis", aspect="equal",
              vmin=0, vmax=max(h.max(), 1e-12), interpolation="nearest")
    for mu in belief.drop_points:
        ax.plot(*mu, "x", color="white", ms=6)
    if truth is not None:
        for p in np.asarray(truth).reshape(-1, 2):
            ax.plot(*p, "o", mfc="none", mec="orange", ms=7, mew=1.5)
    for kind, x, y, positive in actions:
        marker = "s" if kind == "Sense" else "D"
        ax.plot(x, y, marker, mfc="red" if positive else "none", mec="red", ms=5)
    ax.set_xlim(ws.x)
    ax.set_ylim(ws.y)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def belief_sequence_figure(beliefs, lab, truth_per_step, actions_per_step, titles, seed: int = 0, ncols: int = 5):
    """A grid of heatmaps, one per step. beliefs[k] is the belief after k actions."""
    import matplotlib.pyplot as plt

    n = len(beliefs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 3.0 * nrows), squeeze=False)
    rng = np.random.default_rng(seed)
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.axis("off")
            continue
        draw_belief(ax, beliefs[k], lab, rng, truth=truth_per_step[k], actions=actions_per_step[k], title=titles[k])
    fig.tight_layout()
    return fig
