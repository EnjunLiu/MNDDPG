"""Recreate Figures 9–18 from the generated tables and final policies."""
import os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from analysis import rows
from configuration import OUT, TAB, METHODS, SIZES, SEEDS, CASES, loc, A, GAINS, DELAYS, SIGMAS, SETTINGS

PICS = OUT / "figures"
USE_TEX = os.getenv("MNDDPG_USETEX") == "1"


def trajectory_examples():
    """Replay the final policies and select one illustrative trial per fleet size."""
    import torch
    from runner import generate_tracks, get_actor, rollout
    cfg = SETTINGS['MNDDPG']
    examples = {}
    torch.set_num_threads(1)
    for n in SIZES:
        folder = loc(n, 'MNDDPG')
        model = torch.load(folder/'actor_100.pt', map_location='cpu', weights_only=True)
        actor = get_actor({100: model}, n, 'MNDDPG', len(SEEDS), 100)
        trial = rollout(actor, n, 'MNDDPG', case_ids=CASES, tracks=generate_tracks(n, CASES),
                        reactive_targets=True, centroid_gain=cfg['centroid_gain'],
                        normalize_positions=cfg.get('normalize_positions', False),
                        history_scale=cfg.get('history_scale', 1.))
        boats, targets = trial['positions'], trial['reference_positions']
        # Keep each target distinct even when its nearest ASV changes.
        distance = np.linalg.norm(boats[:, :, :, None] - targets[:, :, None], axis=-1)
        nearest = distance.min(axis=2)
        tracking = nearest[:, 1:].mean(axis=(1, 2))
        scores = np.column_stack((trial['base'].sum((1, 2))/n,
                                  distance[:, 1:].min(axis=3).mean(axis=(1, 2)), tracking))
        with np.load(folder/'endpoint.npz') as z:
            np.testing.assert_array_equal(z['seeds'], SEEDS)
            np.testing.assert_array_equal(z['cases'], CASES)
            np.testing.assert_array_equal(z['epochs'], [100])
            if z['delay'].item() != 0 or z['xi'].item() != 0 or nearest.shape[1] != 31:
                raise ValueError(f'Unexpected evaluation conditions for {n} ASVs')
            np.testing.assert_allclose(scores, z['scores'].reshape(-1, 3), rtol=1e-7, atol=1e-6)
        # For display only, minimize the farthest target's distance to its nearest ASV at step 30.
        farthest = nearest[:, -1].max(axis=1)
        selected = int(farthest.argmin())
        s, c = divmod(selected, len(CASES))
        examples[n] = dict(boats=boats[selected].copy(), targets=targets[selected].copy(),
                           seed=SEEDS[s], case=CASES[c], final_max=farthest[selected])
        print(f'{n} ASVs: seed {SEEDS[s]}, case {CASES[c]}, '
              f'minimum final maximum distance {farthest[selected]:.6f} over {len(farthest)} trials', flush=True)
    return examples


def episode_ticks(last):
    return np.unique(np.r_[1, np.linspace(0, last, 6 if last >= 50 else 5, dtype=int)[1:]])

_PAPER_COLORS = {
    'MNDDPG': '#E29135', 'M3DDPG': '#72B063', 'MADDPG': '#719AAC',
    'MAPPO': '#4A5F7E', 'MATD3': '#B8DBB3', 'MASAC': '#94C6CD',
    'HAPPO': '#A9799E',
}
_ORANGE, _GREEN, _BLUE = '#DC7C22', '#288051', '#347CB4'
_PROFILE_PANEL = (.147, .14, .809, .828)
_ABLATION_PANEL = (.205, .18, .74, .775)


def _revision_style(ablation=False):
    """Computer Modern, boxed axes and square legends at the original print size."""
    mpl.rcdefaults()
    pad = 1.6 if ablation else 1.7
    mpl.rcParams.update({
        'text.usetex': USE_TEX, 'font.family': 'serif', 'mathtext.fontset': 'cm',
        'font.serif': ['Computer Modern Roman' if USE_TEX else 'DejaVu Serif'],
        'figure.figsize': (1.8, 1.7) if ablation else (2.25, 2.2),
        'font.size': 6.6 if ablation else 7, 'axes.labelsize': 7.5 if ablation else 7.8,
        'axes.axisbelow': True, 'axes.linewidth': .46, 'axes.labelpad': 1.3 if ablation else 1.4,
        'axes.grid': True, 'grid.color': '#D8D8D8', 'grid.linewidth': .34,
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.major.pad': pad, 'ytick.major.pad': pad,
        'xtick.major.width': .45, 'ytick.major.width': .45,
        'legend.fontsize': 6.2 if ablation else 6, 'legend.edgecolor': 'black',
        'legend.framealpha': 1, 'legend.fancybox': False,
        'legend.handlelength': 1.25 if ablation else 1.35,
        'legend.handletextpad': .35 if ablation else .4,
        'legend.labelspacing': .19 if ablation else .25,
        'legend.borderpad': .3 if ablation else .35,
        'legend.borderaxespad': .45 if ablation else .55,
        'path.simplify': False,
    })


def _save_revision(fig, stem):
    try:
        fig.savefig(PICS/('Fig_'+stem+'.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    finally:
        plt.close(fig)


def _revision_learning(n, history):
    from matplotlib.ticker import MultipleLocator
    records = [r for r in history if int(r['boats']) == n]
    episodes = np.array([int(row['episode']) for row in records])
    assert episodes.tolist() == list(range(101)) and set(_PAPER_COLORS) == set(METHODS)
    limits, detail, ticks = {
        4: ((-7.6, -1), (-2.20, -1.56), [-2.1, -1.9, -1.7]),
        6: ((-7.6, -1.85), (-2.94, -2.26), [-2.8, -2.6, -2.4]),
        8: ((-8, -2.25), (-3.55, -2.84), [-3.4, -3.2, -3.0]),
    }[n]
    fig = plt.figure()
    ax = fig.add_axes(_PROFILE_PANEL)
    ax.set(xlim=(0, 100), xticks=range(0, 101, 20), xlabel='Episode', ylabel='Base return per ASV')
    ax.yaxis.set_major_locator(MultipleLocator(1))
    for method, color in _PAPER_COLORS.items():
        mean = np.array([float(r[method]) for r in records])
        sd = np.array([float(r[method+'_sd']) for r in records])
        ax.plot(episodes, mean, label=method, color=color, linewidth=.95,
                zorder=3 if method == 'MNDDPG' else 2)
        ax.fill_between(episodes, mean-sd, mean+sd, color=color, alpha=.2, linewidth=0)
    ax.set_ylim(min(limits[0], ax.dataLim.ymin-.1), max(limits[1], ax.dataLim.ymax+.1))
    zoom = ax.inset_axes((.21, .12, .34, .39))
    zoom.set(xlim=(50, 100), xticks=[50, 75, 100])
    zoom.tick_params(labelsize=5.3, length=1.4, pad=1.1)
    for line in ax.lines:
        zoom.plot(episodes[50:], line.get_ydata()[50:], color=line.get_color(),
                  lw=.68, zorder=line.get_zorder())
    # Never clip a new baseline if the current run changes the return range.
    if detail[0] < zoom.dataLim.ymin and zoom.dataLim.ymax < detail[1]:
        zoom.set(ylim=detail, yticks=ticks)
    else:
        zoom.margins(y=.12)
        zoom.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for tick in zoom.get_xticklabels() + zoom.get_yticklabels():
        tick.set_bbox({'facecolor': 'white', 'edgecolor': 'none', 'pad': .2})
    ax.legend(loc='lower right').get_frame().set_linewidth(.46)
    _save_revision(fig, f'reward_{n}X{n//2}')


def _revision_trajectory(n, example):
    from matplotlib.collections import LineCollection
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.ticker import MultipleLocator
    tracks = example['boats'], example['targets']
    colors = (_ORANGE, _GREEN)
    fig = plt.figure()
    ax = fig.add_axes(_PROFILE_PANEL)
    low = min(-1.5, min(x.min() for x in tracks)-.15)
    high = max(3 if n == 4 else 4.15, max(x.max() for x in tracks)+.17)
    ax.set(xlim=(low, high), ylim=(low, high), aspect='equal', xlabel='$x$', ylabel='$y$')
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    for xy, color in zip(tracks, colors):
        # Superimposing the remaining paths keeps the original smooth joins.
        # The cumulative opacity of each step increases linearly from .18 to 1.
        previous = 0.
        for step, opacity in enumerate(np.linspace(.18, 1, len(xy)-1)):
            alpha = (opacity-previous)/(1-previous)
            ax.add_collection(LineCollection(xy[step:].transpose(1, 0, 2), colors=color,
                              alpha=alpha, linewidths=1.15, capstyle='round', joinstyle='round'))
            previous = opacity
    handles = [tuple(Line2D([], [], color=c, alpha=a, lw=1.15, solid_capstyle='butt')
                     for a in np.linspace(.18, 1, 12)) for c in colors]
    legend = ax.legend(handles, ['ASVs', 'Targets'], handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
                       loc='upper left', handlelength=2.2)
    legend.get_frame().set_linewidth(.46)
    _save_revision(fig, f'trajectory_{n}X{n//2}')


def _revision_ablations(items):
    """Read seed means and sample SDs from the same table as the chapter report."""
    def axes(**kwargs):
        fig = plt.figure()
        ax = fig.add_axes(_ABLATION_PANEL)
        ax.set(**kwargs)
        return fig, ax

    def curves(ax, component, variants, colors=(_ORANGE, _GREEN), markers=False, shade=True):
        low, high = ax.get_ylim()
        for (variant, label), color, marker in zip(variants, colors, ('o', 's', '^')):
            data = [r for r in items if r['component'] == component and r['variant'] == variant]
            x, mean, sd = (np.array([float(row[field]) for row in data]) for field in ('x', 'mean', 'sd'))
            assert len(x) > 1 and (np.diff(x) > 0).all() and (sd >= 0).all()
            if shade:
                ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.16, lw=0)
            ax.plot(x, mean, color=color, label=label, lw=.95, marker=marker if markers else None,
                    ms=2.3, mew=.6, mfc='white')
            margin = .025*(high-low)
            low = min(low, (mean-sd if shade else mean).min()-margin)
            high = max(high, (mean+sd if shade else mean).max()+margin)
        ax.set_ylim(low, high)

    def save(fig, ax, name, loc):
        ax.legend(loc=loc).get_frame().set_linewidth(.45)
        _save_revision(fig, 'ablation_'+name)

    fig, ax = axes(xlim=(-.004, SIGMAS[-1]+.004), ylim=(30, 104),
                   xticks=np.linspace(0, SIGMAS[-1], 5), yticks=[40, 60, 80, 100],
                   xlabel=r'Action noise SD $\sigma$', ylabel=r'Return retained (\%)' if USE_TEX else 'Return retained (%)')
    curves(ax, 'reward', [('flat', r'$h_2(x)$'), ('norm', r'$h(x)$')], markers=True, shade=False)
    save(fig, ax, 'h', 'lower left')

    mael = SETTINGS['MNDDPG']['mael_gain']
    fig, ax = axes(xlim=(1, 100), ylim=(.05, .23), xticks=[1, 20, 40, 60, 80, 100],
                   yticks=[.05, .1, .15, .2], xlabel='Episode', ylabel='Relative gradient gap')
    curves(ax, 'gradient', [('on', rf'$\alpha_{{\rm M}}={mael:g}$'), ('off', r'$\alpha_{\rm M}=0$')])
    save(fig, ax, 'mael_curve', 'lower right')

    fig, ax = axes(xlim=(-.2, DELAYS[-1]+.2), ylim=(-.2, 6.1),
                   xticks=range(0, DELAYS[-1]+1, 2), yticks=range(0, 7, 2),
                   xlabel='Observation delay (steps)', ylabel='Gain in team base return')
    ax.axhline(0, color='.3', lw=.55, ls='--')
    curves(ax, 'prediction', [(f'{g:g}', rf'$\xi={g:g}$') for g in GAINS[:0:-1]],
           (_ORANGE, _BLUE, _GREEN), markers=True)
    save(fig, ax, 'prediction', 'upper left')

    gain = SETTINGS['MNDDPG']['centroid_gain']
    early = A['early_episodes']
    fig, ax = axes(xlim=(1, early), ylim=(-5, -1.22), xticks=episode_ticks(early),
                   yticks=range(-5, -1), xlabel='Episode', ylabel='Base return per ASV')
    curves(ax, 'centroid', [('on', rf'$\lambda={gain:g}$'), ('off', r'$\lambda=0$')])
    save(fig, ax, 'convergence', 'lower right')


def manuscript_figures(examples):
    history = rows(TAB/'curves.csv')
    with mpl.rc_context():
        _revision_style()
        for n in SIZES:
            _revision_learning(n, history)
            _revision_trajectory(n, examples[n])
        _revision_style(ablation=True)
        _revision_ablations(rows(TAB/'individual.csv'))

def build():
    PICS.mkdir(exist_ok=True,parents=True)
    examples=trajectory_examples()
    manuscript_figures(examples)
