"""Redraw the two statistical figures (optional TeX labels) and Table 3 from frozen, unrounded summary values."""
import json
import os
import shutil
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator

base = Path(__file__).resolve().parent
d = json.loads((base / 'values.json').read_text(encoding='utf8'))
out = base.parent / '_results' / 'figures'
out.mkdir(parents=True, exist_ok=True)

use_tex = os.environ.get('USE_TEX') == '1'
if use_tex and not shutil.which('latex'):
    raise RuntimeError('USE_TEX=1 requires a LaTeX installation.')
ink = '#142B3D'
mute = '#445E6F'
light = '#D1DBDF'
blue = '#126498'
green = '#00796E'
orange = '#C35521'
gold = '#E6A137'
purple = '#775198'

rc = {
    'font.size': 7,
    'text.color': ink,
    'axes.labelcolor': ink,
    'xtick.color': ink,
    'ytick.color': ink,
    'axes.edgecolor': mute,
    'axes.linewidth': .6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'xtick.labelsize': 6.7,
    'ytick.labelsize': 6.7,
    'axes.labelsize': 7,
    'xtick.major.size': 2.2,
    'ytick.major.size': 2.2,
    'xtick.major.pad': 2,
    'ytick.major.pad': 2,
    'xtick.major.width': .55,
    'ytick.major.width': .55,
    'pdf.compression': 8,
    'axes.unicode_minus': False,
}
if use_tex:
    rc.update({
        'text.usetex': True,
        'font.family': 'sans-serif',
        'text.latex.preamble': r'\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{amsmath}',
    })
else:
    families = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ['DejaVu Sans'] if f in families)
    rc.update({'font.family': face, 'mathtext.fontset': 'stixsans', 'pdf.fonttype': 42, 'ps.fonttype': 42})
mpl.rcParams.update(rc)


def tex_esc(s: str) -> str:
    if not use_tex:
        return s
    return s.replace('%', r'\%').replace('&', r'\&').replace('_', r'\_')


def export(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bad = []
    for obj in fig.findobj(mpl.text.Text):
        if not obj.get_visible() or not obj.get_text():
            continue
        e = obj.get_window_extent(renderer)
        if e.width > 0 and (e.x0 < -.25 or e.y0 < -.25 or e.x1 > fig.bbox.width + .25 or e.y1 > fig.bbox.height + .25):
            bad.append(obj.get_text())
    assert not bad, bad
    fig.savefig(out / (stem + '.pdf'), metadata={'CreationDate': None, 'ModDate': None, 'Creator': 'Matplotlib', 'Author': None})
    fig.savefig(out / (stem + '.png'), dpi=320)
    plt.close(fig)
    print(stem, f'all labels inside page (usetex={use_tex})')


def title(f, x, t):
    f.text(x, .978, r'\textbf{' + tex_esc(t) + '}' if use_tex else t, ha='left', va='top', size=8.15, weight='bold')


def grid(a):
    a.set_axisbelow(True)
    a.grid(axis='y', color=light, lw=.50)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0, pad=3)


fig = plt.figure(figsize=(6.75, 2.59), dpi=160)
title(fig, .003, 'a   Extra hits per ten genes')
title(fig, .397, 'b   Order weight')
title(fig, .649, 'c   Precision on Tahoe')
a = fig.add_axes([.153, .19, .165, .655])
b = fig.add_axes([.402, .19, .108, .655])
c = fig.add_axes([.657, .19, .333, .56])
for ax in [a, b]:
    ax.set_ylim(9.62, -.62)
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis='x', length=2.1)
a.set_xlim(-.12, 2.00)
b.set_xlim(0, .80)
b.patch.set_visible(False)
a.set_xticks([0, 1, 2])
b.set_xticks([0, .4, .8], ['0', '0.4', '0.8'])
a.axvline(0, color=mute, lw=.6, ls=(0, (2, 2)))
a.text(-.908, 1.054, r'\textbf{Study}' if use_tex else 'Study', transform=a.transAxes, weight='bold', size=6.6, color=mute)
a.text(-.104, 1.054, r'\textbf{Pool}' if use_tex else 'Pool', transform=a.transAxes, weight='bold', size=6.6, color=mute, ha='right')
a.text(.48, 1.054, r'P@10 $-$ Brier' if use_tex else 'P@10 − Brier', transform=a.transAxes, ha='center', size=6.6, color=mute)
b.text(.75, 1.054, r'Share at $k\,\leq\,10$ (\%)' if use_tex else 'Share at $k\\,\\leq\\,10$ (%)', transform=b.transAxes, ha='center', size=6.7, color=mute)
for y in (3.5, 6.5):
    a.plot([-.908, 2.58], [y, y], transform=a.get_yaxis_transform(), lw=.50, color=light, clip_on=False)
for i, (study, pool, v, ci, w) in enumerate(d['points']):
    col = {'Tahoe': mute, 'Norman19': blue, 'Sci-Plex3': green}[study]
    if i in [0, 4, 7]:
        a.text(-.908, i, r'\textbf{' + tex_esc(study) + '}' if use_tex else study, ha='left', va='center', size=6.8, weight='bold', color=col, transform=a.get_yaxis_transform())
    a.text(-.104, i, tex_esc(pool), ha='right', va='center', transform=a.get_yaxis_transform())
    if ci and ci[1] > ci[0]:
        a.errorbar(v, i, xerr=[[v - ci[0]], [ci[1] - v]], capsize=2, capthick=.86, lw=1.25, color=col, zorder=2)
    a.plot(v, i, marker='o' if ci else 's', ms=4.45, mec='white', mew=.50, mfc=col, zorder=3)
    a.text(1.345, i, format(v, '.3f'), ha='right', va='center', transform=a.get_yaxis_transform(), size=6.9)
    if w is not None:
        b.barh(i, w, height=.54, color=col)
    w_lbl = (format(w, '.2f') + (r'\%' if use_tex else '%')) if w is not None else ('--' if use_tex else '–')
    b.text(1.605, i, w_lbl, ha='right', va='center', transform=b.get_yaxis_transform(), size=6.9)
a.set_xlabel('Difference in hits', labelpad=2)
b.set_xlabel(r'Weight (\%)' if use_tex else 'Weight (%)', labelpad=2)
grid(c)
c.set_xscale('log')
c.set_ylim(31, 75)
c.set_xlim(.9, 5250)
c.set_yticks([35, 45, 55, 65, 75], [str(x) + (r'\%' if use_tex else '%') for x in [35, 45, 55, 65, 75]])
c.axvline(10, ls=(0, (2, 2)), lw=.7, color=mute)
for key, color, ls, mk, name in [
    ('N', blue, '-', 'o', 'Attention'),
    ('O', green, '-', 's', 'Operator / Row BS'),
    ('B', orange, (0, (4, 1.5)), '^', 'Direct MLP'),
    ('M', purple, (0, (1, 1.45)), 'v', 'Effect MLP'),
    ('I', '#828B90', '-', None, 'Count only'),
]:
    c.plot([z['k'] for z in d['sweep']], [100 * z[key] for z in d['sweep']], color=color, ls=ls, marker=mk, label=name, lw=1.25 if key != 'I' else .8, ms=3, mew=0)
c.set_xticks([1, 10, 100, 1000, 4000], ['1', '10', '100', '1k', '4k'])
c.xaxis.set_minor_locator(FixedLocator([]))
c.set_xlabel(r'Genes per list, $k$ (log scale)', labelpad=2)
handles, labels = c.get_legend_handles_labels()
c.legend(
    [handles[i] for i in [0, 2, 1, 3, 4]],
    [labels[i] for i in [0, 2, 1, 3, 4]],
    loc='lower right',
    bbox_to_anchor=(1.015, 1.05),
    ncol=2,
    fontsize=6.35,
    handlelength=1.55,
    handletextpad=.38,
    columnspacing=1.12,
    labelspacing=.20,
    borderpad=0,
    borderaxespad=0,
)
fig.text(.003, .023, tex_esc('Squares show repeated cross-validation means. Circles show split estimates with 95% intervals.'), size=6.6, color=mute)
export(fig, 'fig1_hero')


fig = plt.figure(figsize=(6.75, 2.24), dpi=160)
title(fig, .006, 'a   Sources of the Brier score difference')
title(fig, .515, 'b   Brier score after calibration')
a = fig.add_axes([.064, .194, .408, .558])
b = fig.add_axes([.582, .194, .409, .558])
grid(a)
grid(b)
x = np.arange(len(d['components']))
w = .245
short = {'Norman19': 'Norman', 'Sci-Plex3': 'Sci-Plex', 'Tahoe': 'Tahoe'}
for j, (name, col) in enumerate([('Rate', orange), ('Spread', gold), ('Order', blue)]):
    a.bar(x + (j - 1) * w, [1000 * z[j + 2] for z in d['components']], width=w - .016, color=col, label=name)
a.scatter(x, [1000 * z[5] for z in d['components']], marker='D', c=ink, s=17, edgecolors='white', linewidths=.50, label='Total', zorder=5)
a.set_xticks(x, [short[z[0]] + '\n' + z[1] for z in d['components']])
a.set_ylim(-7, 64)
a.set_yticks([0, 20, 40, 60])
a.axhline(0, color=mute, lw=.64)
a.set_ylabel(r'Brier difference ($\times 10^{-3}$)', labelpad=1)
a.set_xlim(-.55, len(x) - .45)
x = np.arange(len(d['calibrated']))
for j, (name, col) in enumerate([('Original', '#AFBEC9'), ('Platt-2', '#4BA59B'), (r'With $\log n$', blue)]):
    b.bar(x + (j - 1) * w, [z[j + 2] for z in d['calibrated']], width=w - .012, color=col, label=name)
b.hlines([z[5] for z in d['calibrated']], x - .397, x + .397, color=orange, lw=1.75, label='Brier choice', zorder=4)
b.set_xticks(x, [short[z[0]] + '\n' + z[1] for z in d['calibrated']], fontsize=6.2)
b.set_ylim(0, .368)
b.set_yticks([0, .1, .2, .3], ['0', '0.1', '0.2', '0.3'])
b.set_xlim(-.55, len(x) - .45)
b.set_ylabel('Held-out Brier score', labelpad=1.8)
for ax in a, b:
    ax.tick_params(axis='x', length=0, pad=4.2)
    ax.legend(
        loc='lower center',
        bbox_to_anchor=(.5, 1.108),
        ncol=4,
        fontsize=6.5 if ax == a else 6.3,
        columnspacing=.94 if ax == a else .79,
        handlelength=1.25,
        handletextpad=.38,
        borderaxespad=0,
        borderpad=0,
    )
export(fig, 'fig2_external')

names = dict(
    O='Operator', H='O25', N='Attention', R='Row BS', B='Direct MLP',
    KernelRet='Kernel-Ret', PosWtMLP='PosWt-MLP', BCEMLP='BCE-MLP', RidgeGlobal='Ridge-Global',
)
def num(z, places=3):
    return '$' + format(z, f'.{places}f') + '$'
def ci(bounds, scale=1, prec=2):
    if bounds is None:
        return '--'
    return f'$[{bounds[0]*scale:.{prec}f},{bounds[1]*scale:.{prec}f}]$'
lines = [
    r'\begingroup\scriptsize',
    r'\setlength{\tabcolsep}{1pt}\renewcommand{\arraystretch}{1.10}',
    r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllllrrrrr@{}}',
    r'\toprule',
    r'& & \multicolumn{3}{c}{Model selected on $\sel$} & \multicolumn{3}{c}{Hits gained per ten genes} & AP & $\Delta B_{\eval}\times 10^3$ \\',
    r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
    r'Study & Pool & Brier & AP & P@10 & Gain & 95\% CI & Adjusted CI & gain & Estimate [95\% CI] \\',
]
for i, (study, pool, mb, ma, mk, z, interval, adj, ap, db, dbci) in enumerate(d['external']):
    if i % 5 == 0:
        lines.append(r'\midrule')
    if i % 5 == 3:
        lines.append(r'\addlinespace[2pt]')
    lines.append(' & '.join([study if i % 5 == 0 else '', pool, names[mb], names[ma], names[mk], num(z), ci(interval), ci(adj), num(ap), num(1000 * db, 2) + ' ' + ci(dbci, 1000, 1)]) + r' \\')
lines += [r'\midrule', r'\multicolumn{5}{l}{\emph{Transfer of fixed Tahoe pairs to each complete study}} & \multicolumn{5}{r}{} \\']
for study, pair, z, interval, db, dbci in d['transfer']:
    label = 'Attention $-$ Row BS' if pair == 'Attention_vs_RowBS' else 'Direct MLP $-$ Operator'
    lines.append(' & '.join([study, r'\multicolumn{4}{l}{' + label + '}', num(z), ci(interval), '--', '--', num(1000 * db, 2) + ' ' + ci(dbci, 1000, 1)]) + r' \\')
lines.extend([r'\bottomrule', r'\end{tabular*}', r'\endgroup'])
(base.parent / '_results' / 'tables').mkdir(parents=True, exist_ok=True)
(base.parent / '_results' / 'tables' / 'tab3_external.tex').write_text('\n'.join(lines) + '\n', encoding='utf8', newline='\n')
