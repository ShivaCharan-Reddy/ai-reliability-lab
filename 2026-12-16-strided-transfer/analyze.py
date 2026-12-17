"""Regenerate the table and figure from one complete set of paired trials."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
reverse = '--reverse' in sys.argv
with (root / ('reverse.csv' if reverse else 'timings.csv')).open() as f:
    data = list(csv.DictReader(f))
assert len(data) == 600
rng = np.random.default_rng(1216)
gaps = [0, 4, 16, 64, 256]
fig, ax = plt.subplots(figsize=(8, 4.6), layout='constrained')
x = np.arange(len(gaps))
times = {}
for name, label, color in [('rows','64 copies','#235581'), ('2d','One 2D copy','#008674'),
                            ('span','Full span (fails for gaps > 0)','#b44928')]:
    medians = []
    for gap in gaps:
        rows = sorted([r for r in data if int(r['gap_kib']) == gap and r['method'] == name],
                      key=lambda r: int(r['round']))
        assert [int(r['round']) for r in rows] == list(range(40))
        assert all(int(r['eligible']) == (name != 'span' or gap == 0) for r in rows)
        t = np.array([float(r['us']) for r in rows])
        assert np.all(t > 0)
        times[gap, name] = t
        medians.append(np.median(t))
    ax.plot(x, medians, marker='o', color=color, label=label,
            linestyle='--' if name == 'span' else '-')
ax.set(xticks=x, xticklabels=gaps, xlabel='Gap between 16 KiB rows (KiB)',
       ylabel='Median elapsed time (microseconds, log scale)', yscale='log')
ax.set_title('Moving 1 MiB from GPU to host on an RTX 4050 Laptop GPU', loc='left')
ax.legend(frameon=False)
ax.grid(axis='y', alpha=.25)
fig.savefig(root / ('reverse.png' if reverse else 'transfer.png'), dpi=155)
with (root / ('reverse_summary.csv' if reverse else 'summary.csv')).open('w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['gap_kib','rows_med','rows_p95','2d_med','2d_p95','span_med','span_p95',
                  'paired_reduction_pct','low','high'])
    for gap in gaps:
        diff = 100 * (1 - times[gap,'2d'] / times[gap,'rows'])
        boot = np.median(rng.choice(diff, (10000, 40)), axis=1)
        stats = [q for name in ('rows','2d','span')
                 for q in np.percentile(times[gap,name], [50,95])]
        out.writerow([gap, *[round(float(v), 2) for v in
                             [*stats, np.median(diff), *np.percentile(boot, [2.5,97.5])]]])

