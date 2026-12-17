"""Paired synthetic latency experiment. Python 3.12, standard library only."""
import csv
import random
from statistics import mean, median, linear_regression
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def alarm(scores, limit):
    streak = 0
    for minute, score in enumerate(scores, 1):
        streak = streak + 1 if score > limit else 0
        if streak == 3:
            return minute
    return None


def trial(seed):
    rng = random.Random(seed)
    # Independent healthy calibration sample, including some elevated loads.
    x = [rng.uniform(10, 65 if rng.random() < .1 else 35) for _ in range(2000)]
    y = [80 + 2 * load + rng.gauss(0, 8) for load in x]
    slope, intercept = linear_regression(x, y)
    noise = [rng.gauss(0, 8) for _ in range(120)]
    base = [rng.uniform(10, 35) for _ in noise]
    burst = rng.uniform(25, 52)
    for mode, weight in [('fixed', 0), ('adjusted', slope)]:
        cutoff = sorted(v - weight * u for u, v in zip(x, y))[1979]
        def detect(kind):
            values = []
            for t, load in enumerate(base, 1):
                if kind != 'drift' and 41 <= t <= 55:
                    load += burst
                penalty = .35 * t if kind == 'drift' else 0
                if kind == 'nonlinear':
                    penalty = .025 * max(0, load - 40) ** 2
                latency = 80 + 2 * load + noise[t-1] + penalty
                values.append(latency - weight * load)
            return alarm(values, cutoff)
        yield [seed, mode, round(cutoff, 4), detect('healthy'),
               detect('nonlinear'), detect('drift')]


def summarize():
    with (ROOT / 'trials.csv').open() as f:
        rows = list(csv.DictReader(f))
    result = []
    for method in ('fixed', 'adjusted'):
        group = [r for r in rows if r['method'] == method]
        assert {int(r['seed']) for r in group} == set(range(500)) and len(group) == 500
        delays = sorted(int(r['drift_min']) for r in group if r['drift_min'])
        counts = [sum(bool(r[key]) for r in group) for key in ('burst_min','nonlinear_min')]
        result.append([method, *counts, 500-len(delays), median(delays),
                       delays[len(delays)//4], delays[3*len(delays)//4]])
    return result


def plot(stats):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="320">',
             '<rect width="100%" height="100%" fill="#f6f8fa"/>',
             '<g font-family="sans-serif" fill="#172b43">',
             '<text x="24" y="32" font-size="20">Healthy runs with an alarm | 500 simulations per rule</text>']
    for i, label in enumerate(('Linear response', 'Nonlinear response under high load')):
        y = 67 + 124*i
        parts.append(f'<text x="24" y="{y}" font-weight="bold">{label}</text>')
        for j, row in enumerate(stats):
            pos = y + 30 + 36*j
            n = row[1+i]
            color = ['#395981', '#087970'][j]
            parts.append(f'<text x="24" y="{pos}">{row[0]}</text><rect x="130" y="{pos-17}" width="{n}" height="20" fill="{color}"/><text x="{142+n}" y="{pos}">{n/5:.1f}%</text>')
    (ROOT / 'alarms.svg').write_text(''.join(parts) + '</g></svg>', encoding='utf8')


if __name__ == '__main__':
    assert alarm([1, 2, 2, 1, 2, 2, 2], 1) == 7
    assert alarm([2, 2, 1], 1) is None
    assert list(trial(7)) == list(trial(7))
    with (ROOT / 'trials.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','method','threshold_ms','burst_min','nonlinear_min','drift_min'])
        for seed in range(500):
            writer.writerows(trial(seed))
    stats = summarize()
    print(stats)
    plot(stats)
