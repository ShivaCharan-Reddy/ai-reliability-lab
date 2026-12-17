# Can a latency alarm distinguish healthy traffic bursts from slow degradation?

In 500 paired simulations, adjusting for load eliminated false alarms under a linear latency model. When healthy latency curved upward at high load, the same adjustment still raised false alarms in 41% of runs. **The shape of the load response matters.** These are synthetic measurements, not GPU benchmarks.

![False alarms by workload](alarms.svg)

| Rule | Healthy burst alarms | Nonlinear healthy burst alarms | Drift missed by 120 min | Detection minute among hits |
|---|---:|---:|---:|---:|
| Fixed threshold | 326/500 | 386/500 | 499/500 | 116 (one hit) |
| Load adjusted | 0/500 | 205/500 | 0/500 | Median 54, middle 50% 47-60 |

## Design

Prediction: subtracting the expected load effect reduces the fraction of healthy runs with any alert without increasing missed drift. A single alert on a healthy trace is a false positive. Drift begins at minute one on a separate trace. A blank CSV event means no alarm in 120 minutes. Delay among hits alone is misleading when nearly all trials miss.

Each seed (0-499) generates 2,000 independent healthy calibration samples. The load proxy is uniform from 10 to 35 for 90% of samples and 10 to 65 otherwise. Latency in ms is 80 + 2 times load plus Gaussian noise (SD 8 ms). Each rule uses its own empirical 99th percentile and requires three consecutive minutes above it. The adjusted rule subtracts fitted linear slope times load. The intercept cancels because the cutoff uses the same transformation.

Test traces share the same baseline loads (10-35) and noise within each seed. A healthy burst adds 25-52 load units for minutes 41-55. The nonlinear stress test adds 0.025 times squared excess load above 40 in ms. The drift trace has no burst and adds 0.35 ms per minute. The fixed rule's calibration includes high loads, so it can miss substantial drift at ordinary loads.

## Reproduce

In the VS Code terminal, from this directory, run:

    python study.py

Python 3.12.10, Windows x86-64 CPU, standard library only, about two seconds. The script checks alarm persistence, equality at the threshold, determinism and seed coverage. It regenerates [trial data](trials.csv) and the plot. Output fields are method, healthy alerts, nonlinear alerts, misses, median hit minute and lower and upper quartiles. Synthetic data generated entirely by this script, released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

## Interpretation and next test

This is an illustrative comparison of established techniques. The generator favors linear adjustment. Independent noise, known load and a single drift rate simplify production traffic. Equal calibration percentiles do not ensure matched run-level false alarm rates. A healthy high-load alert here can still indicate a real user latency problem. Retain separate service-level alarms.

[vLLM metrics](https://docs.vllm.ai/en/latest/usage/metrics/) expose request load and latency. [vLLM tuning guidance](https://docs.vllm.ai/en/v0.8.3/performance/optimization.html) explains how preemption affects latency. Next, replay real traces with varying prompt lengths and compare against a nonlinear baseline at a matched false alarm budget.
