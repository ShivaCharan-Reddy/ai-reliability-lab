# When can one CUDA copy replace 64 without copying the gaps?

On an RTX 4050 Laptop GPU, a pitched 2D copy cut median paired elapsed time by **59.0-74.8%** against 64 asynchronous row copies. The benefit persisted in a second sweep with the gap order reversed (59.1-70.5%). All 400 measured 2D transfers preserved every destination gap. One contiguous copy was competitive at zero gap but overwrote gap bytes on all 320 measured positive-gap cases.

![Median wall time for three copying strategies](transfer.png)

## Decision

Use a 2D copy for equal-width rows with a constant stride on each side. Pass the active width and the physical pitches separately. Use a single contiguous copy when the layout is dense. Keep an explicit per-range fallback for irregular offsets until those layouts are measured. Copying the entire span is invalid when intervening bytes must stay out of the receiving buffer.

[NVIDIA recommends batching small transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). [vLLM offloading](https://docs.vllm.ai/en/v0.27.0/features/kv_offloading_usage/) moves KV blocks between device and host. The narrow question here is how much batching helps under a gap-preservation constraint on a consumer GPU. This is a measurement of an existing [CUDA driver primitive](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html), not a new algorithm or a benchmark of vLLM.

## Measurements

Times are microseconds. Each row reports the first sweep's median elapsed times and median within-round reduction, with a 95% percentile bootstrap interval. The final column gives the reverse sweep's paired reduction.

| Gap (KiB) | 64 copies | 2D | Full span | Paired reduction (95% interval) | Reverse |
|---:|---:|---:|---:|---:|---:|
| 0 | 920.05 | 347.35 | 344.85 | 61.63% (59.90-62.53) | 66.14% |
| 4 | 856.60 | 343.65 | 422.10 | 59.02% (57.40-61.39) | 70.45% |
| 16 | 919.05 | 352.45 | 660.55 | 59.43% (57.32-62.09) | 69.41% |
| 64 | 1038.40 | 283.70 | 923.40 | 74.80% (70.61-77.05) | 65.48% |
| 256 | 747.90 | 277.90 | 2784.75 | 64.55% (58.61-69.91) | 59.06% |

At 256 KiB spacing the span requests 16.75 MiB to move 1 MiB of useful data. At zero gap its small timing edge over 2D is insufficient to claim a reliable speed advantage. No crossover between 2D and row copies appeared in this sweep.

## Design and checks

- [Original protocol](PROTOCOL.md). Each sweep uses five warmup rounds then 40 paired rounds per gap. Shuffle the three methods within each round. The reverse sweep is a follow-up sensitivity check with a different seed.
- Use 64 rows of 16 KiB, identical source and destination strides, preallocated pinned host memory and one CUDA stream. Fill each row with a unique byte, gaps with 0xEE and the destination with zero. Compare the entire destination against the expected layout after every transfer. Only synthetic bytes from this process are used.
- Time submission through stream synchronization with a host clock. Exclude allocation, clearing and verification. The row loop includes Python and driver dispatch overhead. This measures application wall time, not raw PCIe throughput.
- Compute 100 times (1 - 2D time / row time) per round. Resample 40 paired reductions with replacement 10,000 times per condition. These intervals describe within-run variation and assume independent rounds. They omit device-to-device variation and temporal correlation. See [summary](summary.csv) and [reverse summary](reverse_summary.csv) for p95 values.
- Absolute timings shifted substantially between runs. Clock state and background activity were uncontrolled. The checks establish destination byte correctness only. They cannot establish hardware isolation, security across tenants, or inference speedups.

## Reproduce

Windows x64, NVIDIA GeForce RTX 4050 Laptop GPU, driver 610.91, Python 3.12.10. No CUDA toolkit required. From this directory, first analyze the checked-in timing files without a GPU.

    python -m pip install -r requirements.txt
    python analyze.py
    python analyze.py --reverse

To collect new timings in a separate working copy, use the following commands. They overwrite the CSVs and figures in that copy. The benchmark itself uses the Python standard library and the NVIDIA driver.

    python benchmark.py
    python benchmark.py --reverse
    python analyze.py
    python analyze.py --reverse

Seeds are 1216 and 1217 for execution order, 1216 for resampling. Raw CSVs contain local synthetic-buffer measurements only. The next comparison should move submission into native code and test a batched scatter/gather implementation under irregular spacing. This would separate Python overhead from the effect of transfer layout.
