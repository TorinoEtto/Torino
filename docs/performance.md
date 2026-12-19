# Performance check

The Linux benchmark imported a deterministic 3,000,000-point synthetic LAS, ran
six feature columns at two scales and exported them from Parquet. The input
represents a jittered surface sampled at about 1 cm. The feature set includes
neighbor count, planarity and surface variation at a radius of 0.018 m and at
k = 12. All 18 million values were present in the export and the cache was reused.

| Step | Elapsed time |
| --- | ---: |
| Import LAS | 0.35 s |
| Compute six columns | 144.21 s |
| Write cache | 1.22 s |
| Reload cache and export | 1.49 s |
| Peak process RSS | 1,091 MiB |

Peak RSS includes creation of the fixture, reading and computation, writing the
cache, loading the export and validating its shape and metadata. The
measurement used Linux x86-64 on an AMD EPYC cloud host with a four-core CPU
quota and Python 3.12. This workload used less than the 16 GB target.
Runtime depends on data density, available CPU, output column count and
selected descriptors. Quadric fits, very large radii and 3D desktop rendering
are outside this timing measurement.

Reproduce the check from an installed source checkout.

```sh
python scripts/benchmark.py --points 3000000 --output benchmark.json
```

The benchmark writes its synthetic point cloud and Parquet outputs into a
temporary directory. The exact settings and timings from the reference run
are in [benchmark-linux.json](benchmark-linux.json). This performance check is
separate from reproduction of the historical Gravina experiment.

## Optional radius engine on scene 11

Both paths processed 39,328 points, four radii (0.02, 0.03, 0.04 and 0.06 m)
and 15 columns on the same Linux machine. The mixed run also used kNN 32.
Timings below cover computation in memory.

| Calculation | Torino | jakteristics where supported |
| --- | ---: | ---: |
| 14 radius covariance or normal descriptors | 6.34 s | 1.80 s |
| 15 columns, four radii and kNN 32 | 7.40 s | 5.54 s |

The mixed workload retains the Torino backend for kNN and neighbor counts.
These are measurements for scene 11, with the largest benefit in the
radius-only workload. See the [engine definitions](engines.md),
[full numerical comparison](engine-comparison-scene11.csv) and
[machine-readable timings](engine-timings-scene11.json).
