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

## Revision 3 comparison

The workload uses eight descriptors (planarity, linearity, sphericity, surface
variation, omnivariance, anisotropy, eigenvalue sum and eigenentropy) at
0.05, 0.10 and 0.20 m. Input and output were on local storage. Timings are
one sequential run per version on the same Linux environment, with a CPU
quota of four cores. The reference is revision 2 commit `7d070cb`.
On the profiled reference run, radius queries took 16.20 s cumulatively,
covariance and eigenanalysis 7.58 s, and neighbor block sizing 2.83 s.

| Gravina scene 11 (39,328 points) | Revision 2, one worker | Revision 3, four workers |
| --- | ---: | ---: |
| Import | 0.039 s | 0.049 s |
| Compute | 27.579 s | 11.325 s |
| Write Parquet | 0.092 s | 0.068 s |
| Parquet size | 9,335,393 bytes | 5,512,766 bytes |

The measured compute time includes worker startup. Revision 3 stores the
floating-point feature columns in float32. This measurement is specific to
the workload and CPU quota above. The ArCH chapel 10 and TUM-FACADE crop
comparisons require the corresponding input files in the test environment.

Using all classified points and the same 24 descriptor columns, the maximum
absolute ROC AUC change from float32 storage was 1.18e-7 on scene 05 and
1.77e-7 on scene 11.
