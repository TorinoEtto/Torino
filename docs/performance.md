# Performance check

The Linux benchmark imported a deterministic 3,000,000-point synthetic LAS, ran
six feature columns at two scales and exported them from Parquet. The input
represents a jittered surface sampled at about 1 cm. The feature set includes
neighbor count, planarity and surface variation at a radius of 0.018 m and at
k = 12. All 18 million values were present in the export and the feature store was reused.

| Step | Elapsed time |
| --- | ---: |
| Import LAS | 0.35 s |
| Compute six columns | 144.21 s |
| Write feature store | 1.22 s |
| Reload feature store and export | 1.49 s |
| Peak process RSS | 1,091 MiB |

Peak RSS includes creation of the fixture, reading and computation, writing the
feature store, loading the export and validating its shape and metadata. The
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

### TUM-FACADE supplied crops

The same eight descriptors were computed at one 0.02 m radius on the
unlabelled crop `U_crop.ply`. That radius defines this controlled timing
workload. The 1,405,714 rows were supplied as a PLY crop made from the E57
source. The labelled LAS crop contains 812,023 rows.

| Unlabelled crop (1,405,714 points) | Revision 2, one worker | Revision 3, four workers |
| --- | ---: | ---: |
| Import | 0.106 s | 0.105 s |
| Compute | 43.246 s | 23.461 s |
| Write Parquet | 0.866 s | 0.666 s |
| Parquet size | 94,898,910 bytes | 61,043,773 bytes |

On the labelled crop, the revision 3 computation took 9.851 s and generated a
38,253,335-byte feature store for the same eight descriptors at 0.02 m.
The full ArCH chapel text and original TUM-FACADE E57 exceeded the executor
file transfer limit. Their timings and the original E57 import remain to
be measured. The automated test validates the signature mismatch using an
E57 file with a `.las` extension.

### Reproduce a measurement

From the checkout, run the benchmark on an imported point cloud format.
For an ArCH source, first produce the PLY with the documented `convert-text`
command. Use the same input and radii on the same machine for both measurements.

```sh
python scripts/benchmark_scene.py chapel10.ply arch-after.parquet --radius 0.05 --radius 0.10 --radius 0.20
```

To record the baseline, run the same script with the interpreter from an
environment in which revision 2 is installed. Add `--module torino_features`
and choose a different output path. To profile a run, prepend
`-m cProfile -o profile.pstats` to the script arguments immediately after
`python`. Compare wall times measured outside the profiler.
