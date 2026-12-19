# CloudCompare comparison on San Francesco scene 11

**Validation outcome: passed for milestone 2.** The project team confirmed
that CloudCompare used a larger source cloud than the supplied LAS. The
acceptance decision uses the interior comparison to assess feature agreement
where the search sphere fits inside the LAS bounds and retains the full
comparison to document differences in neighborhood support.

The reference comparison covers 17 exported CloudCompare columns at each of
0.02, 0.03, 0.04, 0.05 and 0.06 m. CompuTO Features computed the same spherical features on
all 39,328 points in the supplied LAS before selecting the 12,000 reference rows.
The [full metrics](cloudcompare-scene11.csv) give Pearson r, mean absolute error,
signed bias (CompuTO Features minus CloudCompare), 95th-percentile absolute error, exact
agreement and valid counts for every comparison.

## Point matching

The LAS stores coordinates on a 0.1 mm grid. The reference XYZ values were
matched within half a grid step per axis, allowing CSV rounding and floating
point error. The largest Euclidean match distance was 0.08462 mm. All 12,000
references matched distinct LAS locations and their classifications agreed.
One location contains two LAS points with exactly the same quantized XYZ and
class. The comparison checked that every selected feature value agreed for both
points before using the lower point ID. The original source point ID at that
location remains unresolved.

## Numerical results

Pearson r ranges from **0.8886 to 0.9992** over all matched points. Twenty-five
comparisons fall below the historical 0.93 figure in the brief. Restricting the
diagnostic to locations whose search spheres fit inside the LAS axis-aligned
bounding box gives **0.9719 to 0.99997** across all 85 comparisons. The full
and interior metrics are both reported. This interior criterion is geometric
and does not establish that the LAS is complete elsewhere in the scene.

Examples at 0.06 m:

| Feature | Full r | Interior r | Full MAE | Interior MAE | Full bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA1 | 0.8886 | 0.9988 | 0.005178 | 0.000658 | +0.004230 |
| Planarity | 0.8964 | 0.9986 | 0.015076 | 0.002361 | −0.012167 |
| Sphericity | 0.9650 | 0.99996 | 0.000110 | 0.000020 | +0.000035 |
| Verticality | 0.9898 | 0.99997 | 0.000687 | 0.000146 | −0.000117 |
| Roughness (m) | 0.9984 | 0.9999 | 0.0000354 | 0.0000243 | −0.0000005 |
| Neighbor count | 0.9476 | 0.9998 | 2.255 | 0.244 | −2.033 |

The reference neighbor count exceeds the number available in the LAS even
after expanding the query radius by 0.175 mm to allow for coordinate
quantization and CSV rounding. This occurs at 126, 207, 297, 378 and 468
reference points as the radius increases. All are near a LAS bounding-box
face. The confirmed difference in source extent explains why the reference can
include neighbors beyond the bounds of the supplied LAS. At 0.06 m the mean count bias moves
from −2.033 over all samples to +0.002 in the interior, and the corresponding
second-eigenvalue bias falls from approximately −1.13 × 10⁻⁵ m² to −1 × 10⁻⁸ m².
CompuTO Features keeps the requested radii and reports the boundary effect.

CloudCompare's unsigned roughness excludes the query point from the fitted
plane. CompuTO Features uses the same convention for roughness. The separate offset
feature uses all coordinates at the configured support scale. The reference
contains no multi-scale offset or individual normal components, so synthetic
scenes test their values and degeneracy behavior. The reference
`Normal_change_rate` column is compared to surface variation, the ratio
λ3/S for regular neighborhoods. These metrics report valid pairs explicitly
because CloudCompare and CompuTO Features can treat sparse neighborhoods differently.

Mean and Gaussian curvature, first-order moment and the two density columns
are outside this comparison. The correlations and errors establish empirical
agreement for this specific LAS and export. They provide no universal precision
tolerance or certification of CloudCompare compatibility.

## Reproduce

With CompuTO Features installed, run:

```sh
python scripts/validate_cloudcompare.py \
    sample_data/SanFrancesco_scene11.las \
    reference_values/CloudCompare_features_scene11.csv.gz \
    docs/cloudcompare-scene11.csv
```

The recorded run used Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1.
The LAS SHA-256 is `725c94bee1d85a6b7405d1af3dae4cb17b484231d61c336decc8a4a40b02357d`.
The compressed reference CSV SHA-256 is `11a68d34189f756bec4c1a6ecb309b051f908eb550f4790cb32bba7fdad69183`.
