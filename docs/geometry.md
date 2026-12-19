# Feature definitions

The CompuTO Features SciPy engine works in the input coordinate system with double
precision. A radius is inclusive and kNN selects up to k points. Both include
the query point by default. For kNN, the query is first and other distance
ties are resolved by ascending point ID.

For a neighborhood of n points, c is their centroid and the covariance is
the sum of outer products of centered coordinates divided by n. Let
λ1 ≥ λ2 ≥ λ3 ≥ 0 be its eigenvalues, with small negative round-off clipped
to zero, and let S = λ1 + λ2 + λ3.

| Feature | Definition | Unit |
| --- | --- | --- |
| `number_of_neighbors` | n, including the query point | count |
| `eigenvalue_1`, `eigenvalue_2`, `eigenvalue_3` | λ1, λ2, λ3 in descending order | coordinate unit² |
| `eigenvalue_sum` | S | coordinate unit² |
| `omnivariance` | ∛(λ1 λ2 λ3) | coordinate unit² |
| `eigenentropy` | −Σ λi ln(λi), using unnormalized eigenvalues and the limit 0 ln(0) = 0. It depends on the coordinate unit. | coordinate-dependent numerical convention |
| `anisotropy` | 1 − λ3/λ1 | dimensionless |
| `linearity` | (λ1 − λ2)/λ1 | dimensionless |
| `planarity` | (λ2 − λ3)/λ1 | dimensionless |
| `pca1`, `pca2` | λ1/S and λ2/S | dimensionless |
| `surface_variation` | λ3/S | dimensionless |
| `sphericity` | λ3/λ1 | dimensionless |
| `nx`, `ny`, `nz` | Components of the unit eigenvector n̂ for λ3. Its largest absolute component is oriented positive. For equal magnitudes the first axis in x, y, z order is preferred. | dimensionless |
| `verticality` | 1 − abs(nz), relative to the input Z axis | dimensionless |
| `roughness` | abs((x − c) · n̂) for a plane fitted at the column scale, excluding the query point from the fit, as in CloudCompare | coordinate unit |
| `offset` | abs((x − c) · n̂) for a plane fitted to all points at the support scale, including the query point. The support can be the column scale or a separately specified radius or k. | coordinate unit |

Anisotropy is 1 − sphericity and also equals linearity + planarity.
PCA1 + PCA2 + surface variation is 1 whenever defined. A fixed offset support
produces one column. Older dataset specifications still reproduce their original
column names and order. Statistics show equivalent legacy offsets only once.

Covariance descriptors require at least three points and ratios need positive
denominators. A plane is undetermined if λ2 − λ3 is no greater than
64 times double-precision epsilon times λ1. Its normals, verticality and
distances are then null. Roughness requires at least three neighbors after
excluding the query. Offset fits use coordinates alone, so the same definition
applies to unlabeled clouds. The metadata records the actual plane support,
query-point convention and orientation rules.

After spatial lookup, the covariance and centroid cost O(n) per point in a
fixed dimension. The symmetric 3 × 3 eigensolve and scalar descriptors have
constant cost with respect to n. Roughness uses an additional covariance fit
when requested alongside ordinary PCA descriptors, because its support excludes
the query point. A separate offset support is queried and fitted only once per
point when several requested columns share it.

- Eigenvalue descriptors and local geometry in [Weinmann et al. (2015)](https://doi.org/10.1016/j.isprsjprs.2015.01.016).
- Reference formulas and conventions in [CloudCompare geometric features](https://www.cloudcompare.org/doc/wiki/index.php/Compute_geometric_features), [CCCoreLib neighborhood formulas](https://github.com/CloudCompare/CCCoreLib/blob/master/src/Neighbourhood.cpp) and [CCCoreLib neighborhood selection](https://github.com/CloudCompare/CCCoreLib/blob/master/src/GeometricalAnalysisTools.cpp).

## Additional local descriptors

| Feature | Definition and units |
| --- | --- |
| `z_range`, `z_std` | Maximum minus minimum Z and the population standard deviation of Z over the neighborhood, in input coordinate units. |
| `surface_density`, `volume_density` | The number of neighbors excluding the query, divided by πd² or 4πd³/3. For a radius query d is the requested radius. For kNN d is the distance to the farthest selected neighbor. The units are count per squared or cubed coordinate distance. A zero denominator produces a null. CloudCompare's count convention for density includes the query. |
| `mean_curvature`, `gaussian_curvature` | Fit `w = a·u² + b·u·v + c·v² + d·u + e·v + f` in the PCA tangent frame centered at the query. Scale the coordinates by the farthest projected distance before solving and restore derivatives to coordinate units. For first derivatives `p, q` and second derivatives `r, s, t` in the tangent frame, set `D = 1 + p² + q²`. Mean curvature is `((1 + q²)r − 2pqs + (1 + p²)t) / (2D^(3/2))`, signed by the oriented PCA normal. Gaussian curvature is `(rt − s²) / D²`. Mean and Gaussian curvature have units of inverse coordinate distance and inverse squared distance respectively. Fits need six independent coefficients. Rank-deficient fits are null. |
| `red`, `green`, `blue`, `hue`, `saturation`, `value`, `intensity` with suffix `_raw`, `_median` or `_iqr` | Raw point value, or neighborhood median or interquartile range. RGB is normalized by the unsigned integer type maximum or read as floating values in [0,1]. HSV uses normalized RGB. With `M = max(R,G,B)`, `m = min(R,G,B)` and `Δ = M − m`, value is `M` and saturation is `Δ / M` (zero when `M = 0`). Hue in turns is `((G−B)/Δ)/6`, `(2+(B−R)/Δ)/6` or `(4+(R−G)/Δ)/6` for the red, green or blue maximum, modulo one. Hue is null for greys. Its local summary unwraps angles around the circular resultant before calculating median or IQR. An undefined resultant produces a null. Intensity retains the source instrument's scale. Raw values are independent of neighborhood size. |

Height and density cost O(n) per point after lookup, and curvature adds an
O(n) least-squares fit with six coefficients. Raw attribute access is
constant per point and neighborhood summaries reduce n values. For curvature
background see [CGAL Jet Fitting](https://doc.cgal.org/latest/Jet_fitting_3/index.html).
For HSV conventions see [Smith (1978)](https://doi.org/10.1145/965139.807361).

## Derived columns

Derive from stored base features before defining the dataset specification.
The derived definition records the operation and full input definitions so
a dataset specification can regenerate the required base columns on another scene.

```sh
computo derive feature-store.parquet feature-store.parquet --operation gradient \
  --column planarity__radius_0p02_m --column planarity__radius_0p03_m
computo derive feature-store.parquet feature-store.parquet --operation contrast \
  --column planarity__radius_0p02_m
computo derive feature-store.parquet feature-store.parquet --operation normal_change \
  --column nx__radius_0p02_m --column ny__radius_0p02_m --column nz__radius_0p02_m
```

| Operation | Definition |
| --- | --- |
| `gradient` | `(f₂ − f₁) / ln(s₂ / s₁)` for increasing scales of the same kind, with all other feature parameters identical. |
| `contrast` | The point's feature value minus the mean over its neighbors, excluding missing values from the mean. For hue, use the circular mean and signed shortest arc. Hue gradients also use the shortest signed arc. |
| `normal_change` | Mean of `arccos(abs(dot(nₓ, nⱼ)))` in radians over neighbors with a valid normal, excluding the query. |
| `normal_mean_angle` | Angle in radians from the query normal to the unit mean of neighboring normals after aligning their signs with the query normal. The query is excluded from that mean. |

Scale gradients cost constant time per point once the source columns are
available. Contrasts and normal angles require one further neighborhood
lookup and reduction. `normal_change` measures angles between normals.
CloudCompare's `Normal_change_rate` field uses an eigenvalue ratio as
described in the [numerical validation](cloudcompare-scene11.md).

## Feature precision and workers

Neighbor search, covariance matrices, eigenanalysis and local descriptors use
binary64 arithmetic. Floating-point feature columns default to binary32
storage. Coordinates and integer neighbor counts retain their original
types. Use `--storage-dtype float64` to retain binary64 feature values,
including when calculating a derived feature. Float64 arithmetic on input
features previously stored in float32 uses their rounded values.

Use `--workers N` to set the CPU worker count for neighborhood computation,
or leave it unset to use the available CPUs on substantial scenes. Worker
processes read shared, file-backed coordinate and attribute arrays and
write results in point order. The progress callback runs on the caller's
thread. In a Python script, call parallel computation inside an
`if __name__ == "__main__":` block so worker processes can import it.
Interactive interpreters without an importable entry point use one worker.
Float32 and float64 builds can be compared using the same feature
definitions. Use `--strict-storage` in a conformity validation to require the
declared floating-point widths as well.
