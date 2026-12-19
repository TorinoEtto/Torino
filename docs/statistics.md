# Feature analysis and reporting

## Desktop workflow

1. Open the scenes or Parquet datasets to compare. For a labeled analysis,
   apply the same dataset specification to each scene and use its class
   mapping. Keep one entry per scene when comparing across scenes.
2. Select **Analyze scenes → All open scenes** to get both pooled and
   per-scene results. Choose **Current scene** for a single scene.
3. Leave **Distributions and correlations only** clear to include class
   separability. Set **Positive class** to the class of interest, for example
   `crack`. The default maximum sample size is 20,000 points per population.
   Choose **All points** for a full analysis, and use **Feature group** to
   restrict the analysis or enable cross-correlation with both groups shown.
4. Choose a report directory. Open `report.html` there to revisit the interactive
   figures and tables. Compare **Feature ranking** with **Per-scene and pooled
   separability** to check whether a feature's ranking and direction hold
   across scenes.

The report analyzes computed feature columns. Source attributes included
directly in a dataset specification are retained for export. To analyze the
color channels as features, compute `red_raw`, `green_raw` and `blue_raw` and
select those columns for analysis. The report represents each raw radiometric
feature once, including when a legacy file stores equivalent copies at
different scales. Raw features are listed under **Unscaled** in the AUC
heatmap and are excluded from scale curves and best-scale rankings. Median
and IQR retain their scales.

## Command line

Use `torino-features analyze` on untransformed feature caches or datasets made
with the same recipe. The selected columns must have matching feature
definitions and standardization across scenes.

```sh
torino-features analyze scene05.parquet scene11.parquet scene16.parquet \
  --output gravina-report --positive crack --sample-size 20000 --seed 0
torino-features analyze mini-lille-cache.parquet --label-field class \
  --ignore-class 0 --output lille-report
torino-features analyze mini-dijon-cache.parquet --unlabeled --output dijon-report
```

By default, the command uses the canonical `label` column when present. For
untransformed caches, `--label-field` identifies the raw label field. Use
`--labels labels.json` or `--recipe specification.json` to resolve raw values
through the same mappings used for dataset creation, including per-scene
overrides. The GUI accepts a mapping or specification JSON under **Analyze scenes**.
Class names appear in plots and tabular reports, and the CSV files retain
typed raw values alongside them. For pooled classes with multiple raw codes,
the raw-value field contains a JSON array. Older applied files can recover
raw values when the inverse mapping is unique. Use a raw code or a class
name for positive and ignored classes. A raw code with different meanings
across scenes requires a canonical name.
Add `--column` for each included feature/scale column and `--class` for each
class to include when selecting a subset. Excluded and ignored labels are
omitted from supervised comparisons. Their feature values are still included in
the all-points descriptives and correlations. If there are no selected labels,
the command produces distributions and correlations without class separability.

Use `--group geometric` or `--group radiometric` to restrict the report. With both
groups selected, `--cross-correlation` adds their cross-group Spearman matrix.
Use `--sample-size all` for every point. It may require more time and memory.

The pooled population and every individual scene are sampled independently.
Each population uses at most the specified sample size. Sampling is without
replacement and proportional across class strata with a minimum of one draw per
observed stratum. The seed and row counts before and after sampling are recorded.
Statistics are calculated from the sample, with non-finite values counted as
missing. Each class contrast needs two valid points on each side.

The analysis emits sample counts, median and IQR, missing fractions, AUC,
Cliff's delta and Mann–Whitney p-values. With more than two classes it runs
pairwise and one-vs-rest comparisons. With two classes it runs the single
pairwise comparison. Use `--positive` to orient pairs involving the named
class and select that class for one-vs-rest analysis. The tables record the
signed direction of separation, raw AUC and oriented AUC
`max(AUC, 1 − AUC)`. Cliff's delta is `2 × AUC − 1` for the same comparison.
Benjamini–Hochberg correction is applied across the selected feature/scale
columns within each population and class contrast. The rank-test p-values
are exploratory for spatially correlated observations.

Rankings use the median oriented AUC across scenes, with its IQR, the number
of valid scenes and the count with each orientation. The pooled AUC is shown
alongside it. The best-scale table is grouped by base feature and class
contrast. Spearman correlation uses paired valid observations and flags
connected groups above the configured absolute threshold, which defaults to
0.95. Same-scale and same-feature comparisons are marked in the CSV.
Algebraic identities among selected unstandardized features are listed
independently of the observed correlations. Anisotropy and sphericity at the
same scale share one rank when their values satisfy the exact complement
relation and have the same valid-point mask. The full separability table
still gives each column and its direction.

Open `report.html` in a browser. Plotly is embedded for offline viewing.
The HTML includes interactive distributions, a correlation matrix, AUC
heatmaps and curves with a class-contrast selector, and tables with pooled and
per-scene results. Geometric and radiometric figures and rankings have separate
sections. Scene names come from the original filenames, with a suffix for
collisions. Full source identifiers appear in the report details and CSVs. PNG and SVG figures show the first eligible pooled contrast
and distribution column when there are multiple choices. The CSV files contain
all computed tables, and `analysis.json` records settings and feature
definitions. The API exposes `analyze` and `write_report` with the same options.

## Supplied-data check

The three supplied Gravina LAS scenes (05, 11 and 16) exercised binary crack
analysis at 0.03 m. On these three scenes, the pooled oriented AUC was 0.928
for surface variation and sphericity, 0.731 for planarity and 0.605 for
verticality. MiniLille exercised pairwise and one-vs-rest analysis for
five observed, selected classes after excluding class 0. The unlabeled
MiniDijon report exercised distributions, correlations and redundancy. The
complete Gravina set of 17 scenes is required to reproduce the univariate
reference AUCs in the project brief.

## Multiclass overview

With more than two selected classes, the default heatmap shows the pooled
directional ROC AUC for every class against the other selected classes.
Each column represents one feature and, where applicable, one scale. The
best-feature plot and table select the highest pooled oriented AUC
(`max(AUC, 1 − AUC)`) per class and group, with alphabetical column order
for ties. The table gives the direction (`higher_is_positive`,
`lower_is_positive` or `tie`). Entries with too few valid observations remain
blank. The menu and `separability.csv` include the pairwise comparisons.
