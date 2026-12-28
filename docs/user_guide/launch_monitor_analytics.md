# Launch Monitor Analytics

Launch Monitor Analytics is a local PyQt6 workbench for aggregating shot data,
studying impact-parameter interdependence, comparing measurement systems, and
tracking a player's dispersion and trends over time.

Run it directly:

```powershell
python -m src.tools.launch_monitor_analytics
```

Or open **Launch Monitor Analytics** from the UpstreamDrift launcher.

## Supported Data Sources

The workbench reads CSV, TSV, XLS/XLSX, and JSON record files. It includes
header profiles for TrackMan, Foresight Sports, FlightScope, Garmin Golf,
SkyTrak, Uneekor, Full Swing, Rapsodo, and GSPro/Open Connect, plus a generic
mapping profile.

Support means that known header families can be mapped into the canonical
schema; it does not mean every vendor release, locale, report configuration, or
subscription tier has an identical export. Always review the detected profile,
column mappings, units, and sign convention in the import dialog. Unknown
columns are retained rather than discarded.

### Evidence and Current Boundaries

| Ecosystem                           | Officially Documented Capability                                                                                                                                                                                                                                           | Current Adapter Evidence                                                          |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| TrackMan TPS                        | [CSV export](https://support.trackmangolf.com/hc/en-us/articles/12985883274139-Shot-Analysis-How-To-Export-A-CSV-File-From-TPS) and [parameter definitions](https://support.trackmangolf.com/hc/en-us/articles/5089892383515-Practice-Trackman-Data-Parameter-Definitions) | Tested representative header fixture; actual versions can vary                    |
| Foresight FSX                       | [Configurable CSV export](https://golf.foresightsports.com/sites/default/files/downloads/2021/FSX_UserManual_v2-4.pdf)                                                                                                                                                     | Tested representative header fixture                                              |
| Garmin Golf                         | [Approach R10/R50 CSV export](https://support.garmin.com/en-AU/?faq=pit4ClEw6f019Cbs3Uhw59)                                                                                                                                                                                | Tested representative header fixture                                              |
| FlightScope                         | [Published club and ball parameters](https://flightscope.com/pages/flightscope-data-parameters)                                                                                                                                                                            | Tested representative header fixture; exact export layout needs versioned samples |
| Uneekor                             | Official device manuals list available ball/club metrics                                                                                                                                                                                                                   | Tested representative header fixture; exact export layout needs versioned samples |
| SkyTrak, Full Swing, Rapsodo, GSPro | Product-dependent tabular or connector data                                                                                                                                                                                                                                | Header profile plus generic mapping; verify each source before analysis           |

The repository fixtures are synthetic and vendor-shaped. They are not vendor
validation data and cannot establish measurement accuracy or equivalence.

### Private Reference Corpus

Real source rows and generated launch-monitor databases are maintained in the
private D-sorganization data authority, not in this public repository. An
authorized checkout must be pinned to an approved commit. Set
`LAUNCH_MONITOR_DATA_ROOT` to the root of that private
`Launch-Monitor-Flight-Model-Campaign` checkout.

The historical `load_kaggle_dataset()` API then resolves the 832-shot
Garmin-schema reference file under `data/authority/source_archive/`. Its source
metadata contains conflicting monitor descriptions, so UpstreamDrift does not
infer monitor identity from headers, filename, or directory layout. Missing
access or a missing pinned file fails closed; there is no public download
fallback.

Loading the partitioned shot corpus (`load_private_corpus`, and the workbench's
**Load Private Corpus** action) additionally requires the authority's
`_MANIFEST.json` beside the `source_id=` partitions, and refuses a corpus that
manifest does not describe. Five checks fail closed before any row is read: a
missing manifest, an unsupported `schema_version`, a declared `total_rows`
outside the 300,000-row desktop retained-data cap, a row count that disagrees
with the corpus on disk, and a source set that disagrees with the partition
directories. Each refusal names the check that fired. The checks always measure
the whole corpus, so restricting a load to some sources or metrics neither
weakens nor bypasses them. There is no option to skip validation: an
unvalidated corpus is not a corpus.

### Full-Corpus Dataset Jobs

Authorized web clients can analyze a corpus larger than the 20,000-record
inline limit without transferring its rows. A server administrator configures
opaque aliases with `UPSTREAMDRIFT_LAUNCH_MONITOR_DATASET_ROOTS`, a JSON object
whose values are absolute authorized checkout roots. The existing
`LAUNCH_MONITOR_DATA_ROOT` is also available as alias `default`. These are
server settings; clients cannot submit a filesystem path.

Each request supplies the alias and exact repository, 40-character commit,
corpus-manifest SHA-256, deterministic Parquet-content SHA-256, and expected row
count. Generate the content digest with
`dataset_content_sha256(corpus_dataset_path(authority_root))`. A job fails
closed if any identity differs, if a symlink enters the fixed authority layout,
or if committed qualification metadata does not bind the backing manifests.

The API surface is:

- `GET /tools/launch-monitor-analytics/contracts/dataset-jobs/v1`;
- `POST /tools/launch-monitor-analytics/v2/dataset-jobs`;
- `GET /tools/launch-monitor-analytics/v2/dataset-jobs/{job_id}`; and
- `GET /tools/launch-monitor-analytics/v2/dataset-jobs/{job_id}/results`.

Operations are restricted to source summaries, metric summaries, and
correlations. Pages contain at most 200 aggregate or source-backing records.
They never contain shot rows, server paths, arbitrary SQL results, or inline
input records. Numeric groups below ten complete observations are suppressed.
Source summaries join observed counts to the authority's hash-verified source
repository, source commit, file path, and file SHA-256 metadata.

Jobs are process-local and bounded. A server restart clears their status and
results; resubmit the same immutable reference. A structured `unavailable`
state distinguishes missing authorization or data, repository/commit/hash/row
count mismatches, and unavailable dependencies without leaking a private path.
See [ADR 0037](../adr/0037-immutable-launch-monitor-dataset-jobs.md) for the
security and retention rationale.

## Workflow

### 1. Import and Review

1. Open **Sessions** and choose **Import Files...**.
2. Review the detected vendor and confidence.
3. Check every canonical mapping and source unit. Select **retain only** when a
   field should remain available without being normalized.
4. Add player, session, device model, and software-version metadata.
5. Repeat for every session or monitor.

The project retains the original source header/value, file SHA-256, source row,
profile, units, unit evidence, and warnings. Save a `.lmproject` file to preserve
all sessions and the treatment audit log.

### 2. Build an Analysis View

Use **Data Treatment** to:

- require metrics needed for the planned analysis;
- flag duplicate shot identifiers;
- flag robust outliers with a modified-Z threshold;
- add structured filters by player, club, session, monitor, time, tag, or value;
- calculate identity-derived fields such as smash factor, face-to-path, and roll
  distance only where their inputs exist;
- exclude flagged rows from the analysis view without changing imported data.

Every derivation, filter, flag, and exclusion is recorded. A flagged observation
is not automatically a bad measurement: review source context before exclusion.

### 3. Map Relationships

In **Relationships**, select two or more metrics and choose Pearson, Spearman, or
Kendall correlation. Optional controls residualize selected confounders before
partial correlation. Results include pair counts, p-values, Benjamini-Hochberg
adjustment, derived-variable markings, and screened network edges. **Run PCA and
VIF Diagnostics** to inspect latent structure and multicollinearity.

Analyze important strata separately:

- one monitor and one club;
- the same monitor across sessions;
- one session across clubs;
- each monitor separately before pooling;
- the full treated dataset only after checking composition.

Pooling can create or reverse an association when club, player, or monitor mix
changes.

### 4. Fit Predictive Models

The **Models** workspace supports linear, ridge, lasso, elastic-net, and an
optional shallow MLP. Select a grouped holdout (normally session) when repeated
shots within a session are related. The workbench reports held-out R², MAE, and
RMSE plus coefficients for linear models and actual-vs-predicted residual views.

The leakage guard rejects a target appearing directly or through a registered
identity-derived predictor. A high score shows prediction within the tested
split; it does not show causation or guarantee transport to a new player,
monitor, environment, or club.

### 4A. Run Flexible Analysis

Use **Flexible Analysis** when the question is not covered by a fixed chart.
Any numeric canonical field or retained `source::<header>` field can be selected
as the outcome or as one or more predictors. The same versioned contract is
available to headless and web clients at:

- `GET /tools/launch-monitor-analytics/capabilities`
- `POST /tools/launch-monitor-analytics/analyze`
- `GET /tools/launch-monitor-analytics/contracts/v2`
- `POST /tools/launch-monitor-analytics/v2/analyze`

The result includes pair-specific sample counts, Benjamini-Hochberg-adjusted
p-values, Pearson confidence intervals, OLS coefficient uncertainty, R² and
adjusted R², residual diagnostics, selected units, group-specific results, and
a deterministic SHA-256 dataset fingerprint. Choose pairwise, listwise, or
fail-on-missing behavior explicitly. Use **Group By** to retain monitor,
session, player, club, or other strata instead of silently pooling them.

The v1 fingerprint hashes ordered record content and explicit shot/session/
source-row/monitor identity fields. It deliberately ignores the transient
pandas row index, so loading the same records with a different in-memory index
does not change lineage. Unsupported analysis options are rejected by the API
schema. In the desktop panel, user-correctable selection errors appear in the
accessible status region instead of escaping the Qt click handler.

Vendor-specific `source::` fields are blocked from cross-monitor pooling because
matching header text does not establish matching measurement semantics.
Aggregate reference observations are never permitted in regression. Explicitly
enabled aggregate correlations are labeled descriptive and warn about
ecological bias.

Contract v1 remains available for existing clients. New clients should use v2,
which adds canonical and display units, exact backing-record hashes,
content-addressed sources, authority commit and transformation lineage,
missingness and exclusion counts, explicit unavailable states, uncertainty
methods, player-identity trust, and vendor/model provenance. These fields make
an exported result independently auditable without copying restricted source
values into the result.

Player grouping in v2 requires an explicitly supplied trusted identifier and
evidence. The application rejects session, club, source, filename, and row
fields as player identifiers even if they are user-attested. Session boundaries
and chronological/ordinal order are declared independently with their own
identifier or order column, trust level, unit where applicable, and evidence.
Declaring either one never establishes player identity. Vendor names remain
vendor-comparable labels; no result claims firmware reproduction, device
emulation, or device certification.

All canonical metrics and retained numeric source fields remain available for
selection. Canonical fields use the metric registry's units. A retained source
field is labeled `source_declared` only when its unit is explicitly supplied in
the v2 context; otherwise the unit and authority are `unknown`. An unknown unit
is never silently treated as canonical. Backing rows similarly name their
declared content-addressed source or state why no source link is available.

### Analyze Within-Player and Population Covariation

Use the player-covariation operation only when the dataset contains a stable,
explicitly attested or externally verified player identifier. Select any two
numeric canonical or retained source variables. Retained fields remain
selectable, but an undeclared source unit is shown as `unknown`, not promoted to
a canonical unit.

Read the outputs as separate descriptive views:

- **Pooled** describes all usable rows and can be dominated by player mix.
- **Within player** removes each player's mean before calculating association.
- **Between player** describes the association among player means.
- **Per player** reports each eligible player's estimate and population weight.
- **Population meta-analysis** reports fixed/random Fisher-z summaries and Q,
  tau-squared, and I-squared heterogeneity.

If pooled and within-player directions differ, the result warns about an
aggregation reversal. Do not interpret the pooled result as the player's swing
pattern. A large random-effects correlation with high heterogeneity likewise
does not mean every player follows that pattern.

The all-pairs scan is for hypothesis generation. It ranks a bounded set of
numeric pairs deterministically, retains structured unavailable pairs, and
warns about multiple comparisons. Validate any selected relationship on new or
held-out sessions before using it for coaching. Correlation alone does not show
causality, improvement, or device-model equivalence.

Exports retain source references and source-joinable backing hashes rather
than copying restricted row values. Selected-pair results contain player labels;
store and share them according to the source dataset's privacy and usage terms.

### Public Reference Data

The source-traceable public dataset is maintained in the separate
[Launch-Monitor-Data repository](https://github.com/D-sorganization/Launch-Monitor-Data).
Its releases preserve source IDs, URLs, monitor identity, environment,
measurement status, reported and canonical units, aggregation level, and
verification checks. Keep that repository as the immutable evidence layer;
import shot-level exports into `.lmproject` files for regression. Published
aggregate means and standard deviations are reference observations, not
synthetic shots, and must not be expanded into fabricated row-level data.

Import both published shapes with
`src.tools.launch_monitor_model.import_launch_monitor_data_export` rather than
a vendor profile: shot-level `load_shots()` frames (SI or native columns) keep
the unit their column name or the canonical registry declares, and the
long-format `upstreamdrift_aggregate_metrics.csv` becomes one
`observation_kind = "aggregate"` row per source, monitor, model, software,
environment, cohort and club with every published cell retained under
`source::<metric>::<column>`. The flexible analysis refuses to fit those rows
at shot level, alone or pooled with imported shots.

### 5. Compare Monitors

For defensible bias, scale, and agreement analysis, import paired measurements
of the same shots and select their match identifier. The workbench reports mean
bias, standard deviation of differences, 95% limits of agreement, slope,
intercept, and correlation.

Without a match identifier, only distribution summaries and a standardized
effect size are produced. Those results can be confounded by different players,
clubs, environments, and session composition and must not be described as
calibration.

### 6. Analyze Dispersion and Trends

**Dispersion** accepts any forward/lateral coordinate pair and reports a robust
center, mean bias, 95% covariance ellipse, ellipse area, radial RMSE, median
radial error, and 90th-percentile radial error. Group by monitor, session, or
club to distinguish systematic aim bias from precision.

**Trends** uses actual observation time, not row number. It reports ordinary and
Theil-Sen slopes, a p-value, rolling center/variation, EWMA, early/late means,
and ranked candidate step changes. Candidate changes are prompts for review,
not automatic proof of a swing change.

### 7. Inspect a Coaching Window on the Web

In **Launch Monitor Analytics**, load a CSV or import a session. Open
**Coaching Window** beneath Trends. This view uses the current analysis
table, including any applied treatment. It makes no analysis requests.

1. Choose two different numeric columns. Use one observation per attempt and
   verify units and measurement definitions before comparing. The view
   assumes shot rows when the table lacks an `observation_kind` column.
2. Select **Separate by** to isolate comparable conditions, such as one
   club. When several monitor vendors contribute pairs, choose one vendor
   or prefilter the source. Group labels alone cannot verify player identity.
3. Enter all four limits in the source units. For example, with a coach’s
   chosen carry interval of 90 to 100 metres and a launch angle interval
   of 15 to 20 degrees, a measured pair of 100 and 15 is inside. These
   illustrative values have no standing as performance targets.
4. Check the count above the chart. Only pairs with two finite observations
   enter the denominator. Expand **Skipped rows** to inspect exclusions.
   An empty group has no rate. Changing axes or replacing the active table
   clears the limits.
5. Click a mark or step through individual pairs with the slider. The nearest
   mark wins, with ties going to the first row. The slider reaches overlapping
   points too. Row numbers start at one before group filtering.

**Central 90% per axis** uses linearly interpolated fifth and 95th percentiles
when at least 20 pairs are available. The fraction of points within both axes
can differ from 90%. Diamonds at the border retain off-scale observations.
Zoom never changes the counts. Constant limits receive display padding.
When rounded ticks would repeat, the caption gives an offset and multiplier.

**Save window JSON** uses Web Crypto in a secure context. The receipt records
axis names, inclusive limits in X-min, X-max, Y-min, Y-max order, group field,
counts, per-row decisions and skipped reasons. Group values and measured pairs
are omitted. The SHA-256 fingerprint covers UTF-8 `JSON.stringify` of the active
record array in its current order. Reordering rows or keys changes it. Keep the
corresponding table and treatment history for auditing. The receipt is a local
inspection aid, separate from the v2 evidence and publication workflow.

## Units and Direction Conventions

Canonical numeric storage uses m/s, m, rad, rad/s, and s. The metric registry
also specifies familiar display units. A header unit overrides the profile
default; an explicit user mapping overrides both. The import manifest records
which source supplied the unit assumption.

Direction signs are preserved unless an explicit mapping multiplier changes
them. Vendors do not universally use the same left/right reference or player
handedness convention. Do not pool directional fields until the target line,
handedness, and sign convention have been checked.

## Publication Checklist

- Export the canonical analysis view and reproducibility manifest.
- Report source profiles, device/software versions, sample counts, missingness,
  filters, exclusions, grouping, random seed, and validation split.
- Mark derived and vendor-estimated variables.
- Use matched shots for agreement claims.
- Describe correlations and model results as associations or predictions, never
  as causal effects without an appropriate experiment.
