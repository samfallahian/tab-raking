# Configuration

A recipe selects the source CSV, schema, split, and optional raking settings. The schema describes the CSV and the rules that apply to its rows.

## Recipe

```yaml
seed: 17
data:
  csv_path: ../data/example.csv
  metadata_path: ../metadata/example.yaml
  test_fraction: 0.2
raking: {}
```

Paths inside the recipe are relative to the YAML file. The split shuffles source row indices with `seed`, takes the holdout first, and uses the remaining rows for fitting. A nonzero `reserve_fraction` sets aside another slice that neither stage uses. Positive fractions receive at least one row. Optional `max_train_rows` and `max_test_rows` cap the corresponding split after the assignment.

| Raking option | Default | Effect |
| --- | --- | --- |
| `max_parents` | `6` | Maximum number of inferred parents, except when a hard rule requires more. |
| `parents` | Inferred | YAML mapping in generation order. List every modeled column once and use only earlier columns as parents. Use `[]` to draw a column from its marginal. |
| `bins` | `24` | Quantile bins per sign for continuous values and counts with more than 512 observed values. |
| `smoothing` | `3.0` | Pseudo-count mass pooled toward the marginal for multi-parent tables. |
| `iterations` | `6` | Passes over the parent margins for each sampled column. |
| `balanced` | `false` | Coordinate multi-parent draws in blocks of up to 32 rows sorted by parent codes. This reduces count noise for similar contexts without changing each row's conditional probabilities. It is separate from release quotas (`balance_by`). |
| `stratum` | Unset | Preserve observed support for children that use this column as a parent. |
| `upper_bounds` | Unset | Conditional upper bounds on exact count outcomes with multiple parents. For example, `age: {year_of: loss_date, subtract: year_built}` limits age to the year of an earlier date minus an earlier count. Omit `subtract` to use the year alone. |
| `reject_exact` | `true` | Reject full records found in the fitting split. |
| `profile_exclude` | Unset | Ignore the listed columns when screening for profiles that occur exactly once in the fitting split. |
| `balance_by` | Unset | Allocate requested rows among observed groups. A list entry is a column name or an equality test such as `{column: loss_amount, equals: 0}`. |

Parent inference respects hard mapping, conditional missingness, and ordering dependencies. It prioritizes discrete targets early and numeric targets late, then ranks available parents by bias-adjusted association on the fitting rows. Cycles require an explicit order. High-cardinality columns can make dense parent tables impractical. Try an explicit recipe with fewer parents for those columns.

Screening can exhaust valid combinations when the table has little variation, a group has too few eligible rows, or multiple rules conflict. Inspect the constraints and balancing groups if generation reports outstanding rows. On small discrete datasets, consider whether `reject_exact: false` fits the use case.

## Metadata

```yaml
metadata_version: 1
dataset: {name: orders}
csv:
  keep_default_na: false
  null_values: [""]
columns:
  - {name: order_id, role: identifier}
  - {name: channel, type: categorical, categories: [web, store]}
  - {name: delivery_date, type: date, nullable: true}
  - {name: total, type: continuous, role: target, decimal_places: 2, bounds: {lower: 0}}
constraints:
  - name: store_orders_have_no_delivery
    type: conditional_missing
    if: {column: channel, equals: store}
    target: delivery_date
```

- `dataset.name` identifies the dataset. You can also record descriptive fields such as `description`, `source`, and `license`.
- List CSV columns in `columns`. Roles `identifier` and `ignore` require the source column and omit it from the generated table. The modeled roles are `feature` (default), `derived`, and `target`. The first target is used for utility evaluation by default. Declare a mapping constraint to enforce a derived relationship.
- Types are `continuous`, `count`, `ordinal`, `categorical`, `boolean`, and `date`. Give ordinal columns an ordered `categories` list and booleans exactly two categories. Quote YAML strings such as `"yes"` and `"no"`.
- Numeric columns accept `bounds: {lower: ..., upper: ...}`. Continuous columns can set `decimal_places`. Counts are whole numbers. Date columns use whole-day resolution and accept date bounds. Set `format` per date column or `csv.date_format` for the table. The default is `%Y-%m-%d`.
- A column is non-nullable by default. Set `nullable: true` to allow missing values and `missing_values` for column-specific tokens. Use `csv.null_values` for tokens shared across the table and `csv.keep_default_na: false` when values like `NA` are legitimate labels.
- The CSV defaults to a UTF-8 comma-separated file with a header and trimmed text fields. Set `csv.header: false` for a headerless file and list its columns in source order. Other CSV options are `delimiter`, `encoding`, `quotechar`, `escapechar`, `comment`, `skiprows`, `skipinitialspace`, `strip_whitespace`, `allow_extra_columns`, `decimal`, and `thousands`.

### Row constraints

| Type | Fields | Rule |
| --- | --- | --- |
| `derived_mapping` | `source`, `target`, `mapping` | A mapped source value requires the specified target. With `exclusive: true`, mapped target values are reserved for their corresponding source values as well. |
| `conditional_missing` | `if: {column: ..., equals: ...}`, `target` | A matching source requires a missing target. With `exclusive: true`, any other observed source requires a present target. |
| `ordering` | `columns` | The listed numeric columns or dates must be nondecreasing wherever observed. |

Rules have a unique `name` and a `severity` of `hard` (default) or `soft`. The generator screens for hard-rule failures. The evaluator reports violations of both severities.
