# Batchwise raking and coupled sampling

The [manuscript](../paper/main.tex) tests whether a finite synthetic release can give more accurate counts without learning additional interactions. It distinguishes two decisions: when to reconcile a column's conditional tables and how to draw outcomes from the resulting row probabilities.

**Contribution.** For a fixed generated prefix, independently stratifying the exponential clock of each outcome preserves each row's categorical law. For any prefix subgroup and subset of outcome codes, the count is smaller in convex order than with independent sampling. This covers expected absolute and squared errors against any fixed count target. It does not promise improvement for every draw or after later columns and screening. IPF, Latin hypercubes, exponential races and negative association are established techniques; the paper explains the specific construction and comparison.

**Evidence.** The four-cell experiment crosses frozen and batch-specific factors with independent and coupled draws. The release comparison separately tests equal-sized synthetic tables on held-out data. A post-hoc analysis asks whether the results survive changing histogram resolution and omitting all directly modeled pairs. The results, scripts and limitations are documented in the [reproduction guide](../paper/experiments/README.md).
