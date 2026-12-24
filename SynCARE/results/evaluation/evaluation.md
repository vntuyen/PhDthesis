# SynCARE: evaluation within the receptor subtypes

Cohorts DUKE, METABRIC, TCGA_BRCA, METABRIC_sc5, METABRIC_sc10; 10 splits each; 1000 random advice vectors per cell.

Missing inputs: none.

## Hypotheses (scenario A primary, B secondary)

**CONFIRMED: H1 and H2 both significant with positive differences**

| scenario   | name   | metric   | a           | b        |   units |   mean |   median |   units_pos |   units_neg |      p |   p_holm | significant   |   cohorts_pos |   cohorts | nadeau_bengio                                                                             |
|:-----------|:-------|:---------|:------------|:---------|--------:|-------:|---------:|------------:|------------:|-------:|---------:|:--------------|--------------:|----------:|:------------------------------------------------------------------------------------------|
| A          | H1     | drmst    | syncare|gt2 | real|gt0 |      20 |   4.55 |     3.55 |          16 |           4 | 0.0007 |   0.0014 | True          |             6 |         6 | DUKE +5.08 [-15.23, +25.39] p 0.585; TCGA_BRCA +4.02 [-6.72, +14.76] p 0.419              |
| A          | H2     | excess   | syncare|gt2 | real|gt2 |      20 |   2.71 |     2.52 |          14 |           3 | 0.0008 |   0.0014 | True          |             6 |         6 | DUKE +0.89 [-4.12, +5.91] p 0.696; TCGA_BRCA +4.53 [-2.44, +11.49] p 0.176                |
| B          | H1     | drmst    | syncare|gt2 | real|gt0 |      20 |   1.91 |     1.58 |          14 |           5 | 0.0196 |   0.0196 | True          |             6 |         6 | METABRIC_sc10 +2.79 [-11.77, +17.36] p 0.675; METABRIC_sc5 +1.03 [-21.03, +23.09] p 0.918 |
| B          | H2     | excess   | syncare|gt2 | real|gt2 |      20 |   3.1  |     2.73 |          15 |           2 | 0.0012 |   0.0024 | True          |             6 |         6 | METABRIC_sc10 +2.99 [-14.67, +20.65] p 0.710; METABRIC_sc5 +3.21 [-12.63, +19.06] p 0.657 |
