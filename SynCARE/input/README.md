# input/

The cohort files are not part of the repository. The prepared files used for the published results (`DUKE.csv`,
`METABRIC.csv`, `TCGA_BRCA.csv`) are available from the authors on request. They were prepared from these public
sources (check each source's terms of use):

| File | Source | Reference |
|---|---|---|
| `DUKE.csv` | Duke-Breast-Cancer-MRI collection, The Cancer Imaging Archive (TCIA), clinical and other features table: <https://doi.org/10.7937/TCIA.e3sv-re93> (CC BY-NC 4.0) | Saha et al., *Br J Cancer* 2018, <https://doi.org/10.1038/s41416-018-0185-8> |
| `METABRIC.csv` | cBioPortal, study "Breast Cancer (METABRIC, Nature 2012 & Nat Commun 2016)", clinical data: <https://www.cbioportal.org/study/summary?id=brca_metabric> | Curtis et al., *Nature* 2012, <https://doi.org/10.1038/nature10983>; Pereira et al., *Nat Commun* 2016, <https://doi.org/10.1038/ncomms11479> |
| `TCGA_BRCA.csv` | cBioPortal, TCGA breast invasive carcinoma (TCGA-BRCA), clinical data: <https://www.cbioportal.org> | The Cancer Genome Atlas Network, *Nature* 2012, <https://doi.org/10.1038/nature11412> |

Put the files here, one row per patient:

| File | Treatment column | Receptor columns | Horizon τ | Patients analysed |
|---|---|---|---|---|
| `DUKE.csv` | `chemotherapy` (0/1) | `Mol_Subtype` (or `ER`, `PR`, `HER2`) | 4 years | 281 |
| `METABRIC.csv` | `chemotherapy` (0/1) | `ER.Status`, `PR Status`, `HER2 Status` | 10 years | 1,978 |
| `TCGA_BRCA.csv` | `radiotherapy` (0/1) | `er_positive`, `pr_positive`, `her2_positive` | 4 years | 1,079 |

Every file has `time` (follow-up in years), `event` (1 = event, 0 = censored), the treatment and receptor columns,
and the covariates. Patients with a missing follow-up time, event or treatment, or a follow-up time of zero, are left
out (`config.load_and_split`); the last column gives the patients that remain. Columns that would leak the treatment
or an outcome are dropped (`remove_col` in `config.py`): in METABRIC the co-treatments (`RadioTherapy`,
`HormoneTherapy`) and `Patient_Vital_Status`, and in DUKE `pCR` (pathologic complete response, an outcome of
neoadjuvant therapy). Covariates kept in the synthetic data but not used for the subtype embedding are listed in
`snf_exclude`, integer-coded categories in `nominal_cols` (`config.py`).

`prepare_splits.py` (the `splits` stage of `run_experiment.sh`) writes the train/test splits to `input/splits/` and
compares their fingerprints, the md5 of each split's train and test files, with those of the published results in
`input/split_fingerprints.csv`:

```
Splits against the published results (input/split_fingerprints.csv):
  DUKE           10 of 10 split(s) identical to the published ones
```

With the files from the authors, every split is identical to the published one. Files prepared anew from the sources
can differ (other values, other columns or another column order); the experiment then still runs, but its numbers
can differ from those in `results/`.
