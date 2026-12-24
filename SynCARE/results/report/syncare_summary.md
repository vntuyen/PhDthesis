# SynCARE results in brief (report.py)

- Hypotheses, scenario A (primary): confirmed; scenario B: confirmed
- SynCARE, subtypes with a sparse arm: dRMST 5.7, gain 2.5, advised 32%; TabSurv (benefit > 0): 1.1, 0.7, 50%; Treat none dRMST 3.2
- Fidelity: SynCARE mean rank 2.69 (next SurvivalCTGAN 3.46)

## Claims of the text

- [x] A2 (no subtypes) has a larger subtype-mix distance than SynCARE
- [x] A3 (no post-processing) has a larger covariate distance than SynCARE
- [x] Every DUKE and TCGA-BRCA subtype had a sparse arm, no METABRIC subtype
- [x] TCGA-BRCA: SynCARE's gain over random advice is positive in every subtype
- [x] TCGA-BRCA: SynCARE advises 10-90% of every subtype
- [x] DUKE: SynCARE advises fewer than 10% of every subtype
- [x] DUKE: SynCARE's and TabSurv's (benefit > 0) mean gains over random advice are both below one point
- [x] METABRIC: the margin lowers the gain over random advice (SynCARE below TabSurv, benefit > 0)
- [x] TabSurv on the real split with the 2% margin has a gain over random advice of about zero (|gain| < 0.5)
- [x] No margin: lower RMST difference than SynCARE, not significant (Holm)
- [x] No margin: higher gain over random advice than SynCARE, not significant (Holm)
- [x] Observational sampler: RMST difference not significantly different from SynCARE
- [x] Scenario B: SynCARE's RMST difference and gain exceed TabSurv's on the scarce split in both cohorts
- [x] H2 in scenario A: the gain is larger in TCGA-BRCA than in DUKE
- [x] SynCARE has the best mean fidelity rank among the generators
- [x] H1 significant (Holm) in scenario A with a positive mean
- [x] H2 significant (Holm) in scenario A with a positive mean
- [x] H1 significant (Holm) in scenario B with a positive mean
- [x] H2 significant (Holm) in scenario B with a positive mean
- [x] SynCARE has a higher mean RMST difference than TabSurv in the sparse cohorts
- [x] SynCARE advises fewer patients than TabSurv (benefit > 0) in the sparse cohorts
- [x] SynCARE has a higher mean RMST difference than Treat none in the sparse cohorts
- [x] SynCARE has a higher gain over random advice than 'Diffusion outcomes (no Cox outcome model)'
- [x] SynCARE has a higher gain over random advice than 'Sparse arms filled by resampling'
- [x] The observational sampler is not significantly different from SynCARE (gain)
- [x] Diffusion outcomes: advises treatment to more patients than SynCARE
- [x] Diffusion outcomes: lower RMST difference, significant (Holm); gain over random advice not significantly different (Holm)
- [x] Resampled real patients: the only ablation significantly worse than SynCARE on both metrics (Holm)
- [x] One context: neither difference significant (Holm)
- [x] Every arm augmented: advises fewer than 10% of the patients, lower on both metrics, not significant (Holm)
- [x] Most generators (more than half) have a significantly lower gain than SynCARE (Holm)
- [x] The generator with the highest gain has a lower gain and a lower RMST difference than SynCARE, neither significantly (Holm)
- [x] No method has a significantly lower gain over random advice than SynCARE (Holm)
- [x] The method with the highest gain is not significantly different from SynCARE in gain (Holm), advises treatment to more than half of the patients and has a significantly lower RMST difference (Holm)
- [x] Among the baseline generators, the fidelity rank does not predict the gain (|Spearman rho| < 0.5)
- [x] The observational sampler repeated synthetic patients in its contexts (reuse > 0%)
- [x] Some generators could fill fewer than 95% of the rows that the sparse arms needed
- [x] Scenario B: SynCARE's gain exceeds the whole training split's under the same margin (unadjusted p < 0.05)
- [x] Every Nadeau-Bengio interval of H1 and H2 includes zero
