# Thesis: Personalised Breast Cancer Prognosis and Treatment Recommendation with In-Context Learning

Code for the PhD thesis *Personalised Breast Cancer Prognosis and Treatment Recommendation with In-Context Learning* by Tuyen Ngoc Vu (Adelaide University).

The thesis adapts a tabular foundation model, TabPFN, to small breast cancer cohorts. The model's weights stay fixed: each method changes what the model is given as context, or generates synthetic patients where real ones are few.

## Projects

| Folder | Thesis | Method | Publication |
|---|---|---|---|
| [`TabSurv`](TabSurv) | Chapter 4, Section 6.5 | Prognosis from gene expression. Censored patients receive pseudo-event times so that they can join the context of TabPFN-2.5. The `*_REC.py` scripts hold the RSF-label TabSurv recommender of Section 6.5. | *Computer Methods and Programs in Biomedicine* 288:109693 (2027), [doi:10.1016/j.cmpb.2026.109693](https://doi.org/10.1016/j.cmpb.2026.109693) |
| [`SubSurGen`](SubSurGen) | Chapter 5 | Synthetic cohorts that preserve the molecular subtypes found in a cohort and the survival within each subtype. | WSDM '27, [doi:10.1145/3862322.3863656](https://doi.org/10.1145/3862322.3863656) |
| [`TabTreat`](TabTreat) | Chapter 6 | Neoadjuvant therapy-plan recommendation from residual cancer burden, with one TabPFN-3 context per plan. | Under review at *Expert Systems with Applications*; the therapy plans come from AusDM 2025, [doi:10.1007/978-981-95-6786-7_27](https://doi.org/10.1007/978-981-95-6786-7_27) |
| [`SynCARE`](SynCARE) | Chapter 7 | Synthetic patients added to the context of an in-context survival recommender (TabPFN-3.5), only where few patients of a subtype received a treatment. | In preparation |

## Running the code

Each folder is a separate project with its own requirements and README, which describes the data, the TabPFN checkpoint and every option. In short:

| Folder | Set-up | Run |
|---|---|---|
| `TabSurv` | `pip install -r requirements.txt` | `python run_all.py --methods everything --scenario both --setting both --rec-scenario both` |
| `SubSurGen` | Python 3.10, `pip install -r requirements.txt` | `bash run_all.sh` (about 7–8 hours; `--quick` for a 30-minute check) |
| `TabTreat` | `pip install -r requirements.txt`; R with `rpart` for the CTR baseline | `python run_experiments.py` |
| `SynCARE` | `bash setup_main_env.sh` and `bash setup_gen_env.sh`, or the container in `container/` | `bash run_experiment.sh check`, then `bash run_experiment.sh` |

## Data

The cohorts come from the published breast cancer studies listed in Section 3.2 of the thesis. Files above GitHub's size limit, and SynCARE's cohort files, are not in this repository; they are available on request, as each folder's README explains.

## Licence and citation

TabSurv is released under the GNU General Public License v3, and TabTreat and SynCARE under the MIT License; see the `LICENSE` file in each folder. If you use the code, please cite the publication listed above for that folder.
