"""
SynCARE: a two-stage framework for survival treatment recommendation.

  Stage 1  synthetic patients that preserve survival, breast-cancer subtype
           and treatment (subtype-conditioned, treatment-aware diffusion;
           Mode R = subtype-stratified 1:1 target trial)
  Stage 2  recommendation of the best treatment: TabSurv trained on real +
           synthetic patients

Modules
-------
schema     column kinds, scaling to [-1, 1] tokens and back
snf        survival-informed Cox screen, Similarity Network Fusion, spectral embedding
subtypes   subtype layer of Stage 1: subtype s and manifold position z per patient
model      treatment-aware token denoiser (two training masks, arm Cox heads), diffusion
generator  SynCAREGenerator: fit on a training split, sample Mode R / Mode F
tabsurv    Stage 2: TabSurv (two in-context TabPFN stages) + counterfactual advice
fidelity   subtype / survival / treatment fidelity of synthetic data
"""
__version__ = "1.1.0"
