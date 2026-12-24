"""
SynCARE Stage 1: synthetic patients that preserve survival, breast-cancer
subtype and treatment.

fit(train_df)
  1. column schema (syncare.schema) -> tokens in [-1, 1]
  2. subtype layer (syncare.subtypes: Cox screen + SNF) -> subtype s, position z;
     conditioning c = [z | onehot(s) | censoring rate | log(1 + T_max)]
  3. overlap weights w = a(1 - e) + (1 - a)e, e = cross-fitted L2 logistic
     propensity on covariates (+ subtype one-hot), clipped, mean 1
  4. one denoiser, two training masks per row (probability p_joint / 1 - p_joint):
       joint   : every token noised          -> learns p(x, a, T, delta | c), weight 1
       outcome : x and a clean (context)     -> learns p(T, delta | x, a, c), weight w
     plus lambda * weighted Breslow Cox loss of the arm heads eta_0, eta_1
     (covariate-only pass on noised covariates); feature dropout (<= 30% of
     covariates) on joint rows

sample(n, mode)
  positions on the subtype manifold: anchor patient, same-subtype partner,
  z = (1 - omega) z_i + omega z_j, omega ~ U(0, 0.5), subtype of the anchor
  mode "trial"         (Mode R, used for augmentation)
       joint pass -> keep covariates (decoded and re-encoded so every value is
       valid) -> treatment 1:1 by random permutation within each subtype ->
       outcome pass with covariates and treatment clamped -> time, event
  mode "observational" (Mode F, ablation: no target-trial sampling): one joint
       pass, treatment and outcome as generated (keeps the observed selection)
  Rows whose covariates a kNN classifier assigns to another subtype than
  intended are regenerated (up to `subtype_check_tries` times).
  Optional post-processing (syncare.postprocess, config.SYNCARE_POST): quantile
  mapping of the covariates within subtype and a subtype-specific survival
  outcome model, both fitted on the real training rows of the subtype.

variant "nosub" (ablation: no subtype layer): c carries only the censoring rate
and horizon, the propensity model has no subtype term, and Mode R randomises
1:1 over the whole sample.

Subtype source (hp "subtype_source"; SynCARE uses "receptor", config.SYNCARE_HP):
  "snf"       (the generator's default) the SNF clusters above
  "receptor"  the receptor-defined subtypes HR+/HER2-, HER2+, TNBC of the cohort
              (syncare/receptor.py; ds_cfg["receptor"] = {spec, derived}) replace the
              SNF clusters; the position z on the SNF manifold is kept as the continuous
              part of c.  The subtype check is the receptor rule itself (rows whose
              generated ER, PR and HER2 give another subtype are regenerated), and after
              the quantile mapping every row's receptor columns are set to the nearest
              pattern of its subtype (ReceptorRule.project), so the generated patients,
              their 1:1 trial arms and their outcomes all belong to the intended subtype.
"""
from __future__ import annotations

import time as _time

import numpy as np
import pandas as pd
import torch

from .model import (ROLE_CONTEXT, CosineDiffusion, SynCAREDenoiser, sample_with_context,
                    weighted_cox_loss)
from .schema import TabularSchema
from .subtypes import fit_subtype_layer

DEFAULT_HP = dict(
    d_model=64, n_layers=3, n_heads=4, diffusion_steps=200,
    train_steps=4000, batch_size=64, lr=2e-3, weight_decay=1e-4, grad_clip=1.0,
    lambda_cox=0.2, feature_dropout=0.30, cond_dropout=0.15, p_joint=0.5,
    guidance=1.0, interp_max=0.5,
    cond_dim=16, max_subtypes=6, k_subtypes=3,
    snf_k=20, snf_t=20, snf_views=3, cox_cutoff=0.10, cox_min_keep=20,
    weighting="overlap", ps_clip=(0.02, 0.98), ps_folds=5,
    subtype_check=True, subtype_check_tries=3, sample_chunk=1024,
)


# --------------------------------------------------------------------------- #
#  overlap weights                                                             #
# --------------------------------------------------------------------------- #
def overlap_weights(Z: np.ndarray, a: np.ndarray, clip=(0.02, 0.98), folds: int = 5,
                    seed: int = 0):
    """Overlap weights (Li, Morgan & Zaslavsky 2018) from a cross-fitted L2 logistic
    propensity model whose penalty is chosen by inner 3-fold cross-validation (log
    loss), so small cohorts with many covariates (DUKE) do not overfit.
    Returns (weights with mean 1, propensity, cross-fitted AUC)."""
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    a = np.asarray(a).astype(int)
    n1, n0 = int(a.sum()), int(len(a) - a.sum())
    k = min(folds, n1, n0)
    if k < 2:
        return np.ones(len(a)), np.full(len(a), a.mean()), float("nan")
    Z = StandardScaler().fit_transform(np.asarray(Z, float))
    Z = np.nan_to_num(Z)
    e = np.zeros(len(a))
    for fit, ev in StratifiedKFold(k, shuffle=True, random_state=seed).split(Z, a):
        if min(a[fit].sum(), len(fit) - a[fit].sum()) >= 6:
            lr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=3, scoring="neg_log_loss",
                                      max_iter=2000)
        else:
            lr = LogisticRegression(C=0.1, max_iter=2000)
        e[ev] = lr.fit(Z[fit], a[fit]).predict_proba(Z[ev])[:, 1]
    auc = float(roc_auc_score(a, e))
    e = np.clip(e, *clip)
    w = a * (1 - e) + (1 - a) * e
    return w / w.mean(), e, auc


# --------------------------------------------------------------------------- #
#  generator                                                                   #
# --------------------------------------------------------------------------- #
class SynCAREGenerator:
    def __init__(self, ds_cfg: dict, feat_cols, hp: dict | None = None, variant: str = "full",
                 device: str = "cpu", seed: int = 0, verbose: bool = False):
        if variant not in ("full", "nosub"):
            raise ValueError(f"unknown SynCARE variant {variant!r}")
        self.cfg = ds_cfg
        self.feat_cols = list(feat_cols)
        self.hp = {**DEFAULT_HP, **(hp or {})}
        self.variant = variant
        self.device = device
        self.seed = int(seed)
        self.verbose = verbose
        self.trt, self.tcol, self.ecol = ds_cfg["treatment_col"], ds_cfg["time_col"], ds_cfg["event_col"]
        self.diag = {"variant": variant}
        self.subtype_source = str(self.hp.get("subtype_source", "snf"))
        if self.subtype_source not in ("snf", "receptor"):
            raise ValueError(f"unknown subtype source {self.subtype_source!r} (snf or receptor)")
        self.rule = None

    def _receptor(self):
        """True for the receptor-subtype generator (a generator saved without the subtype_source
        attribute is an SNF one)."""
        return self.variant == "full" and getattr(self, "subtype_source", "snf") == "receptor"

    # ------------------------------------------------------------ helpers --
    def _conditioning(self, emb, labels):
        hp = self.hp
        n = len(labels)
        c_emb = np.zeros((n, hp["cond_dim"]))
        if emb is not None:
            d = min(hp["cond_dim"], emb.shape[1])
            c_emb[:, :d] = emb[:, :d]
        onehot = np.zeros((n, hp["max_subtypes"]))
        ok = np.asarray(labels) >= 0
        onehot[np.where(ok)[0], np.clip(np.asarray(labels)[ok], 0, hp["max_subtypes"] - 1)] = 1.0
        meta = np.tile([[self.censor_rate, np.log1p(self.t_max)]], (n, 1))
        return np.concatenate([c_emb, onehot, meta], axis=1).astype(np.float32)

    def _log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    # ---------------------------------------------------------------- fit --
    def fit(self, tr: pd.DataFrame) -> "SynCAREGenerator":
        hp, t_start = self.hp, _time.time()
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)

        nominal = self.cfg.get("nominal_cols", ())
        self.schema = TabularSchema(self.feat_cols, self.trt, self.tcol, self.ecol, nominal).fit(tr)
        X0 = self.schema.encode(tr)
        n, L = X0.shape
        nc = self.schema.n_cov_tokens
        time = np.clip(tr[self.tcol].values.astype(float), 1e-6, None)
        event = tr[self.ecol].values.astype(float)
        arm = (tr[self.trt].values.astype(float) > 0.5).astype(int)
        self.censor_rate = float(1 - event.mean())
        self.t_max = float(time.max())
        self.n_train = n
        self.real_treated_rate = float(arm.mean())

        # subtype layer
        if self._receptor():
            # receptor-defined subtypes (syncare/receptor.py) in place of the SNF clusters; the SNF
            # manifold position z stays the continuous conditioning (its k-means labels are not used)
            from .receptor import fit_receptor_rule
            rc = self.cfg.get("receptor") or {}
            self.rule = fit_receptor_rule(tr, self.cfg.get("subtype_cohort", self.cfg["name"]),
                                          rc.get("spec"), rc.get("derived", ()))
            self.layer = fit_subtype_layer(
                tr, self.feat_cols, self.tcol, self.ecol, snf_exclude=self.cfg.get("snf_exclude", ()),
                k_subtypes=hp["k_subtypes"], snf_k=hp["snf_k"], snf_t=hp["snf_t"],
                snf_views=hp["snf_views"], emb_dim=hp["cond_dim"], cox_cutoff=hp["cox_cutoff"],
                cox_min_keep=hp["cox_min_keep"], seed=self.seed)
            self.layer.labels = self.rule.train_codes.copy()
            self.layer.k_subtypes = self.rule.n_levels
            self.labels, self.emb = self.layer.labels, self.layer.emb
            if self.labels.max() >= hp["max_subtypes"]:
                raise ValueError(f"{self.rule.n_levels} receptor groups exceed max_subtypes = {hp['max_subtypes']}")
            C = self._conditioning(self.emb, self.labels)
            self.knn = None
            self.diag.update(subtype_source="receptor", subtype_sizes=self.rule.sizes(),
                             receptor=self.rule.describe(), snf_views=self.layer.n_views,
                             snf_neighbours=self.layer.snf_neighbours,
                             snf_cols=self.layer.kept_cols, n_snf_candidates=len(self.layer.cols))
        elif self.variant == "full":
            self.layer = fit_subtype_layer(
                tr, self.feat_cols, self.tcol, self.ecol, snf_exclude=self.cfg.get("snf_exclude", ()),
                k_subtypes=hp["k_subtypes"], snf_k=hp["snf_k"], snf_t=hp["snf_t"],
                snf_views=hp["snf_views"], emb_dim=hp["cond_dim"], cox_cutoff=hp["cox_cutoff"],
                cox_min_keep=hp["cox_min_keep"], seed=self.seed)
            self.labels, self.emb = self.layer.labels, self.layer.emb
            C = self._conditioning(self.emb, self.labels)
            from sklearn.neighbors import KNeighborsClassifier
            k_nn = int(max(3, min(15, np.bincount(self.labels).min())))
            self.knn = KNeighborsClassifier(n_neighbors=k_nn).fit(self.layer.transform(tr), self.labels)
            self.diag.update(subtype_sizes=self.layer.sizes(), snf_views=self.layer.n_views,
                             snf_neighbours=self.layer.snf_neighbours,
                             snf_cols=self.layer.kept_cols, n_snf_candidates=len(self.layer.cols))
        else:
            self.layer, self.knn = None, None
            self.labels, self.emb = np.full(n, -1), None
            C = self._conditioning(None, self.labels)

        # overlap weights for the outcome loss and the Cox heads
        if hp["weighting"] == "overlap":
            Z = X0[:, :nc]
            if self._receptor():
                Z = np.hstack([Z, np.eye(self.rule.n_levels)[self.labels]])
            elif self.variant == "full":
                Z = np.hstack([Z, np.eye(hp["k_subtypes"])[self.labels]])
            w, _, auc = overlap_weights(Z, arm, clip=hp["ps_clip"], folds=hp["ps_folds"], seed=self.seed)
        else:
            w, auc = np.ones(n), float("nan")
        self.diag.update(ps_auc_crossfit=auc, weight_ess_frac=float(w.sum() ** 2 / (w ** 2).sum() / n),
                         weight_min=float(w.min()), weight_max=float(w.max()))

        # model
        dev = self.device
        self.model = SynCAREDenoiser(L, d_model=hp["d_model"], n_layers=hp["n_layers"],
                                    n_heads=hp["n_heads"], cond_dim=hp["cond_dim"],
                                    max_subtypes=hp["max_subtypes"]).to(dev)
        self.diffusion = CosineDiffusion(hp["diffusion_steps"], device=dev)
        self.var_ids = torch.arange(L, device=dev)
        self.types = torch.as_tensor(self.schema.types, device=dev)
        X0_t = torch.as_tensor(X0, dtype=torch.float32, device=dev)
        C_t = torch.as_tensor(C, dtype=torch.float32, device=dev)

        # covariate groups (all tokens of one column) for feature dropout
        groups = [np.asarray(p) for p in self.schema._pos.values()]
        G = len(groups)
        M = np.zeros((G, L), dtype=np.float32)
        for g, p in enumerate(groups):
            M[g, p] = 1.0

        opt = torch.optim.AdamW(self.model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        steps = int(hp["train_steps"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        bs = int(min(hp["batch_size"], n))
        hist = []
        self.model.train()
        for step in range(steps):
            idx = rng.choice(n, size=bs, replace=False)
            x0, c = X0_t[idx], C_t[idx].clone()
            if hp["cond_dropout"] > 0:
                keep = torch.as_tensor(rng.random(bs) >= hp["cond_dropout"], device=dev)
                c = c * keep.float()[:, None]
            joint = rng.random(bs) < hp["p_joint"]
            roles = np.zeros((bs, L), dtype=np.int64)
            roles[~joint, :nc + 1] = ROLE_CONTEXT              # covariates + treatment
            pad = np.zeros((bs, L), dtype=bool)
            if hp["feature_dropout"] > 0 and G > 6 and joint.any():
                n_drop = np.floor(G * rng.uniform(0, hp["feature_dropout"], bs)).astype(int)
                n_drop = np.minimum(n_drop, G - 5) * joint
                rank = np.argsort(np.argsort(rng.random((bs, G)), axis=1), axis=1)
                pad = ((rank < n_drop[:, None]).astype(np.float32) @ M) > 0
            roles_t = torch.as_tensor(roles, device=dev)
            pad_t = torch.as_tensor(pad, device=dev)
            t = torch.randint(0, self.diffusion.T, (bs,), device=dev)
            noise = torch.randn_like(x0)
            x_in = torch.where(roles_t == ROLE_CONTEXT, x0, self.diffusion.q_sample(x0, t, noise))
            eps = self.model(x_in, self.var_ids, self.types, roles_t, t, c,
                             pad=pad_t if pad.any() else None)
            tgt = ((roles_t != ROLE_CONTEXT) & ~pad_t).float()
            se = (((eps - noise) ** 2) * tgt).sum(1) / tgt.sum(1).clamp_min(1.0)
            jt = torch.as_tensor(joint, device=dev)
            l_joint = se[jt].mean() if joint.any() else se.sum() * 0
            if (~joint).any():
                wo = torch.as_tensor(w[idx][~joint], dtype=torch.float32, device=dev)
                l_out = (wo * se[~jt]).sum() / wo.sum()
            else:
                l_out = se.sum() * 0
            loss = l_joint + l_out
            l_cox = torch.zeros((), device=dev)
            if hp["lambda_cox"] > 0:
                t_c = torch.randint(0, self.diffusion.T, (bs,), device=dev)
                x_c = self.diffusion.q_sample(x0[:, :nc], t_c, torch.randn_like(x0[:, :nc]))
                eta = self.model.risk(x_c, self.var_ids[:nc], self.types[:nc], t_c, c)
                parts = []
                for a in (0, 1):
                    m = arm[idx] == a
                    if m.sum() >= 3 and event[idx][m].sum() >= 2:
                        mt = torch.as_tensor(m, device=dev)
                        parts.append(weighted_cox_loss(eta[mt, a], time[idx][m], event[idx][m], w[idx][m]))
                if parts:
                    l_cox = torch.stack(parts).mean()
                    loss = loss + hp["lambda_cox"] * l_cox
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), hp["grad_clip"])
            opt.step()
            sched.step()
            hist.append((float(l_joint.detach()), float(l_out.detach()), float(l_cox.detach())))
            if self.verbose and (step + 1) % max(1, steps // 5) == 0:
                h = np.mean(hist[-200:], axis=0)
                self._log(f"      step {step + 1:5d}  joint {h[0]:.4f}  outcome {h[1]:.4f}  cox {h[2]:.4f}")
        h = np.mean(hist[-200:], axis=0) if hist else (np.nan, np.nan, np.nan)
        self.diag.update(train_steps=steps, loss_joint=float(h[0]), loss_outcome=float(h[1]),
                         loss_cox=float(h[2]), n_tokens=L, n_cov_tokens=nc,
                         schema=self.schema.describe(), fit_seconds=round(_time.time() - t_start, 1))
        self.model.eval()
        return self

    # ------------------------------------------------------------- sample --
    def _anchors(self, n, rng):
        """Conditioning for n new patients and their intended subtypes."""
        if self.variant != "full":
            lab = np.full(n, -1)
            return self._conditioning(None, lab), lab
        picks = rng.integers(0, self.n_train, size=n)
        lab = self.labels[picks].copy()
        emb = self.emb[picks].copy()
        for s in np.unique(lab):
            rows = np.where(lab == s)[0]
            members = np.where(self.labels == s)[0]
            partners = rng.choice(members, size=len(rows))
            om = rng.uniform(0.0, self.hp["interp_max"], size=len(rows))[:, None]
            emb[rows] = (1 - om) * emb[rows] + om * self.emb[partners]
        return self._conditioning(emb, lab), lab

    def _pass(self, cond, context=None, n_ctx=0):
        """One reverse pass over `cond` rows (chunked).  The first n_ctx tokens are
        clamped to `context` when n_ctx > 0."""
        L, dev, out = self.schema.n_tokens, self.device, []
        ch = int(self.hp["sample_chunk"])
        for s in range(0, len(cond), ch):
            c = torch.as_tensor(cond[s:s + ch], dtype=torch.float32, device=dev)
            if n_ctx:
                ctx = torch.zeros((len(c), L), device=dev)
                ctx[:, :n_ctx] = torch.as_tensor(context[s:s + ch], dtype=torch.float32, device=dev)
                mask = torch.zeros((len(c), L), dtype=torch.bool, device=dev)
                mask[:, :n_ctx] = True
            else:
                ctx = mask = None
            out.append(sample_with_context(self.model, self.diffusion, L, self.var_ids, self.types, c,
                                           context=ctx, ctx_mask=mask, guidance=self.hp["guidance"],
                                           device=dev).numpy())
        return np.concatenate(out, axis=0)

    def _subtype_of(self, cov, lab):
        """Subtype of decoded covariate rows: the receptor rule (receptor source; rows intended for
        the 'unknown' receptor group are not checked) or the kNN classifier on the SNF layer (SNF
        source)."""
        if self._receptor():
            from .receptor import UNKNOWN
            return np.where(np.asarray(lab) >= UNKNOWN, lab, self.rule.codes(cov))
        return self.knn.predict(self.layer.transform(cov))

    def _joint_with_check(self, cond, lab):
        """Joint pass; regenerate rows whose covariates fall in another subtype."""
        tok = self._pass(cond)
        if self.variant != "full" or not self.hp["subtype_check"]:
            return tok, float("nan"), float("nan")
        nc = self.schema.n_cov_tokens
        pred = self._subtype_of(self.schema.decode_covariates(tok[:, :nc]), lab)
        bad = pred != lab
        first = float(bad.mean())
        for _ in range(int(self.hp["subtype_check_tries"])):
            if not bad.any():
                break
            idx = np.where(bad)[0]
            new = self._pass(cond[idx])
            p_new = self._subtype_of(self.schema.decode_covariates(new[:, :nc]), lab[idx])
            ok = p_new == lab[idx]
            tok[idx[ok]] = new[ok]
            bad[idx[ok]] = False
        return tok, first, float(bad.mean())

    def _consistent(self, cov, lab):
        """Receptor source: receptor columns (and the columns derived from them) of every row set to
        its intended subtype (ReceptorRule.project).  Returns (covariates, share of rows changed)."""
        if not self._receptor():
            return cov, float("nan")
        return self.rule.project(cov, lab)

    def sample(self, n: int, mode: str = "trial", seed: int = 0, post=None) -> pd.DataFrame:
        """`post`: optional syncare.postprocess.PostProcessor (quantile mapping of the
        covariates within subtype; subtype-specific outcome model).  In Mode R the
        covariates are mapped before the outcome pass, so the outcome pass sees them."""
        if mode not in ("trial", "observational"):
            raise ValueError(f"mode must be 'trial' or 'observational', not {mode!r}")
        t0 = _time.time()
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[] if self.device == "cpu" else None):
            torch.manual_seed(seed)
            cond, lab = self._anchors(n, rng)
            tok, mis0, mis1 = self._joint_with_check(cond, lab)
            nc = self.schema.n_cov_tokens
            proj = float("nan")
            if mode == "observational":
                df = self.schema.decode(tok)
                if post is not None:
                    df[self.feat_cols] = post.covariates(df[self.feat_cols], lab, seed=seed)
                if self._receptor():                                  # receptors of the intended subtype
                    cov, proj = self._consistent(df[self.feat_cols], lab)
                    df[self.feat_cols] = cov
            else:
                cov = self.schema.decode_covariates(tok[:, :nc])
                if post is not None:
                    cov = post.covariates(cov, lab, seed=seed)
                if self._receptor():                                  # before the arms and outcomes
                    cov, proj = self._consistent(cov, lab)
                cov_tok = self.schema.encode_covariates(cov)          # valid values only
                arm = np.zeros(n, dtype=int)
                for s in np.unique(lab):                              # 1:1 within subtype
                    rows = np.where(lab == s)[0]
                    a = np.resize([0, 1], len(rows))
                    arm[rows] = rng.permutation(a)
                ctx = np.hstack([cov_tok, np.where(arm == 1, 1.0, -1.0)[:, None]])
                out = self._pass(cond, context=ctx, n_ctx=nc + 1)
                df = cov
                df[self.trt] = arm
                df[self.tcol] = self.schema.decode_time(out[:, self.schema.time_idx])
                df[self.ecol] = (out[:, self.schema.event_idx] > 0).astype(int)
        if post is not None:
            df = post.outcome(df, lab, mode, seed=seed)
        df["_subtype"] = lab
        self.diag.setdefault("sampling", {})[f"{mode}_{n}"] = dict(
            seconds=round(_time.time() - t0, 1), subtype_mismatch_first=mis0,
            subtype_mismatch_final=mis1, treated_rate=float(df[self.trt].mean()),
            event_rate=float(df[self.ecol].mean()))
        if self._receptor():
            # share of rows whose receptor columns were moved to their subtype after the quantile
            # mapping, and a check that every row now carries its intended subtype
            left = int(np.sum((self.rule.codes(df) != lab) & (lab < self.rule.n_levels) & (lab < 3)))
            self.diag["sampling"][f"{mode}_{n}"].update(receptor_projected=proj, receptor_mismatch_left=left)
            if left:
                raise RuntimeError(f"{left} synthetic rows do not carry their intended receptor subtype")
        return df
