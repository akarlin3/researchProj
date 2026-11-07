"""Minos-style label-free deployment-validity monitor for conformal IVIM.

Reuses the *concept* from **projMinos** (Minos-Core v3: a label-free validity
monitor that flags when a loss / conformal calibration has gone STALE under
distribution shift, using observable statistics alone). Minos contributes two
detector families; this mirrors both:

  * **Family 1 -- summary-space Mahalanobis** (Minos ``MahalanobisDetector``):
    fit the calibration distribution of observable summary features, score test
    points by their Mahalanobis distance to it.
  * **Family 2 -- signal-space residual conformal** (Minos
    ``ResidualConformalDetector``): fit the calibration distribution of
    model-fit residual norms, score test points against it.

The monitor is LABEL-FREE: it never sees ground-truth parameters, only the
signal and the model's own fit residual -- exactly what is observable in vivo.
It fires when an aggregate drift score exceeds a calibration-derived null
threshold (false-positive-rate controlled on held-out cal/cal subsamples).

By construction it is BLIND to a shift that leaves observable statistics
unchanged: a within-distribution latent-axis failure (the Gauge 03 high-D*
conditional-coverage gap, where calibration and test are exchangeable in X)
produces no observable drift, so the monitor cannot fire. That is the same
observable-vs-hidden split that gives Minos v3 its AUC=1.0 (observable shift) /
AUC=0.5 (hidden shift) signature -- and the recurring thesis wall.

Reference: projMinos, Minos-Core v3 (label-free validity monitor under shift);
its two detector families live in ``sibyl/detectors/``.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


class DeploymentMonitor:
    """Label-free observable drift monitor (two Minos detector families).

    Fit on calibration observables (features + fit-residual norms); evaluate on a
    test set to obtain, per family, a per-voxel OOD score (for the ID-vs-shift
    AUC, the Minos signature) and an FPR-controlled set-level fire decision.
    """

    def __init__(self, fpr=0.05, n_null=400, null_subsample=None, seed=0):
        self.fpr = float(fpr)
        self.n_null = int(n_null)
        self.null_subsample = null_subsample
        self.seed = int(seed)

    # ---- fit on calibration observables ------------------------------------
    def fit(self, cal_feat, cal_resid):
        cal_feat = np.atleast_2d(np.asarray(cal_feat, dtype=float))
        cal_resid = np.asarray(cal_resid, dtype=float).ravel()
        self.mu_ = cal_feat.mean(0)
        self.sd_ = cal_feat.std(0) + 1e-12
        Z = (cal_feat - self.mu_) / self.sd_
        cov = np.cov(Z, rowvar=False)
        cov = np.atleast_2d(cov) + np.eye(Z.shape[1]) * 1e-6
        self.inv_cov_ = np.linalg.inv(cov)
        self.cal_feat_ = cal_feat
        self.cal_resid_ = np.sort(cal_resid)
        # per-voxel ID scores (used as the null pool + the AUC negatives)
        self.cal_maha_ = self._maha(cal_feat)
        self.cal_resid_score_ = cal_resid
        self.cal_std_resid_ = self._std_resid(cal_feat, cal_resid)
        self.Z_cal_ = Z
        # FPR-controlled null thresholds on the set-level statistic
        m = self.null_subsample or min(2000, cal_feat.shape[0])
        self.thr_maha_ = self._null_threshold(self.cal_maha_, m)
        self.thr_resid_ = self._null_threshold(self.cal_resid_score_, m)
        self.thr_std_resid_ = self._null_threshold(self.cal_std_resid_, m)
        return self

    def _maha(self, feat):
        Z = (np.atleast_2d(np.asarray(feat, dtype=float)) - self.mu_) / self.sd_
        d = np.einsum("ni,ij,nj->n", Z, self.inv_cov_, Z)
        return np.sqrt(np.maximum(d, 0.0))

    @staticmethod
    def _std_resid(feat, resid):
        """Noise-standardized NLLS residual ||S - S_hat||_2 / sigma_hat when log(sigma_hat) is last column."""
        feat = np.atleast_2d(np.asarray(feat, dtype=float))
        resid = np.asarray(resid, dtype=float).ravel()
        if feat.shape[1] >= 9:
            sigma_hat = np.exp(np.clip(feat[:, -1], -20.0, 20.0))
            return resid / np.clip(sigma_hat, 1e-6, None)
        return resid.copy()

    def _null_threshold(self, id_scores, m):
        """Upper (1-fpr) quantile of the set mean over random cal subsamples."""
        rng = np.random.default_rng(self.seed)
        n = id_scores.size
        m = min(m, n)
        stats = np.empty(self.n_null)
        for k in range(self.n_null):
            idx = rng.choice(n, size=m, replace=False)
            stats[k] = float(np.mean(id_scores[idx]))
        return float(np.quantile(stats, 1.0 - self.fpr))

    def _two_sample_batch_stats(self, id_scores, test_scores, two_sided=False):
        """Two-sample batch mean comparison (calibrated via permutation/bootstrap at alpha=fpr)."""
        from scipy.stats import norm
        id_s = np.asarray(id_scores, dtype=float).ravel()
        te_s = np.asarray(test_scores, dtype=float).ravel()
        n_cal, n_test = id_s.size, te_s.size
        mu_cal = float(np.mean(id_s))
        sd_cal = float(np.std(id_s)) + 1e-12
        stat = float(np.mean(te_s))
        se = float(np.sqrt(sd_cal ** 2 / n_cal + ( float(np.var(te_s)) + 1e-12 ) / n_test))
        se_null = sd_cal * float(np.sqrt(1.0 / n_cal + 1.0 / n_test))
        z = (stat - mu_cal) / se_null
        z_welch = (stat - mu_cal) / se
        # Bootstrap/permutation calibrated threshold at batch size n_test
        rng = np.random.default_rng(self.seed + 17)
        scale = float(np.sqrt(1.0 + n_test / n_cal))
        boot_means = np.empty(self.n_null)
        for k in range(self.n_null):
            idx = rng.choice(n_cal, size=n_test, replace=True)
            boot_means[k] = mu_cal + scale * (float(np.mean(id_s[idx])) - mu_cal)
        if two_sided:
            thr_boot = float(mu_cal + np.quantile(np.abs(boot_means - mu_cal), 1.0 - self.fpr))
            p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
        else:
            thr_boot = float(np.quantile(boot_means, 1.0 - self.fpr))
            p_val = float(1.0 - norm.cdf(z))
        return {
            "mu_cal": mu_cal,
            "sd_cal": sd_cal,
            "thr_boot": thr_boot,
            "z_score": float(z),
            "z_welch": float(z_welch),
            "p_value": p_val,
        }

    # ---- evaluate a test set -----------------------------------------------
    def evaluate(self, test_feat, test_resid):
        """Per-family OOD score, set statistic, threshold, and fire decision.

        ``auc`` separates calibration (ID) from test voxels by the per-voxel
        score: ~1.0 when the shift is observable, ~0.5 when it is hidden.
        Also reports two-sample batch test statistics (batch z-score, p-value,
        Hotelling T^2 in feature space, and noise-standardized NLLS residual test)
        to distinguish single-voxel ROC-AUC from batch aggregate detection power.
        """
        from scipy.stats import chi2
        test_feat = np.atleast_2d(np.asarray(test_feat, dtype=float))
        test_maha = self._maha(test_feat)
        test_resid = np.asarray(test_resid, dtype=float).ravel()
        test_std_resid = self._std_resid(test_feat, test_resid)
        out = {}
        for fam, idsc, tsc, thr in (
            ("maha", self.cal_maha_, test_maha, self.thr_maha_),
            ("resid", self.cal_resid_score_, test_resid, self.thr_resid_),
        ):
            stat = float(np.mean(tsc))
            bstats = self._two_sample_batch_stats(idsc, tsc, two_sided=False)
            out[fam] = {
                "stat": stat,
                "threshold": thr,
                "fires": bool(stat > thr),
                "auc": _safe_auc(idsc, tsc),
                "score_test": tsc,
                "thr_boot": bstats["thr_boot"],
                "z_score": bstats["z_score"],
                "p_value": bstats["p_value"],
            }
        # Multivariate two-sample feature-mean Hotelling T^2 (Family 1 batch score test)
        n_cal, n_test = self.cal_feat_.shape[0], test_feat.shape[0]
        p_dim = self.cal_feat_.shape[1]
        Z_test = (test_feat - self.mu_) / self.sd_
        z_diff = Z_test.mean(0) - self.Z_cal_.mean(0)
        t2_stat = float((n_cal * n_test / (n_cal + n_test)) * (z_diff @ self.inv_cov_ @ z_diff))
        t2_thr = float(chi2.ppf(1.0 - self.fpr, p_dim))
        t2_p = float(1.0 - chi2.cdf(t2_stat, p_dim))
        out["maha"]["hotelling_t2"] = t2_stat
        out["maha"]["hotelling_thr"] = t2_thr
        out["maha"]["hotelling_p"] = t2_p

        # Noise-standardized Family-2 NLLS residual batch statistic ||S - S_hat||_2 / sigma_hat
        sres_bstats = self._two_sample_batch_stats(
            self.cal_std_resid_, test_std_resid, two_sided=True)
        out["resid"]["std_stat"] = float(np.mean(test_std_resid))
        out["resid"]["std_mu_cal"] = sres_bstats["mu_cal"]
        out["resid"]["std_thr_boot"] = sres_bstats["thr_boot"]
        out["resid"]["std_z_score"] = sres_bstats["z_score"]
        out["resid"]["std_p_value"] = sres_bstats["p_value"]
        out["resid"]["std_auc"] = _safe_auc(self.cal_std_resid_, test_std_resid)

        out["fires"] = out["maha"]["fires"] or out["resid"]["fires"]
        out["auc"] = max(out["maha"]["auc"], out["resid"]["auc"])
        return out

    def power_by_sample_size(self, test_feat, test_resid,
                             sample_sizes=(100, 500, 1000, 2500, 3000),
                             is_control=False):
        """Two-sample batch detection power at alpha = self.fpr across sample sizes N.

        Evaluates power of:
          * Family 1 (summary-space Mahalanobis batch mean & Hotelling T^2 score test),
          * Family 2 (signal-space NLLS residual conformal & noise-standardized residual),
          * Combined monitor (Family 1 OR Family 2),
        at false-positive rate alpha_monitor = self.fpr calibrated on the calibration split.
        """
        from scipy.stats import norm, chi2, ncx2
        test_feat = np.atleast_2d(np.asarray(test_feat, dtype=float))
        test_resid = np.asarray(test_resid, dtype=float).ravel()
        test_maha = self._maha(test_feat)
        test_sres = self._std_resid(test_feat, test_resid)

        n_cal = self.cal_feat_.shape[0]
        n_pool = test_feat.shape[0]
        p_dim = self.cal_feat_.shape[1]

        mu_maha, sd_maha = float(self.cal_maha_.mean()), float(self.cal_maha_.std()) + 1e-12
        mu_res, sd_res = float(self.cal_resid_score_.mean()), float(self.cal_resid_score_.std()) + 1e-12
        mu_sres, sd_sres = float(self.cal_std_resid_.mean()), float(self.cal_std_resid_.std()) + 1e-12

        if is_control:
            delta_maha = 0.0
            mahal_sq_mean = 0.0
            delta_res = 0.0
            delta_sres = 0.0
        else:
            delta_maha = max(0.0, float(test_maha.mean()) - mu_maha)
            Z_test = (test_feat - self.mu_) / self.sd_
            zm = Z_test.mean(0) - self.Z_cal_.mean(0)
            mahal_sq_mean = max(0.0, float(zm @ self.inv_cov_ @ zm) - float(p_dim) / n_pool)
            delta_res = max(0.0, float(test_resid.mean()) - mu_res)
            delta_sres = abs(float(test_sres.mean()) - mu_sres)

        z_crit_1 = float(norm.ppf(1.0 - self.fpr))
        z_crit_2 = float(norm.ppf(1.0 - self.fpr / 2.0))
        t2_crit = float(chi2.ppf(1.0 - self.fpr, p_dim))

        out = {}
        for N in sample_sizes:
            N = int(N)
            se_factor = float(np.sqrt(1.0 / N + 1.0 / n_cal))
            z_m = delta_maha / (sd_maha * se_factor)
            p_maha = float(1.0 - norm.cdf(z_crit_1 - z_m))
            nc = (n_cal * N / (n_cal + N)) * mahal_sq_mean
            p_t2 = float(1.0 - ncx2.cdf(t2_crit, p_dim, nc))
            p_fam1 = max(p_maha, p_t2)

            z_r = delta_res / (sd_res * se_factor)
            p_res_raw = float(1.0 - norm.cdf(z_crit_1 - z_r))
            z_sr = delta_sres / (sd_sres * se_factor)
            p_res_std = float(1.0 - norm.cdf(z_crit_2 - z_sr) + norm.cdf(-z_crit_2 - z_sr))
            p_fam2 = max(p_res_raw, p_res_std)

            p_comb = float(1.0 - (1.0 - p_fam1) * (1.0 - p_fam2))
            out[N] = {
                "power_maha": p_maha,
                "power_t2": p_t2,
                "power_fam1": p_fam1,
                "power_resid_raw": p_res_raw,
                "power_resid_std": p_res_std,
                "power_fam2": p_fam2,
                "power_combined": p_comb,
            }
        return out


def _safe_auc(id_scores, ood_scores):
    """AUC of ID (negatives) vs OOD (positives) using the per-voxel score."""
    id_scores = np.asarray(id_scores, dtype=float)
    ood_scores = np.asarray(ood_scores, dtype=float)
    y = np.concatenate([np.zeros(id_scores.size), np.ones(ood_scores.size)])
    s = np.concatenate([id_scores, ood_scores])
    if not np.isfinite(s).all() or np.unique(s).size < 2:
        return 0.5
    return float(roc_auc_score(y, s))
