"""Cross-fitted Mixed-Effects (REML & Nonlinear MERF) double residualization for EMM.

Implements:
  1. Exact, fast REML random-intercept linear mixed model (y ~ Z + (1 | G))
     using Sherman-Morrison block inversion over groups.
  2. Nonlinear Mixed-Effects (MERF / GPBoost-style) nuisance models:
       - 'reml_rf': alternating RandomForest fixed effects + REML random intercepts
       - 'reml_gbr': alternating HistGradientBoosting fixed effects + REML random intercepts
  3. Exact 1D profile REML random-slope variance estimator (0 + x_tilde | G)
     via closed-form rank-1 Sherman-Morrison inversion per group.
  4. Stratified K-fold cross-fitting of BOTH nuisance models m_X(Z, G) and m_Y(Z, G).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import SplineTransformer


NuisanceModelType = Literal["reml_linear", "reml_spline", "reml_rf", "reml_gbr"]


@dataclass
class REMLRandomInterceptFit:
    """Fitted random-intercept linear mixed model: y = Z beta + u_g + e."""

    beta: np.ndarray
    random_intercepts: Dict
    sigma_u2: float
    sigma_e2: float
    theta: float
    ridge: float = 1e-6

    def predict(
        self,
        Z: Optional[np.ndarray],
        groups: Optional[np.ndarray],
        include_random: bool = True,
    ) -> np.ndarray:
        n = len(groups) if groups is not None else len(Z)
        Xd = _design_matrix(Z, n)
        pred = Xd @ self.beta
        if include_random and groups is not None:
            u = np.array([self.random_intercepts.get(g, 0.0) for g in groups], dtype=np.float64)
            pred = pred + u
        return pred


@dataclass
class SplineREMLNuisanceFit:
    """Penalized Cubic B-Spline GAMM + Exact REML random intercepts."""

    spline: Optional[SplineTransformer]
    reml_fit: REMLRandomInterceptFit

    def predict(
        self,
        Z: Optional[np.ndarray],
        groups: Optional[np.ndarray],
        include_random: bool = True,
    ) -> np.ndarray:
        if self.spline is not None and Z is not None and Z.shape[1] > 0:
            Z_sp = self.spline.transform(Z)
        else:
            Z_sp = None
        return self.reml_fit.predict(Z_sp, groups, include_random=include_random)


def fit_spline_reml_nuisance(
    y: np.ndarray,
    Z: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    n_knots: int = 6,
    degree: int = 3,
    ridge: float = 1e-2,
) -> SplineREMLNuisanceFit:
    """Fit penalized cubic B-spline additive fixed effects + exact REML random intercepts."""
    if Z is None or np.asarray(Z).size == 0:
        return SplineREMLNuisanceFit(None, fit_reml_random_intercept(y, None, groups, ridge=ridge))
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)
    sp = SplineTransformer(
        n_knots=n_knots,
        degree=degree,
        knots="quantile",
        extrapolation="linear",
        include_bias=False,
    )
    Z_sp = sp.fit_transform(Z_arr)
    reml = fit_reml_random_intercept(y, Z_sp, groups, ridge=ridge)
    return SplineREMLNuisanceFit(spline=sp, reml_fit=reml)


@dataclass
class MERFNuisanceFit:
    """Alternating nonlinear fixed-effect tree learner + REML random intercepts."""

    tree_model: object
    reml_fit: REMLRandomInterceptFit

    def predict(
        self,
        Z: Optional[np.ndarray],
        groups: Optional[np.ndarray],
        include_random: bool = True,
    ) -> np.ndarray:
        n = len(groups) if groups is not None else len(Z)
        if self.tree_model is not None and Z is not None and Z.shape[1] > 0:
            f_hat = np.asarray(self.tree_model.predict(Z), dtype=np.float64)
        else:
            f_hat = np.zeros(n, dtype=np.float64)
        re_pred = self.reml_fit.predict(None, groups, include_random=include_random)
        return f_hat + re_pred


def _design_matrix(Z: Optional[np.ndarray], n: int) -> np.ndarray:
    ones = np.ones((n, 1), dtype=np.float64)
    if Z is None:
        return ones
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)
    if Z_arr.shape[1] == 0:
        return ones
    return np.hstack([ones, Z_arr])


def fit_reml_random_intercept(
    y: np.ndarray,
    Z: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    ridge: float = 1e-6,
) -> REMLRandomInterceptFit:
    """Exact REML solver for y = [1, Z] beta + u_g + eps via 1D profile likelihood."""
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(y)
    X = _design_matrix(Z, n)
    p = X.shape[1]

    pen = np.eye(p, dtype=np.float64) * ridge
    pen[0, 0] = 0.0

    if groups is None or len(np.unique(groups)) <= 1:
        beta = np.linalg.solve(X.T @ X + pen, X.T @ y)
        resid = y - X @ beta
        sigma_e2 = float(np.sum(resid ** 2) / max(n - p, 1))
        return REMLRandomInterceptFit(
            beta=beta,
            random_intercepts={},
            sigma_u2=0.0,
            sigma_e2=sigma_e2,
            theta=0.0,
            ridge=ridge,
        )

    uniq_g, inv = np.unique(groups, return_inverse=True)
    K = len(uniq_g)
    counts = np.bincount(inv).astype(np.float64)

    X_g = np.zeros((K, p), dtype=np.float64)
    np.add.at(X_g, inv, X)
    y_g = np.bincount(inv, weights=y, minlength=K)

    XtX_raw = X.T @ X
    Xty_raw = X.T @ y
    yty_raw = float(y @ y)

    def _solve_given_theta(theta: float) -> Tuple[np.ndarray, float, float, float]:
        denom = 1.0 + counts * theta
        c = theta / denom
        XtViX = XtX_raw - (X_g.T * c) @ X_g + pen
        XtViy = Xty_raw - X_g.T @ (c * y_g)
        beta = np.linalg.solve(XtViX, XtViy)

        r_g = y_g - X_g @ beta
        rtr = yty_raw - 2.0 * float(beta @ Xty_raw) + float(beta @ (XtX_raw @ beta))
        quad = max(rtr - float(np.sum(c * (r_g ** 2))), 1e-12)

        logdet_V = float(np.sum(np.log(denom)))
        sign, logdet_XtViX = np.linalg.slogdet(XtViX)
        if sign <= 0:
            return beta, quad, np.inf, 1e-12

        dof = max(n - p, 1)
        sigma_e2 = quad / dof
        neg2ll = logdet_V + logdet_XtViX + dof * np.log(sigma_e2)
        return beta, quad, neg2ll, sigma_e2

    _, _, ll0, _ = _solve_given_theta(0.0)
    res = minimize_scalar(
        lambda log_th: _solve_given_theta(np.exp(log_th))[2],
        bounds=(-12.0, 12.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    theta_opt = float(np.exp(res.x)) if res.fun < ll0 else 0.0
    beta, _, _, sigma_e2 = _solve_given_theta(theta_opt)
    sigma_u2 = theta_opt * sigma_e2

    r_g = y_g - X_g @ beta
    u_hat = (theta_opt / (1.0 + counts * theta_opt)) * r_g
    random_intercepts = {uniq_g[k]: float(u_hat[k]) for k in range(K)}

    return REMLRandomInterceptFit(
        beta=beta,
        random_intercepts=random_intercepts,
        sigma_u2=sigma_u2,
        sigma_e2=sigma_e2,
        theta=theta_opt,
        ridge=ridge,
    )


def fit_merf_nuisance(
    y: np.ndarray,
    Z: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    learner: Literal["rf", "gbr"] = "gbr",
    n_iter: int = 2,
    random_state: int = 42,
) -> MERFNuisanceFit:
    """MERF / GPBoost-style alternating nonlinear fixed effects + REML random intercepts."""
    y = np.asarray(y, dtype=np.float64).ravel()
    if Z is None or np.asarray(Z).size == 0:
        reml = fit_reml_random_intercept(y, None, groups)
        return MERFNuisanceFit(tree_model=None, reml_fit=reml)

    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)

    u_cur = np.zeros(len(y), dtype=np.float64)
    tree = None
    reml = fit_reml_random_intercept(y, None, groups)

    for it in range(n_iter):
        y_adj = y - u_cur
        if learner == "rf":
            tree = RandomForestRegressor(
                n_estimators=30,
                max_depth=6,
                min_samples_leaf=max(5, len(y) // 80),
                random_state=random_state + it,
                n_jobs=1,
            )
        else:
            tree = HistGradientBoostingRegressor(
                max_iter=35,
                max_depth=4,
                min_samples_leaf=max(8, len(y) // 60),
                learning_rate=0.10,
                l2_regularization=1.0,
                random_state=random_state + it,
            )
        tree.fit(Z_arr, y_adj)
        f_hat = tree.predict(Z_arr)
        reml = fit_reml_random_intercept(y - f_hat, None, groups)
        u_cur = reml.predict(None, groups, include_random=True)

    return MERFNuisanceFit(tree_model=tree, reml_fit=reml)


def estimate_random_slope_reml(
    x_tilde: np.ndarray,
    y_tilde: np.ndarray,
    groups: Optional[np.ndarray],
) -> Tuple[float, float, float, Dict]:
    """Exact 1D profile REML for y_tilde = (beta_0 + u_g) * x_tilde + eps, u_g ~ N(0, tau^2).

    Inside each group g, V_g = I_{n_g} + theta * x_g x_g^T (rank-1 update),
    which inverts in closed form via Sherman-Morrison:
      V_g^{-1} = I - (theta / (1 + theta * S_{xx,g})) x_g x_g^T
      log |V_g| = log(1 + theta * S_{xx,g}).

    Returns (tau2_reml, sigma_e2_reml, beta_reml, empirical_group_slopes).
    """
    x = np.asarray(x_tilde, dtype=np.float64).ravel()
    y = np.asarray(y_tilde, dtype=np.float64).ravel()
    n = len(x)
    sxx_all = float(x @ x)
    beta_ols = float((x @ y) / max(sxx_all, 1e-12))
    resid_ols = y - beta_ols * x
    se2_ols = float((resid_ols @ resid_ols) / max(n - 1, 1))

    if groups is None:
        return 0.0, se2_ols, beta_ols, {}

    uniq_g, inv = np.unique(groups, return_inverse=True)
    K = len(uniq_g)
    if K < 2:
        return 0.0, se2_ols, beta_ols, {}

    sxx_g = np.bincount(inv, weights=x * x, minlength=K)
    sxy_g = np.bincount(inv, weights=x * y, minlength=K)
    syy_all = float(y @ y)
    sxy_all = float(x @ y)

    group_slopes: Dict = {}
    for k, g in enumerate(uniq_g):
        if sxx_g[k] > 1e-8:
            group_slopes[g] = float(sxy_g[k] / sxx_g[k])

    def _profile_reml(theta: float) -> Tuple[float, float, float]:
        denom = 1.0 + theta * sxx_g
        c = theta / denom
        # x^T V^{-1} x = sum_g S_{xx,g} / (1 + theta * S_{xx,g})
        xt_vi_x = float(np.sum(sxx_g / denom))
        xt_vi_y = float(np.sum(sxy_g / denom))
        if xt_vi_x <= 1e-12:
            return beta_ols, se2_ols, np.inf
        beta = xt_vi_y / xt_vi_x

        # r = y - beta * x => x_g^T r_g = sxy_g - beta * sxx_g
        xr_g = sxy_g - beta * sxx_g
        rtr = syy_all - 2.0 * beta * sxy_all + (beta ** 2) * sxx_all
        quad = max(rtr - float(np.sum(c * (xr_g ** 2))), 1e-12)
        dof = max(n - 1, 1)
        sigma_e2 = quad / dof
        logdet_V = float(np.sum(np.log(denom)))
        neg2ll = logdet_V + np.log(xt_vi_x) + dof * np.log(sigma_e2)
        return beta, sigma_e2, neg2ll

    b0, se0, ll0 = _profile_reml(0.0)
    res = minimize_scalar(
        lambda log_th: _profile_reml(np.exp(log_th))[2],
        bounds=(-12.0, 10.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    if res.fun < ll0:
        theta_opt = float(np.exp(res.x))
        beta_opt, se2_opt, _ = _profile_reml(theta_opt)
        tau2_opt = theta_opt * se2_opt
    else:
        beta_opt, se2_opt, tau2_opt = b0, se0, 0.0

    return float(tau2_opt), float(se2_opt), float(beta_opt), group_slopes


@dataclass
class DoubleResidualizedFit:
    """Outputs of cross-fitted Mixed-Effects double residualization."""

    x_tilde: np.ndarray
    y_tilde: np.ndarray
    m_x_hat: np.ndarray
    m_y_hat: np.ndarray
    beta_0: float
    beta_naive: float
    resid_slope: np.ndarray
    full_fit_x: object
    full_fit_y: object
    tau2_random_slope: float        # Exact REML random-slope variance tau^2
    sigma_e2_slope: float           # Exact REML residual variance sigma_e^2
    group_slopes: Dict
    nuisance_model: NuisanceModelType = "reml_linear"


def cross_fit_double_residualize(
    x: np.ndarray,
    y: np.ndarray,
    Z: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 5,
    random_state: int = 42,
    ridge: float = 1e-6,
    nuisance_model: NuisanceModelType = "reml_linear",
    precomputed_x: Optional[Tuple[np.ndarray, np.ndarray, object]] = None,
    compute_rs_reml: bool = True,
) -> DoubleResidualizedFit:
    """Cross-fitted Frisch-Waugh-Lovell / Mixed-Effects double residualization."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    Z_arr = None if Z is None else np.asarray(Z, dtype=np.float64)
    if Z_arr is not None and Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)

    xc = x - x.mean()
    yc = y - y.mean()
    beta_naive = float((xc @ yc) / max(float(xc @ xc), 1e-12))

    if (Z_arr is None or Z_arr.shape[1] == 0) and groups is None:
        m_x_hat = np.full(n, x.mean(), dtype=np.float64)
        m_y_hat = np.full(n, y.mean(), dtype=np.float64)
        x_tilde = xc.copy()
        y_tilde = yc.copy()
        full_x = fit_reml_random_intercept(x, None, None, ridge=ridge)
        full_y = fit_reml_random_intercept(y, None, None, ridge=ridge)
        resid = y_tilde - beta_naive * x_tilde
        se2 = float((resid @ resid) / max(n - 1, 1))
        return DoubleResidualizedFit(
            x_tilde=x_tilde,
            y_tilde=y_tilde,
            m_x_hat=m_x_hat,
            m_y_hat=m_y_hat,
            beta_0=beta_naive,
            beta_naive=beta_naive,
            resid_slope=resid,
            full_fit_x=full_x,
            full_fit_y=full_y,
            tau2_random_slope=0.0,
            sigma_e2_slope=se2,
            group_slopes={},
            nuisance_model=nuisance_model,
        )

    def _fit_one(target: np.ndarray, Z_tr, g_tr, seed_val: int):
        if nuisance_model == "reml_linear":
            return fit_reml_random_intercept(target, Z_tr, g_tr, ridge=ridge)
        elif nuisance_model == "reml_spline":
            return fit_spline_reml_nuisance(target, Z_tr, g_tr, ridge=max(ridge, 1e-2))
        elif nuisance_model == "reml_rf":
            return fit_merf_nuisance(target, Z_tr, g_tr, learner="rf", random_state=seed_val)
        elif nuisance_model == "reml_gbr":
            return fit_merf_nuisance(target, Z_tr, g_tr, learner="gbr", random_state=seed_val)
        else:
            raise ValueError(f"Unknown nuisance_model: {nuisance_model}")

    m_x_hat = np.zeros(n, dtype=np.float64)
    m_y_hat = np.zeros(n, dtype=np.float64)

    if groups is not None:
        _, g_counts = np.unique(groups, return_counts=True)
        eff_splits = min(n_splits, int(g_counts.min()))
        if eff_splits >= 2:
            splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
            splits = list(splitter.split(np.zeros(n), groups))
        else:
            splitter = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=random_state)
            splits = list(splitter.split(np.zeros(n)))
    else:
        splitter = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=random_state)
        splits = list(splitter.split(np.zeros(n)))

    for fold_i, (tr, te) in enumerate(splits):
        Z_tr = None if Z_arr is None else Z_arr[tr]
        Z_te = None if Z_arr is None else Z_arr[te]
        g_tr = None if groups is None else groups[tr]
        g_te = None if groups is None else groups[te]

        if precomputed_x is None:
            fx = _fit_one(x[tr], Z_tr, g_tr, random_state + 10 * fold_i)
            m_x_hat[te] = fx.predict(Z_te, g_te, include_random=True)
        fy = _fit_one(y[tr], Z_tr, g_tr, random_state + 10 * fold_i + 1)
        m_y_hat[te] = fy.predict(Z_te, g_te, include_random=True)

    if precomputed_x is not None:
        x_tilde, m_x_hat, full_x = precomputed_x
    else:
        x_tilde = x - m_x_hat
        full_x = _fit_one(x, Z_arr, groups, random_state + 999)

    y_tilde = y - m_y_hat
    sxx = float(x_tilde @ x_tilde)
    beta_0 = float((x_tilde @ y_tilde) / max(sxx, 1e-12))
    resid_slope = y_tilde - beta_0 * x_tilde

    full_y = _fit_one(y, Z_arr, groups, random_state + 1000)
    if compute_rs_reml:
        tau2_reml, se2_reml, _, group_slopes = estimate_random_slope_reml(x_tilde, y_tilde, groups)
    else:
        tau2_reml = 0.0
        se2_reml = float((resid_slope @ resid_slope) / max(n - 1, 1))
        group_slopes = {}

    return DoubleResidualizedFit(
        x_tilde=x_tilde,
        y_tilde=y_tilde,
        m_x_hat=m_x_hat,
        m_y_hat=m_y_hat,
        beta_0=beta_0,
        beta_naive=beta_naive,
        resid_slope=resid_slope,
        full_fit_x=full_x,
        full_fit_y=full_y,
        tau2_random_slope=tau2_reml,
        sigma_e2_slope=se2_reml,
        group_slopes=group_slopes,
        nuisance_model=nuisance_model,
    )
