import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import scipy.stats as st
from scipy.special import expit, ndtr


def _make_time_grid(t, step_size, time_min=None, time_max=None):
    if time_min is None:
        time_min = np.min(t)
    if time_max is None:
        time_max = np.max(t)
    return np.arange(time_min, time_max + step_size, step_size)


def _get_window_edges(time_grid, window_width, center=True):
    if center:
        left = time_grid - window_width / 2
        right = time_grid + window_width / 2
    else:
        left = time_grid - window_width
        right = time_grid
    return left, right


def _rolling_mean_se_sorted(t, y, time_grid, window_width, center=True):
    order = np.argsort(t)
    t = t[order]
    y = y[order]

    left, right = _get_window_edges(time_grid, window_width, center)

    i0 = np.searchsorted(t, left, side="left")
    i1 = np.searchsorted(t, right, side="right")

    csum = np.concatenate([[0.0], np.cumsum(y)])
    csum2 = np.concatenate([[0.0], np.cumsum(y**2)])

    n = i1 - i0
    sum_y = csum[i1] - csum[i0]
    sum_y2 = csum2[i1] - csum2[i0]

    mean = np.full(len(time_grid), np.nan)
    se = np.full(len(time_grid), np.nan)

    valid = n > 0
    mean[valid] = sum_y[valid] / n[valid]

    valid_se = n > 1
    var = np.full(len(time_grid), np.nan)
    var[valid_se] = (sum_y2[valid_se] - (sum_y[valid_se] ** 2) / n[valid_se]) / (n[valid_se] - 1)

    var[var < 0] = 0.0
    se[valid_se] = np.sqrt(var[valid_se] / n[valid_se])

    return mean, se, n


def uniform_smooth_over_time(
    df,
    time_col,
    value_col,
    window_width,
    step_size,
    split_levels=None,
    subject_col=None,
    time_min=None,
    time_max=None,
    center=True,
):
    """
    Uniform-kernel smoothing over time with optional splitting and optional
    subject-level smoothing before group averaging.

    Parameters
    ----------
    df : pandas.DataFrame
    time_col : str
    value_col : str
    window_width : float
    step_size : float
    split_levels : dict[str, list], optional
        Example:
            {"condition": ["A", "B"], "session": ["pre", "post"]}

        Controls:
        - which columns to split on
        - which values to include
        - order of values
    subject_col : str or None
        If None → trial-level smoothing
        If provided → smooth within subject first, then compute mean/SE across subjects
    time_min, time_max : float, optional
    center : bool, default True

    Returns
    -------
    pandas.DataFrame
        Wide dataframe with first column = time and remaining columns
        containing mean/se/n for each split.
    """

    if split_levels is None:
        split_levels = {}

    split_cols = list(split_levels.keys())

    needed = [time_col, value_col] + split_cols
    if subject_col is not None:
        needed.append(subject_col)

    dat = df[needed].dropna(subset=[time_col, value_col]).copy()

    # filter + enforce order
    for col, levels in split_levels.items():
        dat = dat[dat[col].isin(levels)].copy()
        dat[col] = pd.Categorical(dat[col], categories=levels, ordered=True)

    if len(dat) == 0:
        raise ValueError("No data remaining after filtering.")

    time_grid = _make_time_grid(
        dat[time_col].to_numpy(),
        step_size,
        time_min,
        time_max,
    )

    def smooth_group(g):
        if subject_col is None:
            t = g[time_col].to_numpy()
            y = g[value_col].to_numpy()
            mean, se, n = _rolling_mean_se_sorted(t, y, time_grid, window_width, center)
        else:
            subj_curves = []
            for _, gsub in g.groupby(subject_col, sort=False):
                t = gsub[time_col].to_numpy()
                y = gsub[value_col].to_numpy()
                m, _, _ = _rolling_mean_se_sorted(t, y, time_grid, window_width, center)
                subj_curves.append(m)

            subj_mat = np.vstack(subj_curves)
            n = np.sum(~np.isnan(subj_mat), axis=0)
            mean = np.nanmean(subj_mat, axis=0)

            se = np.full(len(time_grid), np.nan)
            valid = n > 1
            if np.any(valid):
                sd = np.nanstd(subj_mat[:, valid], axis=0, ddof=1)
                se[valid] = sd / np.sqrt(n[valid])

        return pd.DataFrame(
            {
                time_col: time_grid,
                "mean": mean,
                "se": se,
                "n": n,
            }
        )

    # no splitting
    if not split_cols:
        return smooth_group(dat)

    # iterate over all combinations in specified order
    keys_product = list(itertools.product(*split_levels.values()))
    pieces = []

    for key_vals in keys_product:
        mask = np.ones(len(dat), dtype=bool)
        for col, val in zip(split_cols, key_vals):
            mask &= dat[col] == val

        g = dat[mask]
        if len(g) == 0:
            continue

        out = smooth_group(g)

        prefix = "_".join(f"{col}={val}" for col, val in zip(split_cols, key_vals))
        out = out.rename(
            columns={
                "mean": f"{prefix}_mean",
                "se": f"{prefix}_se",
                "n": f"{prefix}_n",
            }
        )
        pieces.append(out)

    result = pieces[0]
    for p in pieces[1:]:
        result = result.merge(p, on=time_col, how="outer")

    return result.sort_values(time_col).reset_index(drop=True)


def plot_smoothed_timecourse(
    smoothed_df,
    time_col,
    condition_names=None,
    colors=None,
    labels=None,
    linewidth=1.0,
    alpha=1.0,
    show_legend=True,
    show_se=True,
    ax=None,
):

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    time = smoothed_df[time_col].to_numpy()

    if condition_names is None:
        mean_cols = [c for c in smoothed_df.columns if c.endswith("_mean")]
        condition_names = [c[:-5] for c in mean_cols]

    for i, cond in enumerate(condition_names):
        y = smoothed_df[f"{cond}_mean"].to_numpy()
        if not show_legend:
            label0 = None
        elif labels is not None:
            label0 = labels[i]
        else:
            label0 = cond
        line = ax.plot(
            time,
            y,
            label=label0,
            color=colors[i] if colors is not None else None,
            linewidth=linewidth,
            alpha=alpha,
        )[0]

        if show_se and f"{cond}_se" in smoothed_df:
            se = smoothed_df[f"{cond}_se"].to_numpy()
            ax.fill_between(
                time,
                y - se,
                y + se,
                alpha=0.25 * alpha,
                color=line.get_color(),
            )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Processing Time")
    ax.set_ylabel("Accuracy")
    if show_legend:
        ax.legend(frameon=False)

    return fig, ax


def get_theta(
    mu_g00,
    mu_h00,
    sigma_g00,
    sigma_h00,
    beta_g00,
    beta_h00,
    time,
    congr,
):
    # estimate theta - need time and congruency vector
    # transform to 0:1
    mu_g = pm.invlogit(mu_g00)
    mu_h = pm.invlogit(mu_h00)

    sigma_g = pm.invlogit(sigma_g00)
    sigma_h = pm.invlogit(sigma_h00)

    beta_g = pm.invlogit(beta_g00)
    beta_h = pm.invlogit(beta_h00)

    alpha = 0.5  # fixed at 0.5 for now, but could be free parameter if wanted

    # standardize time so can use invprobit function in pymc
    # no cumulative normal in pymc - only cumulative standard normal

    z_time_g = (time - mu_g) / sigma_g
    z_time_h = (time - mu_h) / sigma_h

    phi_g = pm.math.invprobit(z_time_g)  # Pr(g prep|time)
    phi_h = pm.math.invprobit(z_time_h)  # Pr(h prep|time)
    not_phi_g = 1 - phi_g  # Pr(g not prep|time)
    not_phi_h = 1 - phi_h  # Pr(h not prep|time)

    psi1 = not_phi_g * not_phi_h * alpha  # Pr(correct|h and g not prep)
    psi2 = pm.math.switch(
        congr > 0,  # Pr(correct|h prep, g not prep)
        not_phi_g * phi_h * beta_h,
        not_phi_g * phi_h * (1 - beta_h),
    )
    psi3 = phi_g * not_phi_h * beta_g  # Pr(correct|h not prep, g prep)
    psi4 = phi_g * phi_h * beta_g  # Pr(correct| h and g prep)

    theta = psi1 + psi2 + psi3 + psi4

    return theta


def fit_rpm(
    dat_fit,
    participant_col,
    acc_col,
    time_col,
    congr_col,
    x_names_mu_g=None,
    x_names_mu_h=None,
    x_names_sigma_g=None,
    x_names_sigma_h=None,
    x_names_beta_g=None,
    x_names_beta_h=None,
    draws=3000,
    tune=3000,
):
    sub_idxs, subjects = pd.factorize(dat_fit[participant_col])

    accuracy = dat_fit[acc_col].values
    pts = dat_fit[time_col].values
    congrs = dat_fit[congr_col].values

    coords = {
        "subject": subjects,
        "obs_id": np.arange(len(sub_idxs)),
    }
    if x_names_mu_g is not None:
        X_mu_g = dat_fit[x_names_mu_g].values
        coords["x_mu_g_id"] = x_names_mu_g
    if x_names_mu_h is not None:
        X_mu_h = dat_fit[x_names_mu_h].values
        coords["x_mu_h_id"] = x_names_mu_h
    if x_names_sigma_g is not None:
        X_sigma_g = dat_fit[x_names_sigma_g].values
        coords["x_sigma_g_id"] = x_names_sigma_g
    if x_names_sigma_h is not None:
        X_sigma_h = dat_fit[x_names_sigma_h].values
        coords["x_sigma_h_id"] = x_names_sigma_h
    if x_names_beta_g is not None:
        X_beta_g = dat_fit[x_names_beta_g].values
        coords["x_beta_g_id"] = x_names_beta_g
    if x_names_beta_h is not None:
        X_beta_h = dat_fit[x_names_beta_h].values
        coords["x_beta_h_id"] = x_names_beta_h

    with pm.Model(coords=coords):
        # priors - from rpm stan code
        # get sub idxs

        pt_dat = pm.Data("pt_dat", pts, dims="obs_id")
        congr_dat = pm.Data("congr_dat", congrs, dims="obs_id")
        acc_dat = pm.Data("acc_dat", accuracy, dims="obs_id")
        sub_idx = pm.Data("sub_idx", sub_idxs, dims="obs_id")

        # group level means of interecepts and slopes
        mu_g_loc = pm.Normal("mu_g_loc", -1.0, 0.5)
        mu_h_loc = pm.Normal("mu_h_loc", -1.0, 0.5)
        sigma_g_loc = pm.Normal("sigma_g_loc", -2.0, 0.5)
        sigma_h_loc = pm.Normal("sigma_h_loc", -2.0, 0.5)
        beta_g_loc = pm.Normal("beta_g_loc", 2.0, 0.5)
        beta_h_loc = pm.Normal("beta_h_loc", 2.0, 0.5)

        # group level sds of intercepts and slopes
        mu_g_scale = pm.HalfNormal("mu_g_scale", 0.5)
        mu_h_scale = pm.HalfNormal("mu_h_scale", 0.5)
        sigma_g_scale = pm.HalfNormal("sigma_g_scale", 0.5)
        sigma_h_scale = pm.HalfNormal("sigma_h_scale", 0.5)
        beta_g_scale = pm.HalfNormal("beta_g_scale", 0.5)
        beta_h_scale = pm.HalfNormal("beta_h_scale", 0.5)

        # raw subject level priors on intercepts and slopes
        mu_g_raw = pm.Normal("mu_g_raw", 0.0, 1.0, dims="subject")
        mu_h_raw = pm.Normal("mu_h_raw", 0.0, 1.0, dims="subject")
        sigma_g_raw = pm.Normal("sigma_g_raw", 0.0, 1.0, dims="subject")
        sigma_h_raw = pm.Normal("sigma_h_raw", 0.0, 1.0, dims="subject")
        beta_g_raw = pm.Normal("beta_g_raw", 0.0, 1.0, dims="subject")
        beta_h_raw = pm.Normal("beta_h_raw", 0.0, 1.0, dims="subject")

        # subject level priors on intercepts and slopes
        mu_g0 = pm.Deterministic("mu_g0", mu_g_raw * mu_g_scale + mu_g_loc, dims="subject")
        mu_h0 = pm.Deterministic("mu_h0", mu_h_raw * mu_h_scale + mu_h_loc, dims="subject")
        sigma_g0 = pm.Deterministic("sigma_g0", sigma_g_raw * sigma_g_scale + sigma_g_loc, dims="subject")
        sigma_h0 = pm.Deterministic("sigma_h0", sigma_h_raw * sigma_h_scale + sigma_h_loc, dims="subject")
        beta_g0 = pm.Deterministic("beta_g0", beta_g_raw * beta_g_scale + beta_g_loc, dims="subject")
        beta_h0 = pm.Deterministic("beta_h0", beta_h_raw * beta_h_scale + beta_h_loc, dims="subject")

        if x_names_mu_g is not None:
            X_dat_mu_g = pm.Data("X_dat_mu_g", X_mu_g, dims=("obs_id", "x_mu_g_id"))
            delta_mu_g_loc = pm.Normal("delta_mu_g_loc", 0.0, 0.5, dims="x_mu_g_id")
            delta_mu_g_scale = pm.HalfNormal("delta_mu_g_scale", 0.5, dims="x_mu_g_id")
            delta_mu_g_raw = pm.Normal("delta_mu_g_raw", 0.0, 1.0, dims=("subject", "x_mu_g_id"))
            delta_mu_g0 = pm.Deterministic(
                "delta_mu_g0", delta_mu_g_raw * delta_mu_g_scale + delta_mu_g_loc, dims=("subject", "x_mu_g_id")
            )
            mu_g00 = mu_g0[sub_idx] + (delta_mu_g0[sub_idx] * X_dat_mu_g).sum(axis=-1)
        else:
            mu_g00 = mu_g0[sub_idx]

        if x_names_mu_h is not None:
            X_dat_mu_h = pm.Data("X_dat_mu_h", X_mu_h, dims=("obs_id", "x_mu_h_id"))
            delta_mu_h_loc = pm.Normal("delta_mu_h_loc", 0.0, 0.5, dims="x_mu_h_id")
            delta_mu_h_scale = pm.HalfNormal("delta_mu_h_scale", 0.5, dims="x_mu_h_id")
            delta_mu_h_raw = pm.Normal("delta_mu_h_raw", 0.0, 1.0, dims=("subject", "x_mu_h_id"))
            delta_mu_h0 = pm.Deterministic(
                "delta_mu_h0", delta_mu_h_raw * delta_mu_h_scale + delta_mu_h_loc, dims=("subject", "x_mu_h_id")
            )
            mu_h00 = mu_h0[sub_idx] + (delta_mu_h0[sub_idx] * X_dat_mu_h).sum(axis=-1)
        else:
            mu_h00 = mu_h0[sub_idx]

        if x_names_sigma_g is not None:
            X_dat_sigma_g = pm.Data("X_dat_sigma_g", X_sigma_g, dims=("obs_id", "x_sigma_g_id"))
            delta_sigma_g_loc = pm.Normal("delta_sigma_g_loc", 0.0, 0.5, dims="x_sigma_g_id")
            delta_sigma_g_scale = pm.HalfNormal("delta_sigma_g_scale", 0.5, dims="x_sigma_g_id")
            delta_sigma_g_raw = pm.Normal("delta_sigma_g_raw", 0.0, 1.0, dims=("subject", "x_sigma_g_id"))
            delta_sigma_g0 = pm.Deterministic(
                "delta_sigma_g0",
                delta_sigma_g_raw * delta_sigma_g_scale + delta_sigma_g_loc,
                dims=("subject", "x_sigma_g_id"),
            )
            sigma_g00 = sigma_g0[sub_idx] + (delta_sigma_g0[sub_idx] * X_dat_sigma_g).sum(axis=-1)
        else:
            sigma_g00 = sigma_g0[sub_idx]

        if x_names_sigma_h is not None:
            X_dat_sigma_h = pm.Data("X_dat_sigma_h", X_sigma_h, dims=("obs_id", "x_sigma_h_id"))
            delta_sigma_h_loc = pm.Normal("delta_sigma_h_loc", 0.0, 0.5, dims="x_sigma_h_id")
            delta_sigma_h_scale = pm.HalfNormal("delta_sigma_h_scale", 0.5, dims="x_sigma_h_id")
            delta_sigma_h_raw = pm.Normal("delta_sigma_h_raw", 0.0, 1.0, dims=("subject", "x_sigma_h_id"))
            delta_sigma_h0 = pm.Deterministic(
                "delta_sigma_h0",
                delta_sigma_h_raw * delta_sigma_h_scale + delta_sigma_h_loc,
                dims=("subject", "x_sigma_h_id"),
            )
            sigma_h00 = sigma_h0[sub_idx] + (delta_sigma_h0[sub_idx] * X_dat_sigma_h).sum(axis=-1)
        else:
            sigma_h00 = sigma_h0[sub_idx]

        if x_names_beta_g is not None:
            X_dat_beta_g = pm.Data("X_dat_beta_g", X_beta_g, dims=("obs_id", "x_beta_g_id"))
            delta_beta_g_loc = pm.Normal("delta_beta_g_loc", 0.0, 0.5, dims="x_beta_g_id")
            delta_beta_g_scale = pm.HalfNormal("delta_beta_g_scale", 0.5, dims="x_beta_g_id")
            delta_beta_g_raw = pm.Normal("delta_beta_g_raw", 0.0, 1.0, dims=("subject", "x_beta_g_id"))
            delta_beta_g0 = pm.Deterministic(
                "delta_beta_g0",
                delta_beta_g_raw * delta_beta_g_scale + delta_beta_g_loc,
                dims=("subject", "x_beta_g_id"),
            )
            beta_g00 = beta_g0[sub_idx] + (delta_beta_g0[sub_idx] * X_dat_beta_g).sum(axis=-1)
        else:
            beta_g00 = beta_g0[sub_idx]

        if x_names_beta_h is not None:
            X_dat_beta_h = pm.Data("X_dat_beta_h", X_beta_h, dims=("obs_id", "x_beta_h_id"))
            delta_beta_h_loc = pm.Normal("delta_beta_h_loc", 0.0, 0.5, dims="x_beta_h_id")
            delta_beta_h_scale = pm.HalfNormal("delta_beta_h_scale", 0.5, dims="x_beta_h_id")
            delta_beta_h_raw = pm.Normal("delta_beta_h_raw", 0.0, 1.0, dims=("subject", "x_beta_h_id"))
            delta_beta_h0 = pm.Deterministic(
                "delta_beta_h0",
                delta_beta_h_raw * delta_beta_h_scale + delta_beta_h_loc,
                dims=("subject", "x_beta_h_id"),
            )
            beta_h00 = beta_h0[sub_idx] + (delta_beta_h0[sub_idx] * X_dat_beta_h).sum(axis=-1)
        else:
            beta_h00 = beta_h0[sub_idx]

        # transformations
        theta = get_theta(
            mu_g00,
            mu_h00,
            sigma_g00,
            sigma_h00,
            beta_g00,
            beta_h00,
            time=pt_dat,
            congr=congr_dat,
        )

        # likelihood
        y_obs = pm.Bernoulli("y_obs", theta, observed=acc_dat, dims="obs_id")

        fit = pm.sample(draws=draws, tune=tune, chains=4, target_accept=0.95)
    return fit


def inv_logit(x):
    return 1 / (1 + np.exp(-x))


def get_ces_pars(fit, par, x_names=[]):
    post = fit.posterior

    par_intercept = np.concatenate(post[f"{par}_loc"].values)
    if x_names:
        par_effects = post[f"delta_{par}_loc"]

    cond_names = [
        "prev_c_prev_1_vtx",
        "prev_c_prev_1_pfc",
        "prev_c_prev_0_vtx",
        "prev_c_prev_0_pfc",
        "prev_i_prev_1_vtx",
        "prev_i_prev_1_pfc",
        "prev_i_prev_0_vtx",
        "prev_i_prev_0_pfc",
    ]
    # x_0 = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    x_c = np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5])
    x_e = np.array([-0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5])
    x_s = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    x_cs = x_c * x_s
    x_ce = x_c * x_e
    x_es = x_e * x_s
    x_ces = x_c * x_e * x_s

    cond_names_marginal = [
        "vtx_stim",
        "pfc_stim",
        "vtx_prev_c",
        "pfc_prev_c",
        "vtx_prev_i",
        "pfc_prev_i",
        "vtx_prev_1",
        "pfc_prev_1",
        "vtx_prev_0",
        "pfc_prev_0",
    ]
    x_c_m = np.array([0, 0, -0.5, -0.5, 0.5, 0.5, 0, 0, 0, 0])
    x_e_m = np.array([0, 0, 0, 0, 0, 0, -0.5, -0.5, 0.5, 0.5])
    x_s_m = np.array([-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5])
    x_cs_m = x_c_m * x_s_m
    x_ce_m = x_c_m * x_e_m
    x_es_m = x_e_m * x_s_m
    x_ces_m = x_c_m * x_e_m * x_s_m

    beta_c = np.concatenate(par_effects.loc[:, :, "C"].values) if "C" in x_names else 0
    beta_e = np.concatenate(par_effects.loc[:, :, "E"].values) if "E" in x_names else 0
    beta_s = np.concatenate(par_effects.loc[:, :, "S"].values) if "S" in x_names else 0
    beta_ce = np.concatenate(par_effects.loc[:, :, "C:E"].values) if "C:E" in x_names else 0
    beta_cs = np.concatenate(par_effects.loc[:, :, "C:S"].values) if "C:S" in x_names else 0
    beta_es = np.concatenate(par_effects.loc[:, :, "E:S"].values) if "E:S" in x_names else 0
    beta_ces = np.concatenate(par_effects.loc[:, :, "C:E:S"].values) if "C:E:S" in x_names else 0

    ces_pars = {}
    marginal_pars = {}
    for i, name in enumerate(cond_names):
        ces_pars0 = (
            par_intercept
            + beta_c * x_c[i]
            + beta_e * x_e[i]
            + beta_s * x_s[i]
            + beta_ce * x_ce[i]
            + beta_cs * x_cs[i]
            + beta_es * x_es[i]
            + beta_ces * x_ces[i]
        )
        ces_pars[name] = inv_logit(ces_pars0)
        # print(
        #    f"{name}: {ces_pars[name].mean():.3f} (95% CI: {az.hdi(ces_pars[name], hdi_prob=0.95)[0]:.3f}, {az.hdi(ces_pars[name], hdi_prob=0.95)[1]:.3f}), P(>0)={(ces_pars[name] > 0).mean():.3f}"
        # )

    for i, name in enumerate(cond_names_marginal):
        marginal_pars0 = (
            par_intercept
            + beta_c * x_c_m[i]
            + beta_e * x_e_m[i]
            + beta_s * x_s_m[i]
            + beta_ce * x_ce_m[i]
            + beta_cs * x_cs_m[i]
            + beta_es * x_es_m[i]
            + beta_ces * x_ces_m[i]
        )
        marginal_pars[name] = inv_logit(marginal_pars0)
        # print(
        #    f"{name}: {marginal_pars[name].mean():.3f} (95% CI: {az.hdi(marginal_pars[name], hdi_prob=0.95)[0]:.3f}, {az.hdi(marginal_pars[name], hdi_prob=0.95)[1]:.3f}), P(>0)={(marginal_pars[name] > 0).mean():.3f}"
        # )

    return ces_pars, marginal_pars


def get_ces_effects(fit_ces):

    c_vtx = (fit_ces["prev_i_prev_1_vtx"] + fit_ces["prev_i_prev_0_vtx"]) / 2 - (
        fit_ces["prev_c_prev_1_vtx"] + fit_ces["prev_c_prev_0_vtx"]
    ) / 2
    e_vtx = (fit_ces["prev_i_prev_0_vtx"] + fit_ces["prev_c_prev_0_vtx"]) / 2 - (
        fit_ces["prev_i_prev_1_vtx"] + fit_ces["prev_c_prev_1_vtx"]
    ) / 2
    ce_vtx = (fit_ces["prev_i_prev_0_vtx"] - fit_ces["prev_c_prev_0_vtx"]) - (
        fit_ces["prev_i_prev_1_vtx"] - fit_ces["prev_c_prev_1_vtx"]
    )
    s = (
        fit_ces["prev_i_prev_1_pfc"]
        + fit_ces["prev_i_prev_0_pfc"]
        + fit_ces["prev_c_prev_1_pfc"]
        + fit_ces["prev_c_prev_0_pfc"]
    ) / 4 - (
        fit_ces["prev_i_prev_1_vtx"]
        + fit_ces["prev_i_prev_0_vtx"]
        + fit_ces["prev_c_prev_1_vtx"]
        + fit_ces["prev_c_prev_0_vtx"]
    ) / 4

    c_pfc = (fit_ces["prev_i_prev_1_pfc"] + fit_ces["prev_i_prev_0_pfc"]) / 2 - (
        fit_ces["prev_c_prev_1_pfc"] + fit_ces["prev_c_prev_0_pfc"]
    ) / 2
    e_pfc = (fit_ces["prev_i_prev_0_pfc"] + fit_ces["prev_c_prev_0_pfc"]) / 2 - (
        fit_ces["prev_i_prev_1_pfc"] + fit_ces["prev_c_prev_1_pfc"]
    ) / 2
    ce_pfc = (fit_ces["prev_i_prev_0_pfc"] - fit_ces["prev_c_prev_0_pfc"]) - (
        fit_ces["prev_i_prev_1_pfc"] - fit_ces["prev_c_prev_1_pfc"]
    )
    cs = c_pfc - c_vtx
    es = e_pfc - e_vtx
    ces = ce_pfc - ce_vtx

    return {
        "C_S1": c_vtx,
        "E_S1": e_vtx,
        "C_S1 x E_S1": ce_vtx,
        "S (PFC - S1)": s,
        "C_PFC - C_S1": cs,
        "E_PFC - E_S1": es,
        "C_PFC x E_PFC - C_S1 x E_S1": ces,
    }


def get_theta_np(mu_g00, mu_h00, sigma_g00, sigma_h00, beta_g00, beta_h00, time, congr):
    mu_g = expit(mu_g00)
    mu_h = expit(mu_h00)
    sigma_g = expit(sigma_g00)
    sigma_h = expit(sigma_h00)
    beta_g = expit(beta_g00)
    beta_h = expit(beta_h00)

    alpha = 0.5

    phi_g = ndtr((time - mu_g) / sigma_g)
    phi_h = ndtr((time - mu_h) / sigma_h)

    not_phi_g = 1 - phi_g
    not_phi_h = 1 - phi_h

    psi1 = not_phi_g * not_phi_h * alpha
    psi2 = np.where(
        congr > 0,
        not_phi_g * phi_h * beta_h,
        not_phi_g * phi_h * (1 - beta_h),
    )
    psi3 = phi_g * not_phi_h * beta_g
    psi4 = phi_g * phi_h * beta_g

    return psi1 + psi2 + psi3 + psi4


def gen_posterior_predict_rpm(
    fit,
    dat,
    participant_col,
    time_col,
    congr_col,
    x_names_mu_g=None,
    x_names_mu_h=None,
    x_names_sigma_g=None,
    x_names_sigma_h=None,
    x_names_beta_g=None,
    x_names_beta_h=None,
    max_posterior_draws=None,
    trial_chunk_size=1000,
    random_seed=None,
    return_theta_mean=True,
):
    """
    Memory-safe posterior predictive sampler.

    Returns
    -------
    dict with:
        y_rep : array, shape (n_draws, n_trials), uint8
        theta_mean : optional array, shape (n_trials,)
    """

    rng = np.random.default_rng(random_seed)

    post = fit.posterior.stack(sample=("chain", "draw"))

    if max_posterior_draws is not None:
        sample_idx = rng.choice(
            post.sizes["sample"],
            size=max_posterior_draws,
            replace=False,
        )
        post = post.isel(sample=sample_idx)

    n_draws = post.sizes["sample"]
    n_trials = len(dat)

    subjects_fit = post["mu_g0"].coords["subject"].values
    subject_to_idx = {s: i for i, s in enumerate(subjects_fit)}

    sub_idx_all = dat[participant_col].map(subject_to_idx).to_numpy()

    if np.any(pd.isna(sub_idx_all)):
        missing = dat.loc[pd.isna(sub_idx_all), participant_col].unique()
        raise ValueError(f"Subjects not found in posterior: {missing}")

    sub_idx_all = sub_idx_all.astype(int)

    # Store y_rep compactly: 0/1 only needs uint8, not float64.
    y_rep = np.empty((n_draws, n_trials), dtype=np.uint8)

    theta_sum = np.zeros(n_trials, dtype=np.float64) if return_theta_mean else None

    def get_base(name, idx):
        return post[name].transpose("sample", "subject").values[:, idx]

    def add_regression(base, delta_name, x_names, rows, idx):
        if x_names is None:
            return base

        X = dat.iloc[rows][x_names].to_numpy(dtype=np.float64)

        delta = post[delta_name].transpose("sample", "subject", ...).values
        delta_trial = delta[:, idx, :]

        return base + np.sum(delta_trial * X[None, :, :], axis=-1)

    for start in range(0, n_trials, trial_chunk_size):
        stop = min(start + trial_chunk_size, n_trials)
        rows = np.arange(start, stop)

        idx = sub_idx_all[rows]

        time = dat.iloc[rows][time_col].to_numpy(dtype=np.float64)[None, :]
        congr = dat.iloc[rows][congr_col].to_numpy()[None, :]

        mu_g00 = add_regression(get_base("mu_g0", idx), "delta_mu_g0", x_names_mu_g, rows, idx)
        mu_h00 = add_regression(get_base("mu_h0", idx), "delta_mu_h0", x_names_mu_h, rows, idx)
        sigma_g00 = add_regression(get_base("sigma_g0", idx), "delta_sigma_g0", x_names_sigma_g, rows, idx)
        sigma_h00 = add_regression(get_base("sigma_h0", idx), "delta_sigma_h0", x_names_sigma_h, rows, idx)
        beta_g00 = add_regression(get_base("beta_g0", idx), "delta_beta_g0", x_names_beta_g, rows, idx)
        beta_h00 = add_regression(get_base("beta_h0", idx), "delta_beta_h0", x_names_beta_h, rows, idx)

        theta = get_theta_np(
            mu_g00,
            mu_h00,
            sigma_g00,
            sigma_h00,
            beta_g00,
            beta_h00,
            time=time,
            congr=congr,
        )

        y_rep[:, start:stop] = rng.binomial(1, theta).astype(np.uint8)

        if return_theta_mean:
            theta_sum[start:stop] = theta.mean(axis=0)

    out = {"y_rep": y_rep}

    if return_theta_mean:
        out["theta_mean"] = theta_sum

    return out


def convert_ppc_to_dat(ppc, dat, participant_col, time_col, congr_col, accuracy_col, x_names=None):
    """
    Convert posterior predictive samples to a long-form DataFrame.

    Parameters
    ----------
    ppc : dict with keys:
        y_rep : array, shape (n_draws, n_trials), uint8
        theta_mean : optional array, shape (n_trials,)
    dat : original DataFrame used for prediction, shape (n_trials, n_columns)
    participant_col : str, name of participant column in dat
    time_col : str, name of time column in dat
    congr_col : str, name of congruency column in dat

    Returns
    -------
    DataFrame with columns:
        participant : subject identifier
        time : time variable
        congr : congruency variable

        draw : posterior draw index
        y_rep : binary predicted response
        theta_mean : mean predicted probability (optional)
    """

    n_draws = ppc["y_rep"].shape[0]
    column_copy_names = [participant_col, time_col, congr_col]
    column_copy_names += x_names if x_names is not None else []

    records = []
    for draw in range(n_draws):
        df_draw = dat[column_copy_names].copy()
        df_draw["draw"] = draw
        df_draw["y_obs"] = dat[accuracy_col]
        df_draw["y_rep"] = ppc["y_rep"][draw]
        if "theta_mean" in ppc:
            df_draw["theta_mean"] = ppc["theta_mean"]
        records.append(df_draw)

    return pd.concat(records, ignore_index=True)


def group_rpm_predict(
    fit,
    time_grid,
    x_values=None,
    x_names_mu_g=None,
    x_names_mu_h=None,
    x_names_sigma_g=None,
    x_names_sigma_h=None,
    x_names_beta_g=None,
    x_names_beta_h=None,
    max_posterior_draws=None,
    random_seed=None,
    congruent_value=1,
    incongruent_value=-1,
):
    """
    Group-level posterior predictions of theta over time.

    x_values can be:
        dict, e.g. {"C": 0.5, "E: -0.5}
        one-row pd.DataFrame
        pd.Series

    x_names_* should match the original predictor names passed to fit_rpm().
    """

    rng = np.random.default_rng(random_seed)
    post = fit.posterior.stack(sample=("chain", "draw"))

    if max_posterior_draws is not None:
        sample_idx = rng.choice(
            post.sizes["sample"],
            size=max_posterior_draws,
            replace=False,
        )
        post = post.isel(sample=sample_idx)

    time_grid = np.asarray(time_grid, dtype=float)
    time = time_grid[None, :]

    def get_x_vector(x_names):
        if x_names is None:
            return None

        if x_values is None:
            raise ValueError("x_values must be supplied when any x_names_* is not None.")

        if isinstance(x_values, dict):
            missing = [x for x in x_names if x not in x_values]
            if missing:
                raise ValueError(f"x_values is missing predictors: {missing}")
            return np.asarray([x_values[x] for x in x_names], dtype=float)

        # pd.Series
        if hasattr(x_values, "index") and not hasattr(x_values, "columns"):
            missing = [x for x in x_names if x not in x_values.index]
            if missing:
                raise ValueError(f"x_values is missing predictors: {missing}")
            return x_values.loc[x_names].to_numpy(dtype=float)

        # one-row pd.DataFrame
        if hasattr(x_values, "columns"):
            if len(x_values) != 1:
                raise ValueError("x_values DataFrame must have exactly one row.")
            missing = [x for x in x_names if x not in x_values.columns]
            if missing:
                raise ValueError(f"x_values is missing predictors: {missing}")
            return x_values.loc[:, x_names].iloc[0].to_numpy(dtype=float)

        raise TypeError("x_values must be a dict, pd.Series, or one-row pd.DataFrame.")

    def get_group_param(base_name, delta_name, x_names):
        base = post[base_name].transpose("sample").values[:, None]

        if x_names is None:
            return base

        if delta_name not in post:
            raise ValueError(f"{delta_name} not found in posterior, but {x_names=} was supplied.")

        x_vec = get_x_vector(x_names)

        # Find predictor dimension automatically
        delta_da = post[delta_name]

        pred_dims = [d for d in delta_da.dims if d != "sample"]

        if len(pred_dims) != 1:
            raise ValueError(
                f"Expected {delta_name} to have one predictor dimension plus sample, but found dims {delta_da.dims}."
            )

        pred_dim = pred_dims[0]

        # Force shape: n_draws x n_predictors
        delta = delta_da.transpose("sample", pred_dim).values

        if delta.shape[1] != len(x_vec):
            raise ValueError(
                f"{delta_name} has {delta.shape[1]} coefficients, but {len(x_vec)} x-values were selected from x_names."
            )

        return base + (delta @ x_vec)[:, None]

    mu_g00 = get_group_param("mu_g_loc", "delta_mu_g_loc", x_names_mu_g)
    mu_h00 = get_group_param("mu_h_loc", "delta_mu_h_loc", x_names_mu_h)
    sigma_g00 = get_group_param("sigma_g_loc", "delta_sigma_g_loc", x_names_sigma_g)
    sigma_h00 = get_group_param("sigma_h_loc", "delta_sigma_h_loc", x_names_sigma_h)
    beta_g00 = get_group_param("beta_g_loc", "delta_beta_g_loc", x_names_beta_g)
    beta_h00 = get_group_param("beta_h_loc", "delta_beta_h_loc", x_names_beta_h)

    theta_congruent = get_theta_np(
        mu_g00,
        mu_h00,
        sigma_g00,
        sigma_h00,
        beta_g00,
        beta_h00,
        time=time,
        congr=np.full_like(time, congruent_value),
    )

    theta_incongruent = get_theta_np(
        mu_g00,
        mu_h00,
        sigma_g00,
        sigma_h00,
        beta_g00,
        beta_h00,
        time=time,
        congr=np.full_like(time, incongruent_value),
    )

    return {
        "theta_congruent": theta_congruent,
        "theta_incongruent": theta_incongruent,
        "time_grid": time_grid,
    }


def convert_rpm_pred_to_df(pred, names=None):
    if not isinstance(pred, list):
        preds = [pred]
    else:
        preds = pred

    time_grids = [p["time_grid"] for p in preds]

    if names is None:
        col_names = [["congruent", "incongruent"]]
    else:
        col_names = [[f"{n}_congruent", f"{n}_incongruent"] for n in names]

    df = pd.DataFrame()
    df["time"] = preds[0]["time_grid"]

    for i, sim_dat in enumerate(preds):
        df[col_names[i][0] + "_mean"] = np.mean(sim_dat["theta_congruent"], axis=0)
        df[col_names[i][0] + "_025ci"] = np.quantile(sim_dat["theta_congruent"], q=0.025, axis=0)
        df[col_names[i][0] + "_975ci"] = np.quantile(sim_dat["theta_congruent"], q=0.975, axis=0)

        df[col_names[i][1] + "_mean"] = np.mean(sim_dat["theta_incongruent"], axis=0)
        df[col_names[i][1] + "_025ci"] = np.quantile(sim_dat["theta_incongruent"], q=0.025, axis=0)
        df[col_names[i][1] + "_975ci"] = np.quantile(sim_dat["theta_incongruent"], q=0.975, axis=0)

    return df


def plot_rpm_pred_timecourse(
    theta_df,
    time_col,
    condition_names=None,
    colors=None,
    labels=None,
    linewidth=1.0,
    alpha=1.0,
    band_alpha=0.25,
    show_legend=True,
    show_ci=True,
    ax=None,
):

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    time = theta_df[time_col].to_numpy()

    if condition_names is None:
        mean_cols = [c for c in theta_df.columns if c.endswith("_mean")]
        condition_names = [c[:-5] for c in mean_cols]

    for i, cond in enumerate(condition_names):
        y = theta_df[f"{cond}_mean"].to_numpy()
        if not show_legend:
            label0 = None
        elif labels is not None:
            label0 = labels[i]
        else:
            label0 = cond
        line = ax.plot(
            time,
            y,
            label=label0,
            color=colors[i] if colors is not None else None,
            linewidth=linewidth,
            alpha=alpha,
        )[0]

        if show_ci and f"{cond}_025ci" in theta_df:
            ci025 = theta_df[f"{cond}_025ci"].to_numpy()
            ci975 = theta_df[f"{cond}_975ci"].to_numpy()
            ax.fill_between(
                time,
                ci025,
                ci975,
                alpha=band_alpha * alpha,
                color=line.get_color(),
            )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Processing Time")
    ax.set_ylabel("Accuracy")
    if show_legend:
        ax.legend(frameon=False)

    return fig, ax


def get_dist_params(
    fit,
    x_values=None,
    x_names_mu_g=None,
    x_names_mu_h=None,
    x_names_sigma_g=None,
    x_names_sigma_h=None,
    random_seed=None,
):
    """
    Group-level posterior mean of dist params.

    x_values can be:
        dict, e.g. {"C": 0.5, "E: -0.5}
        one-row pd.DataFrame
        pd.Series

    x_names_* should match the original predictor names passed to fit_rpm().
    """

    rng = np.random.default_rng(random_seed)
    post = fit.posterior.stack(sample=("chain", "draw"))

    def get_x_vector(x_names):
        if x_names is None:
            return None

        if x_values is None:
            raise ValueError("x_values must be supplied when any x_names_* is not None.")

        if isinstance(x_values, dict):
            missing = [x for x in x_names if x not in x_values]
            if missing:
                raise ValueError(f"x_values is missing predictors: {missing}")
            return np.asarray([x_values[x] for x in x_names], dtype=float)

        # pd.Series
        if hasattr(x_values, "index") and not hasattr(x_values, "columns"):
            missing = [x for x in x_names if x not in x_values.index]
            if missing:
                raise ValueError(f"x_values is missing predictors: {missing}")
            return x_values.loc[x_names].to_numpy(dtype=float)

        # one-row pd.DataFrame
        if hasattr(x_values, "columns"):
            if len(x_values) != 1:
                raise ValueError("x_values DataFrame must have exactly one row.")
            missing = [x for x in x_names if x not in x_values.columns]
            if missing:
                raise ValueError(f"x_values is missing predictors: {missing}")
            return x_values.loc[:, x_names].iloc[0].to_numpy(dtype=float)

        raise TypeError("x_values must be a dict, pd.Series, or one-row pd.DataFrame.")

    def get_group_param(base_name, delta_name, x_names):
        base = post[base_name].transpose("sample").values[:, None]

        if x_names is None:
            return base

        if delta_name not in post:
            raise ValueError(f"{delta_name} not found in posterior, but {x_names=} was supplied.")

        x_vec = get_x_vector(x_names)

        # Find predictor dimension automatically
        delta_da = post[delta_name]

        pred_dims = [d for d in delta_da.dims if d != "sample"]

        if len(pred_dims) != 1:
            raise ValueError(
                f"Expected {delta_name} to have one predictor dimension plus sample, but found dims {delta_da.dims}."
            )

        pred_dim = pred_dims[0]

        # Force shape: n_draws x n_predictors
        delta = delta_da.transpose("sample", pred_dim).values

        if delta.shape[1] != len(x_vec):
            raise ValueError(
                f"{delta_name} has {delta.shape[1]} coefficients, but {len(x_vec)} x-values were selected from x_names."
            )

        return base + (delta @ x_vec)[:, None]

    mu_g00 = get_group_param("mu_g_loc", "delta_mu_g_loc", x_names_mu_g)
    mu_h00 = get_group_param("mu_h_loc", "delta_mu_h_loc", x_names_mu_h)
    sigma_g00 = get_group_param("sigma_g_loc", "delta_sigma_g_loc", x_names_sigma_g)
    sigma_h00 = get_group_param("sigma_h_loc", "delta_sigma_h_loc", x_names_sigma_h)

    return {
        "mu_h": np.mean(expit(mu_h00)),
        "sigma_h": np.mean(expit(sigma_h00)),
        "mu_g": np.mean(expit(mu_g00)),
        "sigma_g": np.mean(expit(sigma_g00)),
    }


def plot_dists(
    dist_params,
    time_grid,
    labels=[],
    colors=[["indigo", "seagreen"], ["blueviolet", "mediumseagreen"]],
    linestyle=["-"],
    linewidth=1,
    ax=None,
):
    # plots response preparation dists
    # fit: model object
    # t: time grid
    # labels: list of values for whatever the difference is on (e.g., young vs old adults)
    if not isinstance(dist_params, list):
        dist_params = [dist_params]

    for i, params in enumerate(dist_params):
        y_g = st.norm.pdf(time_grid, params["mu_g"], params["sigma_g"])
        y_h = st.norm.pdf(time_grid, params["mu_h"], params["sigma_h"])

        ax.plot(
            time_grid, y_h, color=colors[i][0], label=labels[i] + ", habit", linewidth=linewidth, linestyle=linestyle[i]
        )
        ax.plot(
            time_grid, y_g, color=colors[i][1], label=labels[i] + ", goal", linewidth=linewidth, linestyle=linestyle[i]
        )

    # ax.set_xlabel("time")
    ax.set_ylabel("density")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    # ax.get_yaxis().set_visible(False)
    ax.set_yticks([])
    ax.set_yticklabels([])
    ax.legend(fontsize="x-small")

    return ax
