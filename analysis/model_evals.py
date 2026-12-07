import joblib
import numpy as np
import pandas as pd
from pyprojroot import here
from model import predict_lineup_matrix


model_bundle = joblib.load(here("saved_models") / "season_2026.joblib")


def analytical_state_covariance(model_bundle):

    all_states = model_bundle["all_states"]
    n_states = len(all_states)
    state_to_idx = {s: i for i, s in enumerate(all_states)}
    n_players = len(model_bundle["player_to_idx"])

    # 1. Get baseline transition matrix P0 (empty lineups -> intercept only)
    P0 = predict_lineup_matrix(model_bundle, [], []).values

    # 2. Stationary distribution pi0 and Fundamental Matrix Z = (I - P0 + 1*pi0^T)^(-1)
    eigvals, eigvecs = np.linalg.eig(P0.T)
    pi0 = np.real(eigvecs[:, np.isclose(eigvals, 1.0)][:, 0])
    pi0 = pi0 / pi0.sum()
    Z = np.linalg.inv(np.eye(n_states) - P0 + np.outer(np.ones(n_states), pi0))

    # 3. Build analytical Jacobian J_p: shape (n_states, 2 * n_players)
    # J_p[j, p] = d(pi_j) / d(player_feature_p)
    n_features = 2 * n_players
    J = np.zeros((n_states, n_features))

    for a_idx, state in enumerate(all_states):
        entry = model_bundle["models"].get(state)
        if entry is None or isinstance(entry, str):
            continue

        clf, weights = entry
        p_row = P0[a_idx]  # baseline row probabilities (n_states,)

        # Map clf.coef_ (n_classes, n_features) into full (n_states, n_features)
        B_full = np.zeros((n_states, n_features))
        for cls_idx, cls_name in enumerate(clf.classes_):
            B_full[state_to_idx[cls_name], :] = clf.coef_[cls_idx] * weights

        # Softmax Jacobian: dP_a / dx = (diag(p_row) - outer(p_row, p_row)) @ B_full
        dP_dx = (np.diag(p_row) - np.outer(p_row, p_row)) @ B_full  # (n_states, n_features)

        # Schweitzer's formula: d(pi)^T = pi_a * (dP_a)^T @ Z
        J += pi0[a_idx] * (Z.T @ dP_dx)

    
    var_p = (5.0 / n_players) * (1.0 - 5.0 / n_players)
    cov_pp = -(5.0 / n_players) * (5.0 / n_players) / (n_players - 1)
    
    Sigma_block = np.full((n_players, n_players), cov_pp)
    np.fill_diagonal(Sigma_block, var_p)
    Sigma_x = np.block([
        [Sigma_block, np.zeros((n_players, n_players))],
        [np.zeros((n_players, n_players)), Sigma_block]
    ])

    Sigma_pi = J @ Sigma_x @ J.T

    # Convert to Correlation Matrix
    std = np.sqrt(np.diag(Sigma_pi))
    Corr_pi = Sigma_pi / np.outer(std, std)

    cov_df = pd.DataFrame(Sigma_pi, index=all_states, columns=all_states)
    corr_df = pd.DataFrame(Corr_pi, index=all_states, columns=all_states)
    return cov_df, corr_df, pd.DataFrame(J, index=all_states)

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)

cov_df, corr_df, J_df = analytical_state_covariance(model_bundle)


import matplotlib.pyplot as plt
import seaborn as sns

cov_df, corr_df, J_df = analytical_state_covariance(model_bundle)

keep_states = [
    s for s in corr_df.index
    if not s.startswith("NEUTRAL_") and not corr_df[s].isna().all()
]

keep_states = sorted(keep_states, key=lambda s: (0 if s.startswith("TEAM_") else 1, s))

filtered_corr = corr_df.loc[keep_states, keep_states]

plt.figure(figsize=(8, 6.5))
sns.heatmap(
    filtered_corr,
    cmap="RdBu_r",
    vmin=-1.0,
    vmax=1.0,
    center=0.0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.5},
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8, "label": "Stationary State Correlation"}
)

n_team = sum(s.startswith("TEAM_") for s in keep_states)
plt.axhline(n_team, color="black", linewidth=1.5)
plt.axvline(n_team, color="black", linewidth=1.5)

plt.title("State Correlation Matrix (Team vs. Opponent Events)", fontsize=13, pad=16)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()

plt.savefig("team_opp_correlation_heatmap.png", dpi=300)
plt.show()
