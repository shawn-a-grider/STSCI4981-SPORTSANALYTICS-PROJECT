import numpy as np
from model import predict_lineup_matrix, load_model

def mcclt_point_diff_se(P_df, reward_dict, horizons=(25, 300, 2100)):
  
    states = list(P_df.index)
    P = P_df.values
    k = len(states)
    r = np.array([reward_dict.get(s, 0.0) for s in states])

   
    eigvals, eigvecs = np.linalg.eig(P.T)
    pi = np.real(eigvecs[:, np.isclose(eigvals, 1.0)][:, 0])
    pi = pi / pi.sum()

    Z = np.linalg.inv(np.eye(k) - P + np.outer(np.ones(k), pi))
    Sigma = (
        np.diag(pi) @ Z
        + Z.T @ np.diag(pi)
        - np.diag(pi)
        - np.outer(pi, pi)
    )

    sigma_sq_step = float(r.T @ Sigma @ r)
    sigma_step = np.sqrt(sigma_sq_step)


    results = {}
    for N in horizons:
        se_total_pts = np.sqrt(N) * sigma_step

        se_rate = sigma_step / np.sqrt(N)
        results[f"N={N}_transitions"] = {
            "SE_per_transition_rate (1/sqrt(N))": round(se_rate, 5),
            "SE_total_game_margin_pts": round(se_total_pts, 2),
        }
    return results

rewards = {
    "TEAM_made_2pt": 2.0,
    "TEAM_made_3pt": 3.0,
    "TEAM_free_throw": 1.0,
    "OPP_made_2pt": -2.0,
    "OPP_made_3pt": -3.0,
    "OPP_free_throw": -1.0,
}

model_bundle = load_model("season_2026")

P0_df = predict_lineup_matrix(model_bundle, ["D. Fox", "S. Castle", "D. Harper", "D. Vassell", "V. Wembanyama"], ["S. Gilgeous-Alexander", "A. Caruso", "A. Mitchell", "K. Williams", "I. Hartenstein"])
print(mcclt_point_diff_se(P0_df, rewards))


import matplotlib.pyplot as plt

def plot_mcclt_convergence(P_df, reward_dict, title_label="Spurs vs. Thunder"):
    states = list(P_df.index)
    P = P_df.values
    k = len(states)
    r = np.array([reward_dict.get(s, 0.0) for s in states])

    # Stationary distribution & fundamental matrix
    eigvals, eigvecs = np.linalg.eig(P.T)
    pi = np.real(eigvecs[:, np.isclose(eigvals, 1.0)][:, 0])
    pi = pi / pi.sum()

    Z = np.linalg.inv(np.eye(k) - P + np.outer(np.ones(k), pi))
    Sigma = np.diag(pi) @ Z + Z.T @ np.diag(pi) - np.diag(pi) - np.outer(pi, pi)

    mu_step = float(pi @ r)                  # Expected margin per transition
    sigma_step = float(np.sqrt(r.T @ Sigma @ r))  # Asymptotic std dev per transition

    # Convert to Points per 100 Transitions for easy basketball interpretation
    mu_100 = 100.0 * mu_step
    N_grid = np.linspace(15, 2200, 500)
    se_100 = 100.0 * (sigma_step / np.sqrt(N_grid))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    # --- Panel 1: O(1/sqrt(N)) Rate Convergence ---
    ax1.axhline(mu_100, color="#1f77b4", lw=2, label=f"Stationary Expectation ({mu_100:+.2f} pts/100 trans)")
    ax1.fill_between(N_grid, mu_100 - se_100, mu_100 + se_100, color="#1f77b4", alpha=0.25, label="±1 SE  [O(1/√N)]")
    ax1.fill_between(N_grid, mu_100 - 1.96 * se_100, mu_100 + 1.96 * se_100, color="#1f77b4", alpha=0.10, label="±1.96 SE (95% Band)")

    milestones = [(25, "Stint\n(N=25)"), (300, "1 Game\n(N=300)"), (2100, "7-Game Series\n(N=2100)")]
    for n_val, lbl in milestones:
        se_val = 100.0 * (sigma_step / np.sqrt(n_val))
        ax1.axvline(n_val, color="gray", ls="--", lw=1, alpha=0.7)
        ax1.errorbar(n_val, mu_100, yerr=se_val, fmt="o", color="#d62728", capsize=4, zorder=5)
        ax1.annotate(
            f"{lbl}\n±{se_val:.1f}",
            xy=(n_val, mu_100 + se_val),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#333333"
        )

    ax1.set_title("Empirical Margin Convergence Rate  O(1/√N)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of State Transitions (N)", fontsize=9.5)
    ax1.set_ylabel("Net Points per 100 Transitions", fontsize=9.5)
    ax1.set_ylim(mu_100 - 38, mu_100 + 44)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8)

    # --- Panel 2: Single-Game Cumulative Score Envelope (N = 1 to 300) ---
    n_game = np.arange(1, 301)
    cum_mean = n_game * mu_step
    cum_se = np.sqrt(n_game) * sigma_step

    ax2.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax2.plot(n_game, cum_mean, color="#2ca02c", lw=2, label=f"Expected Margin ({cum_mean[-1]:+.1f} pts at N=300)")
    ax2.fill_between(n_game, cum_mean - cum_se, cum_mean + cum_se, color="#2ca02c", alpha=0.25, label=f"±1 SE (±{cum_se[-1]:.1f} pts at N=300)")
    ax2.fill_between(n_game, cum_mean - 1.96 * cum_se, cum_mean + 1.96 * cum_se, color="#2ca02c", alpha=0.10, label="±1.96 SE (95% Band)")

    ax2.set_title("Single-Game Cumulative Score Dispersion  O(√N)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Transitions Within Single Game (N)", fontsize=9.5)
    ax2.set_ylabel("Cumulative Point Differential", fontsize=9.5)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle(f"Markov Chain CLT Variance & Convergence — {title_label}", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("mcclt_convergence.png", dpi=300, bbox_inches="tight")
    plt.show()

# Add directly at the bottom of your script:
plot_mcclt_convergence(P0_df, rewards, title_label="Spurs vs. Thunder")
