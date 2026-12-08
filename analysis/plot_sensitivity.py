import sys
from pyprojroot import here
sys.path.append(str(here()))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from equilibrium import get_matchup_equilibrium

OTHER_TEAMS = [
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "TOR", "UTA", "WAS"
]


NOTABLE_PLAYERS = {
    "SAS": ["V. Wembanyama", "D. Fox", "S. Castle", "D. Vassell"],
    "OKC": ["S. Gilgeous-Alexander", "C. Holmgren"],
    "DEN": [],
    "BOS": ["J. Brown"],
    "LAL": ["L. Doncic", "L. James"],
    "DAL": ["K. Irving", "A. Davis"],
    "MIL": ["G. Antetokounmpo"],
    "MIN": [],
    "GSW": ["S. Curry"],
    "NYK": ["J. Brunson"],
    "CLE": ["D. Mitchell", "E. Mobley"],
    "PHX": ["D. Booker"],
    "MEM": [],
    "HOU": [],
    "PHI": ["J. Embiid", "T. Maxey"],
    "IND": ["P. Siakam"],
    "ORL": ["F. Wagner"],
    "LAC": ["K. Leonard"],
    "SAC": ["D. Sabonis"],
    "MIA": ["B. Adebayo"],
    "ATL": [],
    "DET": ["C. Cunningham"],
    "CHA": ["L. Ball"],
    "TOR": ["S. Barnes"],
}


def solve_constrained_zero_sum(M, lineups_A, lineups_B, max_mins_A, max_mins_B):
   
    n_A, n_B = M.shape
    players_A = sorted({p for lup in lineups_A for p in lup})
    players_B = sorted({p for lup in lineups_B for p in lup})
    n_pA, n_pB = len(players_A), len(players_B)

    B_mat = np.zeros((n_pB, n_B))
    for k, p in enumerate(players_B):
        for j, lup in enumerate(lineups_B):
            if p in lup:
                B_mat[k, j] = 1.0

    b_caps = np.array([max_mins_B[p] for p in players_B])
    c = np.concatenate([np.zeros(n_A), [-1.0], b_caps])

    A_game = np.hstack([-M.T, np.ones((n_B, 1)), -B_mat.T])
    b_game = np.zeros(n_B)

    A_pA = np.zeros((n_pA, n_A + 1 + n_pB))
    b_pA = np.zeros(n_pA)
    for k, p in enumerate(players_A):
        for i, lup in enumerate(lineups_A):
            if p in lup:
                A_pA[k, i] = 1.0
        b_pA[k] = max_mins_A[p]

    A_ub = np.vstack([A_game, A_pA])
    b_ub = np.concatenate([b_game, b_pA])

    A_eq = np.zeros((1, n_A + 1 + n_pB))
    A_eq[0, :n_A] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0, None)] * n_A + [(None, None)] + [(0, None)] * n_pB
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    return -res.fun if res.success else np.nan


def collect_star_sensitivity(season=2026, top_k=30, base_mins=38.0, restricted_mins=26.0):
 
    base_cap = base_mins / 48.0
    low_cap = restricted_mins / 48.0
    records = []

    sas_deltas = {p: [] for p in NOTABLE_PLAYERS.get("SAS", [])}
    sas_base_vals = []

    for opp in OTHER_TEAMS:
        eq, _, _, _ = get_matchup_equilibrium("SAS", opp, season=season, top_k=top_k)
        M = eq.M
        lineups_A = eq.lineups_A
        lineups_B = eq.lineups_B

        players_A = sorted({p for lup in lineups_A for p in lup})
        players_B = sorted({p for lup in lineups_B for p in lup})

        caps_A = {p: base_cap for p in players_A}
        caps_B = {p: base_cap for p in players_B}


        sas_base = solve_constrained_zero_sum(M, lineups_A, lineups_B, caps_A, caps_B)
        sas_base_vals.append(sas_base)

        for star in NOTABLE_PLAYERS.get(opp, []):
            if star not in caps_B:
                continue
            mod_caps_B = caps_B.copy()
            mod_caps_B[star] = low_cap
            new_sas_val = solve_constrained_zero_sum(M, lineups_A, lineups_B, caps_A, mod_caps_B)
            
        
            opp_loss = new_sas_val - sas_base
            if not np.isnan(opp_loss):
                records.append({
                    "player": star,
                    "team": opp,
                    "team_val_vs_sas": -sas_base,  
                    "sensitivity_loss": opp_loss,  
                    "is_sas": False
                })


        for star in NOTABLE_PLAYERS.get("SAS", []):
            if star not in caps_A:
                continue
            mod_caps_A = caps_A.copy()
            mod_caps_A[star] = low_cap
            new_sas_val = solve_constrained_zero_sum(M, lineups_A, lineups_B, mod_caps_A, caps_B)
            sas_loss = sas_base - new_sas_val
            if not np.isnan(sas_loss):
                sas_deltas[star].append(sas_loss)


    avg_sas_val = np.mean(sas_base_vals)
    for star, losses in sas_deltas.items():
        if losses:
            records.append({
                "player": star,
                "team": "SAS",
                "team_val_vs_sas": avg_sas_val,
                "sensitivity_loss": np.mean(losses),
                "is_sas": True
            })

    return pd.DataFrame(records)


def plot_star_sensitivity(df, base_mins=38.0, restricted_mins=26.0):
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)

    opp_df = df[~df["is_sas"]]
    sas_df = df[df["is_sas"]]


    ax.scatter(
        opp_df["team_val_vs_sas"], opp_df["sensitivity_loss"],
        c="#2b5c8f", s=75, alpha=0.85, edgecolors="white", linewidth=0.8,
        label="Opposing Stars (vs. SAS)"
    )
    ax.scatter(
        sas_df["team_val_vs_sas"], sas_df["sensitivity_loss"],
        c="#c43c35", s=110, marker="D", edgecolors="white", linewidth=0.8,
        label="SAS Stars (League Avg)"
    )


    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.6)


    for _, row in df.iterrows():
        label = f"{row['player']} ({row['team']})"
        ax.annotate(
            label,
            (row["team_val_vs_sas"], row["sensitivity_loss"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if row["is_sas"] else "normal",
            color="#8a1f1a" if row["is_sas"] else "#1f2937"
        )

    ax.set_title(
        f"Team Game Value vs. SAS vs. Star Minute Sensitivity ({int(base_mins)}m → {int(restricted_mins)}m Cap)",
        fontsize=13, fontweight="bold", pad=14
    )
    ax.set_xlabel("Baseline Team Game Value vs. SAS (Expected Point Differential)", fontsize=11)
    ax.set_ylabel(f"Team Point Differential Drop When Capped at {int(restricted_mins)} Mins", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig("star_sensitivity_vs_sas.png")
    plt.show()


if __name__ == "__main__":
    df_stars = collect_star_sensitivity(season=2026, top_k=30, base_mins=38.0, restricted_mins=26.0)
    print(df_stars.sort_values("sensitivity_loss", ascending=False).to_string(index=False))
    plot_star_sensitivity(df_stars, base_mins=38.0, restricted_mins=26.0)
