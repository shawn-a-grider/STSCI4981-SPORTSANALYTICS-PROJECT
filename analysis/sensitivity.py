import sys
from pyprojroot import here
sys.path.append(str(here()))

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from equilibrium import get_matchup_equilibrium
from model import load_model

OTHER_TEAMS = [
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "TOR", "UTA", "WAS"
]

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

    #    u - sum_k(B_mat[k, j] * w_k) - sum_i(M[i, j] * x_i) <= 0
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

    duals_A = -res.ineqlin.marginals[n_B:] if res.success else np.full(n_pA, np.nan)

    return {
        "success": res.success,
        "game_value": -res.fun if res.success else np.nan,
        "shadow_prices_A": dict(zip(players_A, duals_A))
    }


def run_sas_league_sensitivity(season=2026, top_k=30, base_cap_mins=38.0):
    base_cap = base_cap_mins / 48.0
    
    minute_sweep_records = []
    shadow_price_records = []
    injury_records = []

    for opp in OTHER_TEAMS:
        eq, res, _, _ = get_matchup_equilibrium("SAS", opp, season=season, top_k=top_k)
        M = eq.M
        lineups_A = eq.lineups_A  
        lineups_B = eq.lineups_B

        players_A = sorted({p for lup in lineups_A for p in lup})
        players_B = sorted({p for lup in lineups_B for p in lup})

        base_caps_A = {p: base_cap for p in players_A}
        base_caps_B = {p: base_cap for p in players_B}
        base_out = solve_constrained_zero_sum(M, lineups_A, lineups_B, base_caps_A, base_caps_B)
        base_val = base_out["game_value"]

   
        for p, sp in base_out["shadow_prices_A"].items():
            shadow_price_records.append({
                "opponent": opp,
                "player": p,
                "pts_per_extra_min": sp / 48.0
            })

        
        for cap_m in [32.0, 35.0, 38.0, 41.0, 44.0]:
            caps_A = {p: cap_m / 48.0 for p in players_A}
            out = solve_constrained_zero_sum(M, lineups_A, lineups_B, caps_A, base_caps_B)
            minute_sweep_records.append({
                "opponent": opp,
                "sas_max_mins": cap_m,
                "game_value": out["game_value"],
                "delta_vs_38": out["game_value"] - base_val
            })

      
        for p in players_A:
            caps_A = base_caps_A.copy()
            caps_A[p] = 0.0
            out = solve_constrained_zero_sum(M, lineups_A, lineups_B, caps_A, base_caps_B)
            injury_records.append({
                "opponent": opp,
                "injured_player": p,
                "feasible": out["success"],
                "new_game_value": out["game_value"],
                "delta": out["game_value"] - base_val if out["success"] else np.nan
            })

    df_sweep = pd.DataFrame(minute_sweep_records)
    print("=== 1. SAS Average Game Value Across All 29 Opponents by Minute Cap ===")
    print(df_sweep.groupby("sas_max_mins")[["game_value", "delta_vs_38"]].mean())

    df_sp = pd.DataFrame(shadow_price_records)
    print("\n=== 2. SAS Player Shadow Prices (Avg Pts Gained per +1 Extra Min Cap) ===")
    print(df_sp.groupby("player")["pts_per_extra_min"].agg(["mean", "max"]).sort_values("mean", ascending=False))

    df_inj = pd.DataFrame(injury_records)
    print("\n=== 3. SAS Leave-One-Out Injury Impact (Across Feasible Opponents) ===")
    summary_inj = df_inj.groupby("injured_player").agg(
        feasible_opponents=("feasible", "sum"),
        avg_delta=("delta", "mean"),
        worst_delta=("delta", "min"),
        worst_opp=("opponent", lambda s: s.loc[df_inj.loc[s.index, "delta"].idxmin()] if df_inj.loc[s.index, "delta"].notna().any() else "N/A")
    ).sort_values("avg_delta")
    print(summary_inj)

if __name__ == "__main__":
    run_sas_league_sensitivity(season=2026, top_k=30)
