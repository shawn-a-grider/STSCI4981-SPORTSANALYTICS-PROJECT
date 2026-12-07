import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import cvxpy as cp

from model import load_model, predict_lineup_matrix
from lineupsdata import get_team_lineup_stats

from data.create_parquet import load_season

CANONICAL_PAYOFFS = {
    "TEAM_made_2pt": 2.0,
    "TEAM_made_3pt": 3.0,
    "TEAM_free_throw": 1.0,
    "OPP_made_2pt": -2.0,
    "OPP_made_3pt": -3.0,
    "OPP_free_throw": -1.0,
}


def build_payoff_vector(all_states: list[str], ft_prob: float = 1.0) -> np.ndarray:
    payoffs = CANONICAL_PAYOFFS.copy()
    payoffs["TEAM_free_throw"] = 1.0 * ft_prob
    payoffs["OPP_free_throw"] = -1.0 * ft_prob
    return np.array([payoffs.get(s, 0.0) for s in all_states], dtype=float)


def get_stationary_dist(P: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    v = np.real(eigvecs[:, idx])
    return v / v.sum()


class MatchupEquilibrium:
    def __init__(
        self,
        model_bundle: dict,
        predict_fn,
        lineups_A: list[list[str] | tuple[str, ...]],
        lineups_B: list[list[str] | tuple[str, ...]],
        default_max_min: float = 38.0 / 48.0,
        ft_prob: float = 1.0,
        precomputed_M: np.ndarray | None = None,
    ):
        self.lineups_A = [tuple(l) for l in lineups_A]
        self.lineups_B = [tuple(l) for l in lineups_B]
        self.roster_A = sorted({p for l in self.lineups_A for p in l})
        self.roster_B = sorted({p for l in self.lineups_B for p in l})
        self.default_max_min = default_max_min
        self.ft_prob = ft_prob

        self.m_vec = build_payoff_vector(model_bundle["all_states"], ft_prob=ft_prob)
        self.A_inc = np.array([[1.0 if u in l else 0.0 for l in self.lineups_A] for u in self.roster_A])
        self.B_inc = np.array([[1.0 if w in l else 0.0 for l in self.lineups_B] for w in self.roster_B])

        if precomputed_M is not None:
            self.M = precomputed_M
        else:
            m_len, n_len = len(self.lineups_A), len(self.lineups_B)
            self.M = np.zeros((m_len, n_len), dtype=float)
            for i, l_A in enumerate(self.lineups_A):
                for j, l_B in enumerate(self.lineups_B):
                    P_df = predict_fn(model_bundle, list(l_A), list(l_B))
                    v = get_stationary_dist(P_df.values)
                    self.M[i, j] = np.dot(v, self.m_vec)

    def save(self, filepath: str | Path) -> None:
    
        payload = {
            "lineups_A": self.lineups_A,
            "lineups_B": self.lineups_B,
            "default_max_min": self.default_max_min,
            "ft_prob": self.ft_prob,
            "m_vec": self.m_vec,
            "M": self.M,
        }
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, filepath: str | Path) -> "MatchupEquilibrium":

        with open(filepath, "rb") as f:
            payload = pickle.load(f)

        obj = cls.__new__(cls)
        obj.lineups_A = payload["lineups_A"]
        obj.lineups_B = payload["lineups_B"]
        obj.roster_A = sorted({p for l in obj.lineups_A for p in l})
        obj.roster_B = sorted({p for l in obj.lineups_B for p in l})
        obj.default_max_min = payload["default_max_min"]
        obj.ft_prob = payload["ft_prob"]
        obj.m_vec = payload["m_vec"]
        obj.M = payload["M"]
        obj.A_inc = np.array([[1.0 if u in l else 0.0 for l in obj.lineups_A] for u in obj.roster_A])
        obj.B_inc = np.array([[1.0 if w in l else 0.0 for l in obj.lineups_B] for w in obj.roster_B])
        return obj

    def solve(
        self,
        overrides_A: dict[str, float] | None = None,
        overrides_B: dict[str, float] | None = None,
        default_max_A: float | None = None,
        default_max_B: float | None = None,
    ) -> dict:
        overrides_A = overrides_A or {}
        overrides_B = overrides_B or {}
        base_A = default_max_A if default_max_A is not None else self.default_max_min
        base_B = default_max_B if default_max_B is not None else self.default_max_min

        cap_A = np.array([overrides_A.get(u, base_A) for u in self.roster_A], dtype=float)
        cap_B = np.array([overrides_B.get(w, base_B) for w in self.roster_B], dtype=float)

        if cap_A.sum() < 5.0 or cap_B.sum() < 5.0:
            raise ValueError("Infeasible minutes cap: sum of max minutes must be >= 5.0 (240 player-mins).")

        m, n = self.M.shape
        solver = cp.HIGHS if "HIGHS" in cp.installed_solvers() else cp.SCS

        p = cp.Variable(m, nonneg=True)
        v_A = cp.Variable()
        y_B = cp.Variable(len(self.roster_B), nonneg=True)
        prob_A = cp.Problem(
            cp.Maximize(v_A - cap_B @ y_B),
            [self.M.T @ p + self.B_inc.T @ y_B >= v_A, cp.sum(p) == 1.0, self.A_inc @ p <= cap_A],
        )
        prob_A.solve(solver=solver)

        q = cp.Variable(n, nonneg=True)
        v_B = cp.Variable()
        y_A = cp.Variable(len(self.roster_A), nonneg=True)
        prob_B = cp.Problem(
            cp.Minimize(v_B + cap_A @ y_A),
            [self.M @ q - self.A_inc.T @ y_A <= v_B, cp.sum(q) == 1.0, self.B_inc @ q <= cap_B],
        )
        prob_B.solve(solver=solver)

        return {
            "game_value": float(prob_A.value),
            "p_star": pd.Series(np.round(p.value, 4), index=self.lineups_A),
            "q_star": pd.Series(np.round(q.value, 4), index=self.lineups_B),
            "minutes_A": pd.Series(np.round((self.A_inc @ p.value) * 48, 2), index=self.roster_A),
            "minutes_B": pd.Series(np.round((self.B_inc @ q.value) * 48, 2), index=self.roster_B),
        }


def get_matchup_equilibrium(
    team_A: str,
    team_B: str,
    parquet_path: str,
    model_name: str = "season_2026",
    top_k: int = 30,
    default_max_min: float = 38.0 / 48.0,
    cache_dir: str = "cache/matchups",
    force_recompute: bool = False,
) -> tuple[MatchupEquilibrium, dict, pd.Series, pd.Series]:

    lineups_A, p_obs_A = get_team_lineup_stats(parquet_path, team_A, top_k=top_k)
    lineups_B, p_obs_B = get_team_lineup_stats(parquet_path, team_B, top_k=top_k)

    cache_file = Path(cache_dir) / f"{model_name}_{team_A}_vs_{team_B}_top{top_k}.pkl"

    if cache_file.exists() and not force_recompute:
        eq = MatchupEquilibrium.load(cache_file)
    else:
        bundle = load_model(model_name)
        eq = MatchupEquilibrium(
            bundle,
            predict_lineup_matrix,
            lineups_A,
            lineups_B,
            default_max_min=default_max_min,
        )
        eq.save(cache_file)

    res = eq.solve()
    return eq, res, p_obs_A, p_obs_B




def get_matchup_equilibrium(
    team_A: str,
    team_B: str,
    season: int = 2026,
    top_k: int = 30,
    default_max_min: float = 38.0 / 48.0,
    ft_prob: float = 1.0,
    cache_dir: str = "cache/matchups",
    force_recompute: bool = False,
) -> tuple[MatchupEquilibrium, dict, pd.Series, pd.Series]:


    lineups_A, p_obs_A = get_team_lineup_stats(season, team_A, top_k=top_k)
    lineups_B, p_obs_B = get_team_lineup_stats(season, team_B, top_k=top_k)

    model_name = f"season_{season}"
    cache_file = Path(cache_dir) / f"{model_name}_{team_A}_vs_{team_B}_top{top_k}_ft{ft_prob}.pkl"

    if cache_file.exists() and not force_recompute:
        eq = MatchupEquilibrium.load(cache_file)
    else:
        bundle = load_model(model_name)
        eq = MatchupEquilibrium(
            bundle,
            predict_lineup_matrix,
            lineups_A,
            lineups_B,
            default_max_min=default_max_min,
            ft_prob=ft_prob,
        )
        eq.save(cache_file)

    res = eq.solve()
    return eq, res, p_obs_A, p_obs_B

