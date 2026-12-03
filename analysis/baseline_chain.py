import sys
from turtle import pd
from pyprojroot import here
sys.path.append(str(here()))
from data.create_parquet import load_season
import pandas as pd
import numpy as np


def make_team_markov_chain(df, team_abbr, return_counts: bool = False) :

    def prepare_df(df):

        team_df = df[(df["team1"] == team_abbr) | (df["team2"] == team_abbr)].copy()
        if team_df.empty:
            raise ValueError(f"no games found with '{team_abbr}'")
        return team_df

    
    team_df = prepare_df(df)

    def normalize_state(state_series, is_t1):
        parts = state_series.str.split("_", n=1)
        prefix = parts.str[0]
        action = parts.str[1]

        new_prefix = np.where(
            prefix == "NEUTRAL", "NEUTRAL",
            np.where(
                ((prefix == "T1") & is_t1) | ((prefix == "T2") & (~is_t1)),
                "TEAM",
                "OPP"
            )
        )
        return pd.Series(new_prefix, index=state_series.index) + "_" + action

    is_target_t1 = team_df["team1"] == team_abbr

    def prepare_transitions(df, is_target_t1):
        valid = df.dropna(subset=["core_state", "next_state"]).copy()
        valid["team_core_state"] = normalize_state(valid["core_state"], is_target_t1.loc[valid.index])
        valid["team_next_state"] = normalize_state(valid["next_state"], is_target_t1.loc[valid.index])       
        return valid

    valid = prepare_transitions(team_df, is_target_t1) 

    counts = pd.crosstab(valid["team_core_state"], valid["team_next_state"])
    all_states = sorted(set(counts.index).union(counts.columns))
    counts = counts.reindex(index=all_states, columns=all_states, fill_value=0)

    transition_matrix = counts.div(counts.sum(axis=1), axis=0).fillna(0.0)

    return transition_matrix


def compute_eigendecomposition(df, team):
    P = make_team_markov_chain(df, team)
    eigenvalues, eigenvectors = np.linalg.eig(P.T.values)
    return eigenvalues, eigenvectors

def compute_stationary_distribution(df, team):
    eigenvalues, eigenvectors = compute_eigendecomposition(df, team)
    P = make_team_markov_chain(df, team)
    stationary_vector = eigenvectors[:, np.isclose(eigenvalues, 1)]
    stationary_vector = stationary_vector / stationary_vector.sum()
    stationary_distribution = pd.Series(stationary_vector.flatten(), index=P.index)
    return stationary_distribution

if __name__ == "__main__":
    df = load_season(2026)
    stationary_distribution = compute_stationary_distribution(df, "IND")
    print("Stationary Distribution:")
    print(stationary_distribution)

    stationary_distribution = compute_stationary_distribution(df, "GSW")
    print("Stationary Distribution:")
    print(stationary_distribution)

