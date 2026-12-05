import sys
from pyprojroot import here
sys.path.append(str(here()))
from data.create_parquet import load_season
import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix
from sklearn.linear_model import LogisticRegression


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


def prepare_training_transitions(df):
    valid = df.dropna(subset=["core_state", "next_state", "team1_lineup", "team2_lineup"]).copy()

    def perspective(valid, tx_is_team):
        return pd.DataFrame({
            "team_core_state": normalize_state(valid["core_state"], tx_is_team),
            "team_next_state": normalize_state(valid["next_state"], tx_is_team),
            "team_lineup": valid["team1_lineup"] if tx_is_team else valid["team2_lineup"],
            "opp_lineup": valid["team2_lineup"] if tx_is_team else valid["team1_lineup"],   
        })

    df1 = perspective(valid, pd.Series(True, index=valid.index))
    df2 = perspective(valid, pd.Series(False, index=valid.index))

    return pd.concat([df1, df2], ignore_index=True)

def training_data_set(df):
    new_df = prepare_training_transitions(df)
    return new_df

def statelist(training_df):
    return sorted(set(training_df["team_core_state"]).union(training_df["team_next_state"]))

def playerslist(training_df):
    return sorted({p for lup in training_df["team_lineup"] for p in lup}.union(
                  {p for lup in training_df["opp_lineup"] for p in lup}))

def fit_lineup_markov_model(df, C=0.5):
    train_df = training_data_set(df)
    all_states = statelist(train_df)
    all_players = playerslist(train_df)
    player_to_idx = {p: i for i, p in enumerate(all_players)}

    def encode_lineups(team_lups, opp_lups):
        n_rows = len(team_lups)
        n_p = len(all_players)

        X = lil_matrix((n_rows, 2 * n_p), dtype=np.float32)
        for i, (t_lup, o_lup) in enumerate(zip(team_lups, opp_lups)):
            for p in t_lup:
                if p in player_to_idx:
                    X[i, player_to_idx[p]] = 1.0
            for p in o_lup:
                if p in player_to_idx:
                    X[i, n_p + player_to_idx[p]] = 1.0
        return X.tocsr()

    state_models = {}
    for state, group in train_df.groupby("team_core_state"):
        unique_next = group["team_next_state"].unique()
        if len(unique_next) < 2:
            state_models[state] = unique_next[0]
            continue

        X = encode_lineups(group["team_lineup"], group["opp_lineup"])
        y = group["team_next_state"].values

        clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=500)
        clf.fit(X, y)
        state_models[state] = clf

    return {
        "models": state_models,
        "all_states": all_states,
        "player_to_idx": player_to_idx,
        "encode_lineups": encode_lineups,
    }


def predict_lineup_matrix(model_bundle, team_lineup, opp_lineup=None):
    if opp_lineup is None:
        opp_lineup = []

    all_states = model_bundle["all_states"]
    X_query = model_bundle["encode_lineups"]([team_lineup], [opp_lineup])
    transition_matrix = pd.DataFrame(0.0, index=all_states, columns=all_states)

    for state in all_states:
        model = model_bundle["models"].get(state)
        if model is None:
            continue
        if isinstance(model, str):
            transition_matrix.loc[state, model] = 1.0
        else:
            probs = model.predict_proba(X_query)[0]
            for cls, prob in zip(model.classes_, probs):
                transition_matrix.loc[state, cls] = prob

    return transition_matrix


