import sys
from pyprojroot import here
sys.path.append(str(here()))
from data.create_parquet import load_season
import numpy as np
import pandas as pd
import sklearn
sklearn.set_config(enable_metadata_routing=True)
from sklearn.linear_model import LogisticRegression 
from sklearn.linear_model import LogisticRegressionCV
from baseline_chain import normalize_state
from sklearn.model_selection import GroupKFold
from scipy.sparse import diags
import joblib
from pathlib import Path
from pyprojroot import here
from scipy.sparse import csr_matrix
from sklearn.metrics import log_loss, make_scorer
from sklearn.model_selection import StratifiedGroupKFold


def get_exposure_weights(X, tau=300.0, alpha=0.5):
    if tau <= 0:
        return np.ones(X.shape[1], dtype=np.float32)
    counts = np.asarray(X.sum(axis=0)).ravel()
    return np.power(counts / (counts + tau), alpha).astype(np.float32)

def apply_weights(X, weights):
    return X @ diags(weights)


def encode_lineups(team_lups, opp_lups, player_to_idx):
    n_rows = len(team_lups)
    n_p = len(player_to_idx)
    
    rows, cols = [], []
    for i, (t_lup, o_lup) in enumerate(zip(team_lups, opp_lups)):
        t_cols = [player_to_idx[p] for p in t_lup if p in player_to_idx]
        o_cols = [n_p + player_to_idx[p] for p in o_lup if p in player_to_idx]
        
        c = t_cols + o_cols
        rows.extend([i] * len(c))
        cols.extend(c)
        
    data = np.ones(len(rows), dtype=np.float32)
    return csr_matrix((data, (rows, cols)), shape=(n_rows, 2 * n_p))

def prepare_training_transitions(df):
    valid = df.dropna(subset=["gameid", "core_state", "next_state", "team1_lineup", "team2_lineup"]).copy()


    def perspective(valid, is_t1: bool):
        flag_series = pd.Series(is_t1, index=valid.index)
        return pd.DataFrame({
            "gameid": valid["gameid"],
            "team_core_state": normalize_state(valid["core_state"], flag_series),
            "team_next_state": normalize_state(valid["next_state"], flag_series),
            "team_lineup": valid["team1_lineup"] if is_t1 else valid["team2_lineup"],
            "opp_lineup": valid["team2_lineup"] if is_t1 else valid["team1_lineup"],
        })

    df1 = perspective(valid, True)
    df2 = perspective(valid, False)

    return pd.concat([df1, df2], ignore_index=True)


def training_data_set(df):
    new_df = prepare_training_transitions(df)
    return new_df

def statelist(training_df):
    return sorted(set(training_df["team_core_state"]).union(training_df["team_next_state"]))

def playerslist(training_df):
    return sorted({p for lup in training_df["team_lineup"] for p in lup}.union(
                  {p for lup in training_df["opp_lineup"] for p in lup}))


def fit_lineup_markov_model(df, tau=300.0):
    train_df = training_data_set(df)
    all_states = statelist(train_df)
    all_players = playerslist(train_df)
    player_to_idx = {p: i for i, p in enumerate(all_players)}

    X_all = encode_lineups(train_df["team_lineup"], train_df["opp_lineup"], player_to_idx)
    y_all = train_df["team_next_state"].values
    games_all = train_df["gameid"].values

    state_models = {}
    for state, idx in train_df.groupby("team_core_state").indices.items():
        print("Fitting model for:", state)
        y = y_all[idx]
        unique_next = np.unique(y)
        
        if len(unique_next) < 2:
            state_models[state] = unique_next[0]
            continue

        X_raw = X_all[idx]
        games = games_all[idx]
        weights = get_exposure_weights(X_raw, tau=tau)
        X_weighted = apply_weights(X_raw, weights)

        class_game_counts = (
            pd.DataFrame({"y": y, "g": games})
            .groupby("y")["g"]
            .nunique()
        )
        can_cv = (len(np.unique(games)) >= 5) and (class_game_counts.min() >= 2)

        if can_cv:
            n_splits = min(5, int(class_game_counts.min()))
            scorer = make_scorer(
                log_loss,
                response_method="predict_proba",
                greater_is_better=False,
                labels=unique_next
            )
            clf = LogisticRegressionCV(
                Cs=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
                cv=StratifiedGroupKFold(n_splits=n_splits),
                scoring=scorer,
                solver="lbfgs",
                max_iter=200,
                n_jobs=-1
            )
            clf.fit(X_weighted, y, groups=games)
        else:
            clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=200)
            clf.fit(X_weighted, y)


        state_models[state] = (clf, weights)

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
    X_query = encode_lineups([team_lineup], [opp_lineup], model_bundle["player_to_idx"])

    transition_matrix = pd.DataFrame(0.0, index=all_states, columns=all_states)

    for state in all_states:
        model = model_bundle["models"].get(state)
        if model is None:
            continue
        if isinstance(model, str):
            transition_matrix.loc[state, model] = 1.0

        else:
            clf, weights = model
            probs = clf.predict_proba(apply_weights(X_query, weights))[0]
            for cls, prob in zip(clf.classes_, probs):
                transition_matrix.loc[state, cls] = prob

    return transition_matrix


def save_model(model_bundle, name):
    out_dir = here("saved_models")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, out_dir / f"{name}.joblib", compress=3)

def load_model(name):
    return joblib.load(here("saved_models") / f"{name}.joblib")


if __name__ == "__main__":

    model_path = here("saved_models/season_2026.joblib")

    if model_path.exists():
        model_bundle = load_model("season_2026")
    else:
        df = load_season(2026)
        model_bundle = fit_lineup_markov_model(df, tau=300.0)
        save_model(model_bundle, "season_2026")
