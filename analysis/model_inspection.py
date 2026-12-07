import sys
from pyprojroot import here
sys.path.append(str(here()))

import numpy as np
from model import load_model, predict_lineup_matrix, save_model, encode_lineups

model_bundle = load_model("season_2026")
model_bundle.pop("encode_lineups", None)
save_model(model_bundle, "season_2026")



all_states = model_bundle["all_states"]
all_players = list(model_bundle["player_to_idx"].keys())

print("States:", all_states)
print("Total players:", len(all_players))
print("Sample players:", all_players[:10])



# matrix = predict_lineup_matrix(model_bundle, team_lineup, opp_lineup)
# print("\nPredicted Transition Matrix:")
# print(matrix.round(3))

print("\nModel Summary per State:")
for state, model in model_bundle["models"].items():
    if isinstance(model, str):
        print(f"  {state}: deterministic -> {model}")
    elif hasattr(model[0], "C_"):
        print(f"  {state}: CV best C = {model[0].C_[0]}")
    else:
        print(f"  {state}: fallback LogisticRegression (C=0.5)")



good_lineup = ["J. Murray", "C. Braun", "C. Johnson", "A. Gordon", "N. Jokic"]
bad_lineup  = ["E. Demin", "C. Thomas", "T. Mann", "M. Porter Jr.", "N. Claxton"]

good_lineup_2 = ["C. Cunningham", "A. Thompson", "D. Robinson", "T. Harris", "J. Duren"]
bad_lineup_2  = ["E. Demin", "T. Mann", "M. Porter Jr.", "N. Clowney", "N. Claxton"]


mat_good_vs_bad = predict_lineup_matrix(model_bundle, good_lineup, bad_lineup)
mat_bad_vs_good = predict_lineup_matrix(model_bundle, bad_lineup, good_lineup)

import pandas as pd

def stationary_distribution(P_df):
    eigvals, eigvecs = np.linalg.eig(P_df.values.T)
    idx = np.argmin(np.abs(eigvals - 1.0))
    pi = np.real(eigvecs[:, idx])
    return pd.Series(pi / pi.sum(), index=P_df.index)

print(stationary_distribution(mat_good_vs_bad))
print(stationary_distribution(mat_bad_vs_good))
