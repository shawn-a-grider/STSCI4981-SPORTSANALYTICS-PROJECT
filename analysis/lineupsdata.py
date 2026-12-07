from collections import Counter
import pandas as pd
import sys
from pyprojroot import here
sys.path.append(str(here()))
from data.create_parquet import load_season

def get_team_lineup_stats(
    year: int,
    team_name: str,
    top_k: int = 50,
    exclude_stoppages: bool = True,
) -> tuple[list[tuple[str, ...]], pd.Series]:

    df = load_season(year)

    if exclude_stoppages and "base_state" in df.columns:
        df = df[df["base_state"] != "stoppage"]

    lineup_counts = Counter()
    t1_lineups = df.loc[df["team1"] == team_name, "team1_lineup"]
    for lu in t1_lineups:
        if lu is not None and len(lu) == 5:
            lineup_counts[tuple(sorted(lu))] += 1

    t2_lineups = df.loc[df["team2"] == team_name, "team2_lineup"]
    for lu in t2_lineups:
        if lu is not None and len(lu) == 5:
            lineup_counts[tuple(sorted(lu))] += 1

    if not lineup_counts:
        available_teams = sorted(set(df["team1"].dropna()).union(set(df["team2"].dropna())))
        raise ValueError(
            f"No 5-man lineups found for team '{team_name}'. "
            f"Available teams in dataset: {available_teams}"
        )

    top_items = lineup_counts.most_common(top_k)
    lineups = [lu for lu, _ in top_items]

    total_states = sum(count for _, count in top_items)
    p_obs = pd.Series(
        {lu: count / total_states for lu, count in top_items},
        name=f"{team_name}_p_obs",
    )

    return lineups, p_obs


def get_all_teams_top_lineups(
    parquet_path: str,
    top_k: int = 50,
    exclude_stoppages: bool = True,
) -> dict[str, tuple[list[tuple[str, ...]], pd.Series]]:

    df = pd.read_parquet(parquet_path)
    teams = sorted(set(df["team1"].dropna()).union(set(df["team2"].dropna())))

    results = {}
    for tm in teams:
        results[tm] = get_team_lineup_stats(
            year=2026,
            team_name=tm,
            top_k=top_k,
            exclude_stoppages=exclude_stoppages,
        )
    return results


if __name__ == "__main__":


    den_lineups, den_p_obs = get_team_lineup_stats(2026, "DEN", top_k=50)
    bkn_lineups, bkn_p_obs = get_team_lineup_stats(2026, "BKN", top_k=50)
    okc_lineups, okc_p_obs = get_team_lineup_stats(2026, "OKC", top_k=50)

    print(f"Extracted {len(den_lineups)} lineups for DEN (Top lineup share: {den_p_obs.iloc[0]:.1%})")
    for i, (lu, share) in enumerate(den_p_obs.head(5).items(), 1):
        print(f"  {i}. {share*100:5.1f}% | {', '.join(lu)}")
    print(f"Extracted {len(okc_lineups)} lineups for OKC (Top lineup share: {okc_p_obs.iloc[0]:.1%})")
    for i, (lu, share) in enumerate(okc_p_obs.head(5).items(), 1):
        print(f"  {i}. {share*100:5.1f}% | {', '.join(lu)}")
        

