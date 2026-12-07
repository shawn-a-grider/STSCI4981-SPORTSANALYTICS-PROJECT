import pandas as pd
import numpy as np
import re

def get_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.lower().str.strip()

def clean_states(path: str) -> pd.DataFrame:

    df = get_data(path)

    make = ["made_shot", "2pt", "3pt", "made shot"]
    miss = ["missed_shot", "heave", "block", "missed shot"]
    turnover = ["turnover", "steal"]
    freethrow = ["freethrow", "free throw"]
    stoppage = ["timeout", "substitution", "instant replay", "period", "ejection", "game"]
    jumpball = ["jump ball", "jumpball"]

    def map(state):
        if state in make:
            return "made_shot"
        elif state in miss:
            return "missed_shot"
        elif state in turnover:
            return "turnover"
        elif state in freethrow:
            return "free_throw" 
        elif state in stoppage:
            return "stoppage"
        elif state in jumpball:
            return "jump_ball"
        else:
            return state


    clean_series = clean_text(df["type"])
    clean_series = clean_series.str.replace(r"\s+", " ", regex=True).replace(["nan", "none", ""], np.nan)

    df["base_state"] = clean_series.apply(map)

    return df.dropna(subset=["base_state"]).copy()



def lineups(path: str) -> pd.DataFrame:

    df = clean_states(path)
    df = df.reset_index(drop=True).copy()
    df["type_clean"] = clean_text(df["type"])

    def get_valid_players(df):
        return df.dropna(subset=["gameid", "team", "player"])

    valid_players = get_valid_players(df)

    def build_player_name_lookup(valid_players: pd.DataFrame) -> dict[tuple, str]:
        name_lookup = {}

        for (gid, tm), grp in valid_players.groupby(["gameid", "team"]):
            for raw_name in grp["player"].unique():
                full_name = str(raw_name).strip()
                parts = full_name.split(". ", 1)
                last_name = parts[1] if len(parts) == 2 else full_name
                name_lookup[(gid, tm, last_name.lower())] = full_name

        return name_lookup

    name_lookup = build_player_name_lookup(valid_players)

    def get_players(gid, tm, raw_name, in_out):
        return name_lookup.get((gid, tm, raw_name.lower()), in_out)

    read_subs = re.compile(r"SUB:\s*(.+?)\s+FOR\s+(.+)", re.IGNORECASE)

    team1_lineups = [None] * len(df)
    team2_lineups = [None] * len(df)
    team1_names = [None] * len(df)
    team2_names = [None] * len(df)

    def get_teams(grp):
        teams = [
            t
            for t in grp["team"].dropna().unique()
            if str(t).strip() not in ("", "nan", "None")
        ]
        return teams if len(teams) >= 2 else None

    
    def teamlineups(idx, current_court, t):
        return tuple(sorted(current_court[t])) 
    

    for (gid, period), grp in df.groupby(["gameid", "period"], sort=False):

        teams = get_teams(grp)

        if teams is None or len(teams) < 2:
            continue

        t1 = teams[0]
        t2 = teams[1]

        on_court = {t1: set(), t2: set()}
        subbed_in_already = {t1: set(), t2: set()}

        for _, row in grp.iterrows():
            tm = row["team"]

            if tm not in on_court:
                continue

            ptype = str(row["type_clean"])
            p_full = str(row["player"]).strip() if pd.notna(row["player"]) else None

            if "sub" in ptype and pd.notna(row["desc"]):
                m = read_subs.search(str(row["desc"]))
                if m:
                    in_raw = m.group(1).strip()
                    out_raw = m.group(2).strip()
                    in_full = get_players(gid, tm, in_raw, in_raw)
                    out_full = (
                        p_full
                        if p_full
                        else get_players(gid, tm, out_raw, out_raw)
                    )
                    if out_full not in subbed_in_already[tm] and len(on_court[tm]) < 5:
                        on_court[tm].add(out_full)
                    subbed_in_already[tm].add(in_full)
            else:
                if (
                    p_full
                    and p_full not in subbed_in_already[tm]
                    and len(on_court[tm]) < 5
                ):
                    on_court[tm].add(p_full)

        current_court = {t1: set(on_court[t1]), t2: set(on_court[t2])}


        
        for idx, row in grp.iterrows():
            tm = row["team"]
            ptype = str(row["type_clean"])
            p_full = str(row["player"]).strip() if pd.notna(row["player"]) else None

            if tm in current_court and "sub" in ptype and pd.notna(row["desc"]):
                m = read_subs.search(str(row["desc"]))
                if m:
                    in_raw = m.group(1).strip()
                    out_raw = m.group(2).strip()
                    in_full = name_lookup.get((gid, tm, in_raw.lower()), in_raw)
                    out_full = (
                        p_full
                        if p_full
                        else name_lookup.get((gid, tm, out_raw.lower()), out_raw)
                    )
                    current_court[tm].discard(out_full)
                    current_court[tm].add(in_full)

            team1_names[idx] = t1
            team2_names[idx] = t2

            team1_lineups[idx] = teamlineups(idx, current_court, t1)
            team2_lineups[idx] = teamlineups(idx, current_court, t2)

    df["team1"] = team1_names
    df["team2"] = team2_names
    df["team1_lineup"] = team1_lineups
    df["team2_lineup"] = team2_lineups

    return df



def add_pts_column(path):
    df = lineups(path)
    total_pts = pd.to_numeric(df["h_pts"], errors="coerce").ffill().fillna(0) + pd.to_numeric(
        df["a_pts"], errors="coerce"
    ).ffill().fillna(0)
    df["pts_scored"] = total_pts.groupby(df["gameid"]).diff().fillna(total_pts).clip(lower=0, upper=4)

    is_made = df["base_state"] == "made_shot"
    is_3pt_text = (
        clean_text(df["type"]).str.contains(r"\b3pt\b|3-pt", regex=True)

        | clean_text(df["desc"]).str.contains(r"\b3pt\b|3-pt", regex=True)
    )

    df["base_state"] = np.select(
        [
            is_made & ((df["pts_scored"] == 3) | ((df["pts_scored"] != 2) & is_3pt_text)),
            is_made,
        ],
        ["made_3pt", "made_2pt"],
        default=df["base_state"],
    )

    return df



def group_and_label(path):

    df = add_pts_column(path)

    def define_action(df):
        df["actor"] = np.select([df["team"] == df["team1"], df["team"] == df["team2"]], ["T1", "T2"], default="NEUTRAL")

        df["core_state"] = df["actor"] + "_" + df["base_state"]

        return df

    def sum_points(df):
        df = define_action(df)
        state_change = (df["gameid"] != df["gameid"].shift(1)) | (
            df["core_state"] != df["core_state"].shift(1)
        )
        df["run_id"] = state_change.cumsum()
        
        run_pts = df.groupby("run_id")["pts_scored"].transform("sum")
        df["pts_scored"] = run_pts
        return df

    def remove_duplicates(df):
        df = sum_points(df)
        prev_state = df.groupby("gameid")["core_state"].shift(1)
        is_dup = (df["core_state"] == prev_state) & df["base_state"].isin(["stoppage", "free_throw"])
        df = df[~is_dup].copy()
        return df

    return remove_duplicates(df)

def next_state(path):
    df = group_and_label(path)
    df["next_state"] = df.groupby("gameid")["core_state"].shift(-1)
    df = df.dropna(subset=["next_state"]).copy()

    return df

def tuples_to_lists(path):
    df = next_state(path)
    df["team1_lineup"] = df["team1_lineup"].apply(list)
    df["team2_lineup"] = df["team2_lineup"].apply(list)

    return df
    

def parquet_clean_data(path, output):
    df = tuples_to_lists(path)
    df.to_parquet(output, index = False)

    return None