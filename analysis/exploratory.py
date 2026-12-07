from pyprojroot import here
import sys
sys.path.append(str(here()))
from lineupsdata import get_team_lineup_stats
from equilibrium import get_matchup_equilibrium

OTHER_TEAMS = [
    "ATL",  # Atlanta Hawks
    "BOS",  # Boston Celtics
    "BKN",  # Brooklyn Nets
    "CHA",  # Charlotte Hornets
    "CHI",  # Chicago Bulls
    "CLE",  # Cleveland Cavaliers
    "DAL",  # Dallas Mavericks
    "DEN",  # Denver Nuggets
    "DET",  # Detroit Pistons
    "GSW",  # Golden State Warriors
    "HOU",  # Houston Rockets
    "IND",  # Indiana Pacers
    "LAC",  # LA Clippers
    "LAL",  # Los Angeles Lakers
    "MEM",  # Memphis Grizzlies
    "MIA",  # Miami Heat
    "MIL",  # Milwaukee Bucks
    "MIN",  # Minnesota Timberwolves
    "NOP",  # New Orleans Pelicans
    "NYK",  # New York Knicks
    "OKC",  # Oklahoma City Thunder
    "ORL",  # Orlando Magic
    "PHI",  # Philadelphia 76ers
    "PHX",  # Phoenix Suns
    "POR",  # Portland Trail Blazers
    "SAC",  # Sacramento Kings
    "TOR",  # Toronto Raptors
    "UTA",  # Utah Jazz
    "WAS",  # Washington Wizards
]



eq, res, p_obs_A, p_obs_B = get_matchup_equilibrium("SAS", "OKC", season=2026, top_k=30)
M = eq.M                   
z_star = res["game_value"]       
p_star = res["p_star"]           
minutes_A = res["minutes_A"] 


print(z_star, minutes_A)


for i in range(len(OTHER_TEAMS)):
    team_A = OTHER_TEAMS[i]
    eq, res, p_obs_A, p_obs_B = get_matchup_equilibrium("SAS", team_A, season=2026, top_k=30)
    z_star = res["game_value"]
    print(f"SAS vs {team_A}: game value = {z_star:.4f}")