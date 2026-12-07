import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


records_data = [
    ("ATL", 0.0222, 46),
    ("BOS", 0.0101, 56),
    ("BKN", 0.0494, 20),
    ("CHA", 0.0111, 44),
    ("CHI", 0.0227, 31),
    ("CLE", 0.0175, 52),
    ("DAL", 0.0405, 26),
    ("DEN", 0.0152, 54),
    ("DET", 0.0084, 60),
    ("GSW", 0.0256, 37),
    ("HOU", 0.0107, 52),
    ("IND", 0.0399, 19),
    ("LAC", 0.0301, 42),
    ("LAL", 0.0204, 53),
    ("MEM", 0.0174, 25),
    ("MIA", 0.0278, 43),
    ("MIL", 0.0317, 32),
    ("MIN", 0.0253, 49),
    ("NOP", 0.0289, 26),
    ("NYK", 0.0180, 53),
    ("OKC", -0.0049, 64),
    ("ORL", 0.0280, 45),
    ("PHI", 0.0336, 45),
    ("PHX", 0.0196, 45),
    ("POR", 0.0196, 42),
    ("SAC", 0.0311, 22),
    ("TOR", 0.0320, 46),
    ("UTA", 0.0370, 22),
    ("WAS", 0.0510, 17),
]

df = pd.DataFrame(records_data, columns=["Team", "z_star", "Wins"])

x = df["z_star"].values
y = df["Wins"].values
teams = df["Team"].values


res = stats.linregress(x, y)
r2 = res.rvalue ** 2
n = len(x)

x_grid = np.linspace(-0.008, 0.055, 200)
y_hat = res.intercept + res.slope * x_grid

y_pred = res.intercept + res.slope * x
s_err = np.sqrt(np.sum((y - y_pred) ** 2) / (n - 2))
t_crit = stats.t.ppf(0.975, df=n - 2)
ci = t_crit * s_err * np.sqrt(1 / n + (x_grid - np.mean(x)) ** 2 / np.sum((x - np.mean(x)) ** 2))


custom_offsets = {
    "OKC": (6, 4),
    "DET": (6, 4),
    "BOS": (-26, 4),
    "HOU": (-26, -4),
    "CHA": (-26, -4),
    "DEN": (-26, 3),
    "CLE": (-26, -3),
    "NYK": (6, 3),
    "MEM": (6, -4),
    "PHX": (-26, 3),
    "POR": (-26, -5),
    "LAL": (6, 4),
    "ATL": (-26, 2),
    "CHI": (6, -3),
    "MIN": (6, 3),
    "GSW": (6, -3),
    "MIA": (-26, -4),
    "ORL": (6, 4),
    "NOP": (-26, 2),
    "LAC": (6, -5),
    "SAC": (-26, -4),
    "MIL": (6, -2),
    "TOR": (-24, 6),
    "PHI": (6, 3),
    "UTA": (6, 2),
    "IND": (-24, -5),
    "DAL": (6, 3),
    "BKN": (-24, 5),
    "WAS": (-26, -6),
}


plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(5, 3), dpi=300)


ax.fill_between(x_grid, y_hat - ci, y_hat + ci, color="#2b5c8f", alpha=0.14, label="95% Confidence Band")
ax.plot(x_grid, y_hat, color="#2b5c8f", lw=2.2, label="OLS Regression Fit")



highlights = {"OKC", "DET", "BOS", "NYK", "MEM", "PHI", "WAS", "BKN"}

for xi, yi, tm in zip(x, y, teams):
    is_hi = tm in highlights
    ax.scatter(
        xi, yi,
        color="#c0392b" if is_hi else "#2c3e50",
        s=58 if is_hi else 40,
        zorder=4 if is_hi else 3,
        edgecolors="white",
        linewidths=0.6,
    )
    dx, dy = custom_offsets.get(tm, (5, 3))
    ax.annotate(
        tm,
        (xi, yi),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold" if is_hi else "normal",
        color="#c0392b" if is_hi else "#2c3e50",
    )


stats_text = (
    f"OLS Summary (n = 29)\n"
    f"• Slope: {res.slope:.1f} wins / unit\n"
    f"• Intercept: {res.intercept:.2f} wins\n"
    f"• $R^2$ = {r2:.3f} ($r$ = {res.rvalue:.3f})\n"
    f"• $p$ = {res.pvalue:.2e}"
)
ax.text(
    0.03, 0.04, stats_text,
    transform=ax.transAxes,
    fontsize=6.5,
    verticalalignment="bottom",
    horizontalalignment="left",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.95),
)

ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.5)


ax.set_xlim(-0.009, 0.056)
ax.set_ylim(10, 70)
ax.set_xlabel("Spurs Minimax Game Value", fontsize=9, labelpad=8)
ax.set_ylabel("Reg. Win Total", fontsize=11, labelpad=6)
ax.set_title("Win Total vs. Game Value Reference Spurs ($z^*$)", fontsize=10.5, fontweight="bold", pad=12)

ax.grid(True, linestyle=":", alpha=0.45)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("sas_nash_wins_ols.png", bbox_inches="tight")
plt.show()
