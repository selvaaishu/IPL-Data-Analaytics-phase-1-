# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 2. LOAD DATASET
# =========================
matches = pd.read_csv("data/matches.csv")

# =========================
# 3. BASIC CHECK
# =========================
print(matches.head())
print(matches.columns.tolist())

# =========================
# 4. MISSING VALUES CHECK
# =========================
print(matches.isnull().sum())

# =========================
# 5. CLEANING DATA
# =========================
# Remove unnecessary column
matches = matches.drop(columns=["method"])

# Standardize team names
matches.replace("Delhi Daredevils", "Delhi Capitals", inplace=True)
matches.replace("Kings XI Punjab", "Punjab Kings", inplace=True)
matches.replace("Rising Pune Supergiants", "Rising Pune Supergiant", inplace=True)

# =========================
# 6. FILTER CURRENT TEAMS
# =========================
current_teams = [
    "Chennai Super Kings",
    "Mumbai Indians",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Rajasthan Royals",
    "Sunrisers Hyderabad",
    "Delhi Capitals",
    "Punjab Kings",
    "Lucknow Super Giants",
    "Gujarat Titans"
]

matches = matches[matches["team1"].isin(current_teams)]
matches = matches[matches["team2"].isin(current_teams)]

print(matches.shape)

# =========================
# 7. SAVE CLEANED DATASET
# =========================
matches.to_csv("data/cleaned_matches.csv", index=False)
print("Cleaned dataset saved successfully!")

# =========================
# 8. TEAM WINS ANALYSIS
# =========================
team_wins = matches["winner"].value_counts()
print(team_wins)

# =========================
# 9. WIN PERCENTAGE
# =========================
matches_played = pd.concat([matches["team1"], matches["team2"]]).value_counts()

win_percentage = (team_wins / matches_played) * 100
print(win_percentage.sort_values(ascending=False))

# =========================
# 10. CONTENDER SCORE
# =========================
contender_score = (team_wins * 0.6) + (win_percentage * 0.4)
contender_score = contender_score.sort_values(ascending=False)

print(contender_score)

# =========================
# 11. TOSS IMPACT ANALYSIS
# =========================
matches["toss_match_win"] = matches["toss_winner"] == matches["winner"]

toss_win_rate = matches["toss_match_win"].value_counts(normalize=True) * 100
print(toss_win_rate)

# =========================
# 12. VENUE ANALYSIS
# =========================
venue_counts = matches["venue"].value_counts()
print(venue_counts.head(10))

venue_counts.head(10).plot(kind="bar")
plt.title("Top IPL Venues")
plt.xlabel("Stadium")
plt.ylabel("Number of Matches")

plt.savefig("data/venue_analysis.png")
print("Venue graph saved")

# =========================
# 13. TEAM WINS VISUALIZATION
# =========================
team_wins.plot(kind="bar")
plt.title("Most Successful IPL Teams")
plt.xlabel("Teams")
plt.ylabel("Number of Wins")

plt.savefig("data/team_wins.png")
print("Team wins graph saved")

# Recent form analysis (last 3 seasons approx)
latest_seasons = matches["season"].unique()
latest_seasons = sorted(latest_seasons)[-3:]
recent_matches = matches[matches["season"].isin(latest_seasons)]
recent_wins = recent_matches["winner"].value_counts()
print("Recent Wins (Last 3 Seasons):")
print(recent_wins)

# =========================
# 14. RECENT FORM ENGINE (ROLLING PERFORMANCE)
# =========================

# Sort matches by season (basic temporal ordering)
matches = matches.sort_values("season")

# Create win flag (1 if team1 won, else 0 for team1 perspective)
matches["team1_win"] = (matches["team1"] == matches["winner"]).astype(int)
matches["team2_win"] = (matches["team2"] == matches["winner"]).astype(int)

# Function to calculate rolling form for a team
def calculate_form(team, window=5):
    team_matches = matches[
        (matches["team1"] == team) | (matches["team2"] == team)
    ].copy()

    team_matches["is_win"] = (
        (team_matches["winner"] == team).astype(int)
    )

    # rolling win rate
    team_matches["form_score"] = team_matches["is_win"].rolling(window).mean()

    return team_matches["form_score"].iloc[-1] if len(team_matches) >= window else team_matches["is_win"].mean()

# Calculate form for all teams
team_form = {}

for team in current_teams:
    team_form[team] = calculate_form(team, window=5)

team_form = pd.Series(team_form).sort_values(ascending=False)

print("\n🔥 Recent Form (Last 5 Matches Approx):")
print(team_form)

# =========================
# 16. HEAD-TO-HEAD VISUAL INSIGHTS
# =========================

import itertools
import matplotlib.pyplot as plt

h2h_data = []

for team1, team2 in itertools.combinations(current_teams, 2):

    match_subset = matches[
        ((matches["team1"] == team1) & (matches["team2"] == team2)) |
        ((matches["team1"] == team2) & (matches["team2"] == team1))
    ]

    if len(match_subset) > 0:

        team1_wins = len(match_subset[match_subset["winner"] == team1])
        team2_wins = len(match_subset[match_subset["winner"] == team2])

        h2h_data.append({
            "matchup": f"{team1} vs {team2}",
            "team1": team1,
            "team2": team2,
            "team1_wins": team1_wins,
            "team2_wins": team2_wins,
            "total": len(match_subset)
        })

h2h_df = pd.DataFrame(h2h_data)

# =========================
# TOP RIVALRIES (MOST PLAYED MATCHUPS)
# =========================
top_rivalries = h2h_df.sort_values("total", ascending=False).head(10)

plt.figure(figsize=(10,5))
plt.barh(top_rivalries["matchup"], top_rivalries["total"])
plt.title("🔥 Top IPL Rivalries (Most Matches Played)")
plt.xlabel("Matches Played")
plt.tight_layout()
plt.savefig("data/h2h_rivalries.png")
plt.show()

# =========================
# DOMINANCE VISUAL (TEAM1 vs TEAM2 WIN SPLIT)
# =========================
sample = h2h_df.sort_values("total", ascending=False).head(5)

sample.plot(
    x="matchup",
    y=["team1_wins", "team2_wins"],
    kind="bar",
    figsize=(10,5)
)

plt.title("⚔️ H2H Win Distribution (Top Rivalries)")
plt.ylabel("Wins")
plt.tight_layout()
plt.savefig("data/h2h_win_split.png")
plt.show()

print("✅ H2H visuals generated for dashboard!")

# =========================
# 17. TEAM STRENGTH INDEX (HISTORICAL MODEL)
# =========================

team_strength = {}

for team in current_teams:

    team_matches = matches[
        (matches["team1"] == team) | (matches["team2"] == team)
    ]

    total_matches = len(team_matches)
    wins = len(team_matches[team_matches["winner"] == team])

    win_rate = wins / total_matches if total_matches > 0 else 0

    # recent form (last 10 matches approx)
    recent = team_matches.tail(10)
    recent_wins = len(recent[recent["winner"] == team])
    recent_form = recent_wins / len(recent) if len(recent) > 0 else 0

    # toss adaptability
    toss_matches = team_matches[team_matches["toss_winner"] == team]
    toss_win_rate = len(toss_matches[toss_matches["winner"] == team]) / len(toss_matches) if len(toss_matches) > 0 else 0

    # final score (weighted intelligence model)
    strength_score = (
        win_rate * 0.4 +
        recent_form * 0.3 +
        toss_win_rate * 0.3
    )

    team_strength[team] = strength_score

team_strength_df = pd.Series(team_strength).sort_values(ascending=False)

print("\n🏆 IPL TEAM STRENGTH RANKING (Up to 2024 Data):")
print(team_strength_df)

# =========================
# 18. IPL 2026 WINNER PREDICTION (VISUAL OUTPUT)
# =========================

import matplotlib.pyplot as plt

# Convert strength scores into DataFrame
strength_df = team_strength_df.reset_index()
strength_df.columns = ["Team", "Strength Score"]

# Normalize for better visualization (0–100 scale)
strength_df["Strength Score"] = (
    strength_df["Strength Score"] / strength_df["Strength Score"].max()
) * 100

# =========================
# 1. VISUAL: TEAM STRENGTH BAR CHART
# =========================

plt.figure(figsize=(10,6))
plt.barh(strength_df["Team"], strength_df["Strength Score"])
plt.title("🏆 IPL 2026 Team Strength Prediction (Based on 2008–2024 Data)")
plt.xlabel("Strength Score (0–100)")
plt.tight_layout()
plt.savefig("data/ipl_2026_strength.png")
plt.show()

# =========================
# 2. PREDICTED WINNER
# =========================

predicted_winner = strength_df.sort_values("Strength Score", ascending=False).iloc[0]

print("\n🔥 IPL 2026 WINNER PREDICTION")
print("===================================")
print(f"🏆 Predicted Champion: {predicted_winner['Team']}")
print(f"📊 Strength Score: {predicted_winner['Strength Score']:.2f}/100")

# =========================
# 3. TOP CONTENDERS SNAPSHOT
# =========================

top_3 = strength_df.sort_values("Strength Score", ascending=False).head(3)
plt.figure(figsize=(6,4))
plt.bar(top_3["Team"], top_3["Strength Score"])
plt.title("🔥 Top 3 IPL 2026 Contenders")
plt.ylabel("Strength Score")
plt.tight_layout()
plt.savefig("data/top_3_contenders.png")
plt.show()
print("\n🏏 Top 3 Contenders:")
print(top_3)