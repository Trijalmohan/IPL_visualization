import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns

sns.set(style="whitegrid")

def generate_dataset(num_seasons=3, matches_per_season=30, sport="cricket"):
    rng = np.random.default_rng(42)
    teams = [
        'Mumbai Mavericks', 'Delhi Dynamos', 'Chennai Chargers',
        'Kolkata Kings', 'Bengal Warriors', 'Punjab Patriots'
    ]
    player_names = [f'Player_{i}' for i in range(1, 31)]
    rows = []

    for season_idx in range(num_seasons):
        year = 2022 + season_idx
        for match_id in range(matches_per_season):
            t1, t2 = rng.choice(teams, size=2, replace=False)
            if sport == "cricket":
                s1 = int(rng.integers(80, 221))
                s2 = int(rng.integers(80, 221))
                score_label = "Runs"

                p1 = rng.choice(player_names)
                p1_score = int(min(s1, rng.integers(0, s1 + 1)))
                p2 = rng.choice(player_names)
                p2_score = int(min(s2, rng.integers(0, s2 + 1)))

                date = pd.Timestamp(year=year, month=rng.integers(1, 13), day=max(1, rng.integers(1, 29)))

                rows.append({
                    'match_id': f"{year}_{match_id}",
                    'season': year,
                    'date': date,
                    'team': t1,
                    'opponent': t2,
                    'score': s1,
                    'opp_score': s2,
                    'top_scorer': p1,
                    'top_scorer_score': p1_score,
                    'score_label': score_label
                })
                rows.append({
                    'match_id': f"{year}_{match_id}",
                    'season': year,
                    'date': date,
                    'team': t2,
                    'opponent': t1,
                    'score': s2,
                    'opp_score': s1,
                    'top_scorer': p2,
                    'top_scorer_score': p2_score,
                    'score_label': score_label
                })

    df = pd.DataFrame(rows)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_data(filepath=None, sport="cricket"):
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath, parse_dates=['date'])
    else:
        df = generate_dataset(num_seasons=4, matches_per_season=40, sport=sport)

    df.columns = [c.lower() for c in df.columns]
    df['score'] = pd.to_numeric(df['score'], errors='coerce').fillna(0).astype(int)
    df['opp_score'] = pd.to_numeric(df['opp_score'], errors='coerce').fillna(0).astype(int)

    df['result'] = np.where(df['score'] > df['opp_score'], 'Win',
                            np.where(df['score'] < df['opp_score'], 'Loss', 'Tie'))
    return df


def team_p(df):
    total_matches = df.groupby('team').size().rename('total_matches')
    wins = df[df['result'] == 'Win'].groupby('team').size().rename('wins')
    losses = df[df['result'] == 'Loss'].groupby('team').size().rename('losses')
    ties = df[df['result'] == 'Tie'].groupby('team').size().rename('ties')
    avg_score = df.groupby('team')['score'].mean().rename('avg_score')

    perf = pd.concat([total_matches, wins, losses, ties, avg_score], axis=1).fillna(0)
    perf['win_%'] = (perf['wins'] / perf['total_matches']) * 100
    perf = perf.sort_values('win_%', ascending=False)
    return perf


def top_scorers(df, top_n=10):
    scorers = df.groupby('top_scorer')['top_scorer_score'].sum().rename('total_score')
    return scorers.sort_values(ascending=False).head(top_n).reset_index()


def seasonal_trends(df, team=None):
    grouped = df.groupby(['season', 'team']).agg(
        matches=('match_id', 'count'),
        wins=('result', lambda x: (x == 'Win').sum()),
        avg_score=('score', 'mean')
    ).reset_index()
    grouped['win_pct'] = (grouped['wins'] / grouped['matches']) * 100

    if team:
        return grouped[grouped['team'] == team].sort_values('season')
    else:
        season_avg = grouped.groupby('season').agg(
            avg_win_pct=('win_pct', 'mean'),
            avg_score=('avg_score', 'mean')
        ).reset_index().sort_values('season')
        return season_avg


def plot_team_performance(perf_df, savepath='team_performance.png'):
    fig, ax = plt.subplots(figsize=(10, 6))
    perf_df = perf_df.reset_index()
    sns.barplot(data=perf_df, y='team', x='win_%', ax=ax)
    for i, row in perf_df.iterrows():
        ax.text(row['win_%'] + 0.5, i, f"Avg {row['avg_score']:.1f}", va='center')
    ax.set_xlabel("Win %")
    ax.set_ylabel("Team")
    ax.set_title("Team Performance Overview")
    plt.tight_layout()
    plt.savefig(savepath)
    plt.show()
    plt.close(fig)


def plot_top_scorers(scorers_df, savepath='top_scorers.png'):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x='total_score', y='top_scorer', data=scorers_df, ax=ax)
    ax.set_xlabel("Total Score")
    ax.set_ylabel("Player")
    ax.set_title("Top Scorers")
    plt.tight_layout()
    plt.savefig(savepath)
    plt.show()
    plt.close(fig)


def plot_season_trends(season_df, team=None, savepath='season_trends.png'):
    fig, ax1 = plt.subplots(figsize=(9, 5))
    if team:
        ax1.plot(season_df['season'], season_df['win_pct'], marker='o', label='Win %')
        ax1.set_xlabel("Season")
        ax1.set_ylabel("Win %")

        ax2 = ax1.twinx()
        ax2.plot(season_df['season'], season_df['avg_score'], marker='s', linestyle='--', label="Avg Score")
        ax2.set_ylabel('Average Score')
        ax1.set_title(f'Seasonal Trends for {team}')
    else:
        ax1.plot(season_df['season'], season_df['avg_win_pct'], marker='o', label='Avg Win %')
        ax1.set_ylabel('Average Win %')
        ax1.set_xlabel('Season')

        ax2 = ax1.twinx()
        ax2.plot(season_df['season'], season_df['avg_score'], marker='s', linestyle='--', label='Avg Score')
        ax2.set_ylabel('Average Score')
        ax1.set_title('League Seasonal Trends')

    fig.tight_layout()
    fig.savefig(savepath)
    plt.show()
    plt.close(fig)


def run_pipeline(filepath=None, sport='cricket', output_dir='./outputs'):
    os.makedirs(output_dir, exist_ok=True)
    df = load_data(filepath=filepath, sport=sport)
    perf = team_p(df)
    scorers = top_scorers(df, top_n=12)
    season = seasonal_trends(df, team=None)

    perf.to_csv(os.path.join(output_dir, 'team_performance.csv'))
    scorers.to_csv(os.path.join(output_dir, 'top_scorers.csv'), index=False)
    season.to_csv(os.path.join(output_dir, 'season_trends.csv'), index=False)

    plot_team_performance(perf, os.path.join(output_dir, 'team_performance.png'))
    plot_top_scorers(scorers, os.path.join(output_dir, 'top_scorers.png'))
    plot_season_trends(season, team=None, savepath=os.path.join(output_dir, 'season_trends.png'))

    top_team = perf.index[0]
    team_season = seasonal_trends(df, team=top_team)
    plot_season_trends(team_season, team=top_team, savepath=os.path.join(output_dir, f'season_trends_{top_team.replace(" ","_")}.png'))

    return {
        'raw_data': df,
        'team_performance': perf,
        'top_scorers': scorers,
        'season_trends': season,
        'top_team_season': team_season
    }


if __name__ == '__main__':
    outputs = run_pipeline(filepath=None, sport='cricket', output_dir='./dashboard_outputs')
    print('Team Performance (top 5)')
    print(outputs['team_performance'].head())
    print('\nTop Scorers (top 5)')
    print(outputs['top_scorers'].head())
