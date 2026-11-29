"""
Paper A, second real system: Kaggle competition leaderboards (Meta Kaggle, Apache 2.0). For every
team, take the submission it was ranked by on the public leaderboard and record that same
submission's public and private score. Output (in /kaggle/working): metalb.csv.gz with columns
CompetitionId, TeamId, pub, priv, plus competitions.csv (id, slug, metric, is_max, teams, deadline).
"""
import glob, os
import pandas as pd

root = [d for d in glob.glob('/kaggle/input/*') if os.path.exists(os.path.join(d, 'Teams.csv'))]
if not root: root = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/Teams.csv', recursive=True)]
R = root[0]; print('root', R, flush=True)
for f in ('Teams.csv', 'Submissions.csv', 'Competitions.csv'):
    print(f, list(pd.read_csv(os.path.join(R, f), nrows=2).columns), flush=True)

T = pd.read_csv(os.path.join(R, 'Teams.csv'), usecols=['Id', 'CompetitionId', 'PublicLeaderboardSubmissionId', 'PrivateLeaderboardSubmissionId'])
T = T.dropna(subset=['PublicLeaderboardSubmissionId']); T['PublicLeaderboardSubmissionId'] = T['PublicLeaderboardSubmissionId'].astype('int64')
want = set(T['PublicLeaderboardSubmissionId']); print('teams', len(T), flush=True)

cols = list(pd.read_csv(os.path.join(R, 'Submissions.csv'), nrows=2).columns)
pubc = 'PublicScoreFullPrecision' if 'PublicScoreFullPrecision' in cols else 'PublicScoreLeaderboardDisplay'
privc = 'PrivateScoreFullPrecision' if 'PrivateScoreFullPrecision' in cols else 'PrivateScoreLeaderboardDisplay'
parts = []
for ch in pd.read_csv(os.path.join(R, 'Submissions.csv'), usecols=['Id', pubc, privc], chunksize=2_000_000):
    parts.append(ch[ch['Id'].isin(want)])
S = pd.concat(parts).rename(columns={'Id': 'sid', pubc: 'pub', privc: 'priv'})
S['pub'] = pd.to_numeric(S['pub'], errors='coerce'); S['priv'] = pd.to_numeric(S['priv'], errors='coerce')
D = T.merge(S, left_on='PublicLeaderboardSubmissionId', right_on='sid').dropna(subset=['pub', 'priv'])
D = D.rename(columns={'Id': 'TeamId'})[['CompetitionId', 'TeamId', 'pub', 'priv']]
D.to_csv('/kaggle/working/metalb.csv.gz', index=False); print('rows', len(D), 'competitions', D.CompetitionId.nunique(), flush=True)

C = pd.read_csv(os.path.join(R, 'Competitions.csv'))
keep = [c for c in ['Id', 'Slug', 'Title', 'HostSegmentTitle', 'EvaluationAlgorithmAbbreviation', 'EvaluationAlgorithmName',
                    'EvaluationAlgorithmIsMax', 'DeadlineDate', 'TotalTeams', 'LeaderboardPercentage', 'MaxDailySubmissions',
                    'NumScoredSubmissions', 'EnableTeamModels', 'HasKernels', 'OnlyAllowKernelSubmissions'] if c in C.columns]
C[keep].to_csv('/kaggle/working/competitions.csv', index=False); print('done', flush=True)
