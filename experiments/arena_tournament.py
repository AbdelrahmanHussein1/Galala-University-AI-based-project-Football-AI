"""Estimate a symmetric zero-sum payoff matrix from both color assignments."""
from pathlib import Path
import argparse, itertools, json, subprocess, sys
from statistics import mean

STYLES=['Support','Press','Cautious']

def solve(a):
    pure=[(i,j) for i,j in itertools.product(range(3),repeat=2)
          if a[i][j]==max(row[j] for row in a) and a[i][j]==min(a[i])]
    # For a skew-symmetric 3x3 matrix the cross product of independent
    # rows gives the interior equilibrium. Otherwise a pure maximin exists.
    p=[a[1][2],-a[0][2],a[0][1]]
    if pure:
        p=[int(i==pure[0][0]) for i in range(3)]
    elif sum(p):
        p=[v/sum(p) for v in p]
    assert min(p)>=-1e-8 and all(sum(x*y for x,y in zip(row,p))<=1e-8 for row in a)
    return dict(pure=pure,distribution=p,best_responses=[[i for i in range(3) if a[i][j]==max(r[j] for r in a)] for j in range(3)])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('features')
    args=parser.parse_args()
    pairs=list(itertools.permutations(range(3),2))
    arms=[args.features+',Blue'+STYLES[i]+',Orange'+STYLES[j] for i,j in pairs]
    subprocess.run([sys.executable,str(Path(__file__).with_name('arena_runner.py')),args.name,*arms,'--matches','12','--player'],check=True)
    folder=Path(__file__).parent/'arena_runs'/args.name
    scores={}
    for index,pair in enumerate(pairs):
        rows=json.loads((folder/f'arena_{args.name}_b0_a{index}.json').read_text())['perMatch']
        scores[pair]=mean(r['whiteGoals']-r['redGoals'] for r in rows)
    a=[[0.]*3 for _ in range(3)]
    for i,j in pairs: a[i][j]=(scores[i,j]-scores[j,i])/2
    (folder/'payoff.json').write_text(json.dumps(dict(styles=STYLES,goals=a,diagonal='zero by symmetry',matches_per_pair=24,**solve(a)),indent=2))

