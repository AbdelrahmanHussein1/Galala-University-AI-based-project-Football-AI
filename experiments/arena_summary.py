"""Consolidate validated arena blocks. No external plotting dependencies."""
from collections import defaultdict
from pathlib import Path
import json,random,statistics,sys,html

def metrics(rows):
    n=len(rows)
    def total(k): return sum(r[k] for r in rows)
    def play(k): return sum(r['play'][k] for r in rows)
    def ratio(x,y): return x/y if y else None
    durations={}
    if all('stationaryExcess' in r['play'] for r in rows):
        durations=dict(stationary=play('stationaryExcess')/n,stationaryEpisodes=play('stationaryEpisodes')/n,
                       longestStationary=play('longestStationary')/n)
    return dict(**durations,goals=(total('whiteGoals')+total('redGoals'))/n,drops=total('dropBalls')/n,
        attempts=play('openPlayAttempts')/n,completed=play('openPlayCompleted')/n,
        completion=ratio(play('openPlayCompleted'),play('openPlayAttempts')),
        contact=ratio(total('kicksTouched'),total('kicks')),score=ratio(total('kickScoreSum'),total('kicksTouched')),
        accuracy=ratio(total('shotsOnTarget'),total('shots')),falls=ratio(total('falls'),total('playerMinutes')),
        stalls=play('stalls')/n,circling=play('circlingSeconds')/n,turnovers=play('turnovers')/n,
        combinations=play('giveAndGo')/n,interceptions=play('interceptions')/n,
        lanes=ratio(play('openLanes'),play('laneChecks')))

def summarize(folder):
    config=json.loads((folder/'manifest.json').read_text())
    arms=defaultdict(list)
    blocks={}
    for i,j,arm in config['jobs']:
        key=f"arena_{config['id']}_b{i}_a{j}"
        r=json.loads((folder/(key+'.json')).read_text())
        assert r['configuration']==arm and len(r['perMatch'])==config['block']
        arms[j].extend(r['perMatch'])
        blocks[key]=metrics(r['perMatch'])
    paired=config.get('seed') is not None
    if paired:
        def starts(rows): return [(r['scenarioSeed'],r['defenderOffset']) for r in rows]
        ref=starts(arms[0])
        if len(set(x[0] for x in ref))!=len(ref) or any(starts(rows)!=ref for rows in arms.values()):
            raise ValueError('Repeated or unmatched starts')
    means={j:metrics(rows) for j,rows in arms.items()}
    rng=random.Random(56)
    intervals={}
    for j in list(arms)[1:]:
        samples=defaultdict(list)
        for _ in range(1000):
            if paired:
                indices=rng.choices(range(len(arms[0])),k=len(arms[0]))
                a,b=[metrics([arms[u][idx] for idx in indices]) for u in (0,j)]
            else:
                a,b=[metrics(rng.choices(arms[u],k=len(arms[u]))) for u in (0,j)]
            for key,x in a.items():
                if x is not None and b[key] is not None: samples[key].append(b[key]-x)
        intervals[j]={k:[means[j][k]-means[0][k],sorted(v)[int(.025*len(v))],sorted(v)[int(.975*len(v))]] for k,v in samples.items()}
    sufficient=[sum(r['play']['openPlayAttempts'] for r in rows)>=30 for rows in arms.values()]
    def gate(m):
        return (m['drops']<=.6 and (m['contact'] or 0)>=.93 and (m['score'] or 0)>=.65
            and m['attempts']>=2 and m['completed']>=1 and (m['completion'] or 0)>=.45
            and (m['accuracy'] or 0)>=.45 and m['falls']<=.30 and 2<=m['goals']<=6)
    ready=[paired and gate(m) and sufficient[j] and config['seconds']==180 and len(arms[j])>=72 for j,m in means.items()]
    data=dict(paired=paired,arms=config['arms'],means=means,blocks=blocks,difference_low_high=intervals,
              sufficientPassSample=sufficient,releaseReady=ready)
    (folder/'summary.json').write_text(json.dumps(data,indent=2))
    labels={'stationary':'Stationary time beyond 6 s (s/match)','stationaryEpisodes':'Stalls lasting 6 s or more per match',
        'longestStationary':'Mean longest stationary spell (s)','goals':'Goals per match','drops':'Drop balls per match',
        'attempts':'Open-play passes attempted per match','completed':'Open-play passes completed per match',
        'completion':'Open-play completion rate','contact':'Kick contact rate','score':'Kick quality','accuracy':'Shot accuracy',
        'falls':'Falls per player-minute','stalls':'Stalled player approaches per match','circling':'Circling (player-seconds per match)',
        'turnovers':'Possession changes per match','combinations':'Give-and-go completions per match',
        'interceptions':'Pass interceptions per match','lanes':'Open lanes per eligible check'}
    page=['<meta charset=utf-8><style>body{font:16px system-ui;margin:4% auto;max-width:1200px;color:#182943}td,th{padding:10px;text-align:left}table{border-collapse:collapse;width:100%}tr{border-bottom:1px solid #ddd}small{display:block;color:#425574}i{display:block;background:#119477;height:5px}</style>',
          '<h1>AI Football Arena</h1>',f"<p>{config['matches']} matches per arm · {config['seconds']} seconds each. Changes relative to arm 0 with 95% {'paired ' if paired else ''}match bootstrap intervals. Short blocks are exploratory.</p>",
          '<table><tr><th>Metric</th>']
    for j,arm in enumerate(config['arms']):
        page.append(f'<th>{html.escape(arm)}<small>{"Release gates met" if ready[j] else "Not qualified"} · {"30+ pass attempts" if sufficient[j] else "Insufficient pass sample"}</small></th>')
    for k in means[0]:
        page.append(f'<tr><td>{labels.get(k,k)}</td>')
        maximum=max(m[k] or 0 for m in means.values()) or 1
        for j,m in means.items():
            x=m[k]
            if x is None: page.append('<td>—</td>'); continue
            ci=intervals.get(j,{}).get(k)
            note='' if not ci else f'<small>{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]</small>'
            page.append(f'<td>{x:.3f}{note}<i style="width:{100*x/maximum:.1f}%"></i></td>')
    page.append('</table><p>Rates are fractions. For time, falls, turnovers and drop balls, lower is better. Stationary time counts the portion of each spell beyond six seconds within 25 cm of one position.</p>')
    if config.get('record'):
        for i,j,arm in config['jobs']:
            page.append(f'<p><a href="replay_arm{j}_block{i}.html">Watch arm {j}, block {i+1} · {html.escape(arm)}</a></p>')
    (folder/'comparison.html').write_text(''.join(page),encoding='utf8')
    if config.get('record'):
        for i,j,arm in config['jobs']:
            block=json.loads((folder/f"arena_{config['id']}_b{i}_a{j}.json").read_text())
            export_replay(folder,block,j,i)
    print(json.dumps(means))

def export_replay(folder,block,arm,index):
    recording=folder.parent/(block['label']+'_replay.json')
    data=json.loads(recording.read_text())
    if len(data['matches'])!=block['matches']: raise ValueError('Replay count mismatch')
    for m,stats in zip(data['matches'],block['perMatch']):
        if any(m[k]!=stats[k] for k in ('whiteGoals','redGoals')): raise ValueError('Replay score mismatch')
        if len(m['frames'])%data['stride']!=0: raise ValueError('Truncated replay')
    viewer=Path(__file__).with_name('arena_replay.html').read_text(encoding='utf8')
    encoded=json.dumps(data,separators=(',',':')).replace('<',r'\u003c')
    setup="""replay=PAYLOAD;
    $('games').replaceChildren(...replay.matches.map((m,i)=>new Option('Match '+(i+1),i)));choose();"""
    viewer=viewer.replace('</script>',setup.replace('PAYLOAD',encoded)+'</script>')
    dest=folder/f'replay_arm{arm}_block{index}.html'
    dest.write_text(viewer,encoding='utf8')
    return dest

if __name__=='__main__' : summarize(Path(sys.argv[1]))

