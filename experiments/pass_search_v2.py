"""Run the local predictive approach search from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
import hashlib
import html
import json
import math
import msvcrt
import random
import shutil
import threading
import time

import arena_runner as arena
from arena_review import review
from pass_search import SearchGuard

ROOT=arena.OUT/'pass_search_v2'
PREFIX='pv2'
PLAYER=arena.PROJECT/'Builds/PassSearchV2/PassSearchV2.exe'
RANGES=((4,20),(5,25),(8,30),(10,30),(3,25),(3,18),(20,80),(15,40),(80,110),(0,1),(0,2))
FREEZE=date(2026,12,22)
DISK_RESERVE=6*2**30
BASE='base'
SESSION=time.time()


class Guard(SearchGuard):
    def __init__(self):
        super().__init__()
        self.lock=threading.Lock()
        self.peak=0

    def check(self,t,temp,ac,free,commit):
        if date.today()>=FREEZE: raise arena.Halt('Demo freeze')
        if shutil.disk_usage(ROOT).free<DISK_RESERVE: raise arena.Halt('Disk reserve reached')
        with self.lock:
            self.peak=max(self.peak,temp)
            return super().check(t,temp,ac,free,commit)


GUARD=Guard()


def write(path,data):
    scratch=path.with_suffix('.part')
    scratch.write_text(data,encoding='utf-8')
    scratch.replace(path)


def save(path,data):
    write(path,json.dumps(data,indent=2))


def chart(history):
    if not history: return ''
    recent=history[-96:]
    lines=[]
    for key,color in [('walk','#65dbb5'),('receive','#f3cf75')]:
        coords=' '.join(f'{30+i*730/max(1,len(recent)-1):.1f},{170-145*r["candidate"][key]:.1f}'
                        for i,r in enumerate(recent))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/>')
    return '<svg viewBox="0 0 780 200" role="img" aria-label="Walking strikes and receptions over recent candidates"><path d="M30 25V170H760" stroke="#829693" fill="none"/>'+''.join(lines)+'</svg>'


def status(stage, history=(), **data):
    payload=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),
                 sessionMinutes=round((time.time()-SESSION)/60,1),candidates=len(history),**data)
    save(ROOT/'status.json',payload)
    hardware=ROOT/'hardware.jsonl'
    sensors={}
    if hardware.exists():
        try: sensors=json.loads(hardware.read_text().splitlines()[-1])
        except (ValueError,IndexError): pass
    def esc(value): return html.escape(str(value))
    best=max(history,key=lambda x:x['score'],default=None)
    details=''.join(f'<dt>{esc(k)}</dt><dd>{esc(v)}</dd>' for k,v in payload.items())
    table=''
    if best:
        table=f'<h2>Best drill candidate</h2><p>{esc(best["arm"])}</p><table><tr><th>Metric</th><th>Baseline</th><th>Candidate</th></tr>'
        table+=''.join(f'<tr><td>{esc(k)}</td><td>{v:.3f}</td><td>{best["candidate"][k]:.3f}</td></tr>'
                       for k,v in best['control'].items())
        table+='</table><p>Walking strikes in green. Receptions in yellow. Each point is one screened candidate.</p>'+chart(history)
    links=[]
    for directory in sorted(arena.OUT.glob('pv2_*'),key=lambda p:p.stat().st_mtime,reverse=True):
        if not (directory/'summary.json').exists(): continue
        match_links=[f'<a href="../{esc(p.name)}">{esc(p.name)}</a>' for p in sorted(arena.OUT.glob(directory.name.replace('pv2_','arena_pv2_')+'*_replay.json'))]
        links.append(f'<li><a href="../{directory.name}/summary.json">{directory.name}</a> &middot; '+' &middot; '.join(match_links)+'</li>')
    write(ROOT/'index.html',f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="refresh" content="15"><title>Arena passing search</title>
<style>body{{background:#112327;color:#e6f5f2;font:17px system-ui;max-width:960px;margin:40px auto;padding:0 20px}}a{{color:#75e0c0}}dl{{display:grid;grid-template-columns:12em 1fr}}dd{{margin:0}}td,th{{padding:6px 18px;text-align:left}}li{{margin:.8em 0;overflow-wrap:anywhere}}svg{{width:100%}}</style>
<h1>Arena passing search</h1><dl>{details}</dl><p>GPU {esc(sensors.get('temp','pending'))} &deg;C &middot; Free RAM {esc(round(sensors.get('free',0),1))} GiB &middot; Guard {esc(sensors.get('action','pending'))}</p>
{table}<h2>Recorded match comparisons</h2><p><a href="../../arena_compare.html">Open side-by-side replay player</a></p><ul>{''.join(links[:8])}</ul>''')
    print(payload,flush=True)


def parse(path,n):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=n: raise ValueError('Incorrect drill count')
    walking=[]
    for i,r in enumerate(rows):
        if int(r['trial'])!=i or r['mode']!='brain' or r['walkIn']!=str(i//8%2) or r['struck'] not in ('0','1') or None in r:
            raise ValueError('Invalid drill row')
        for field in ('approachTime','pathDistance','yawRotation','orbitSeconds','falls','turns'):
            val=float(r[field])
            if not math.isfinite(val) or val<0: raise ValueError('Invalid motion measurement')
        if r['walkIn']=='1': walking.append(r)
    def avg(field, selected=walking):
        return sum(float(r[field]) for r in selected)/len(selected)
    def share(predicate, selected=rows):
        return sum(predicate(r) for r in selected)/len(selected)
    strikes=sum(r['struck']=='1' for r in rows)
    flight=share(lambda r:bool(r['outcome']))
    return dict(walk=share(lambda r:r['struck']=='1',walking),
                receive=share(lambda r:r['outcome']=='receiver' and 0<=float(r['duration'])<=4),
                flight=flight, contact=flight*n/max(1,strikes), seconds=avg('approachTime'),
                circling=avg('orbitSeconds'), rotation=avg('yawRotation'),
                turns=avg('turns'), distance=avg('pathDistance'), falls=avg('falls',rows))


def run_drill(name,arm,seed,n):
    result=ROOT/(name+'.json')
    expected=dict(arm=arm,seed=seed,n=n)
    if result.exists():
        saved=json.loads(result.read_text())
        if any(saved[k]!=v for k,v in expected.items()): raise arena.Halt('Saved drill inputs differ')
        return parse(arena.OUT/saved['file'],n)
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    for attempt in range(2):
        label=f'{PREFIX}_{name}_{time.time_ns()}'
        try:
            arena.player_block(folder,GUARD,label,arm,n,180,False,seed,drills=True)
            if (arena.OUT/(label+'.done')).read_text()!=f'{arm} {seed} {n}': raise ValueError('Wrong drill inputs')
            file=label+'.csv'
            stats=parse(arena.OUT/file,n)
            save(result,dict(**expected,file=file,results=stats))
            return stats
        except arena.Halt:
            raise
        except Exception as error:
            with (folder/'failures.txt').open('a') as stream: print(repr(error),file=stream)
            if attempt: raise


def benchmark():
    path=ROOT/'benchmark.json'
    if path.exists(): return json.loads(path.read_text())['workers']
    key=time.time_ns()
    start=time.monotonic()
    for i in range(2): run_drill(f'bench_{key}_s{i}',BASE,801351+32*i,16)
    serial=time.monotonic()-start
    start=time.monotonic()
    with ThreadPoolExecutor(2) as executor:
        jobs=[executor.submit(run_drill,f'bench_{key}_p{i}',BASE,801351+32*i,16) for i in range(2)]
        for job in jobs: job.result()
    parallel=time.monotonic()-start
    identical=all(parse(arena.OUT/json.loads((ROOT/f'bench_{key}_s{i}.json').read_text())['file'],16)==
                  parse(arena.OUT/json.loads((ROOT/f'bench_{key}_p{i}.json').read_text())['file'],16) for i in range(2))
    workers=2 if serial>=parallel*1.2 and GUARD.peak<78 and not GUARD.pauses and identical else 1
    save(path,dict(serialSeconds=serial,parallelSeconds=parallel,workers=workers,peak=GUARD.peak,
                   identical=identical))
    return workers


def candidate(i,history):
    rng=random.Random(39721+i)
    if i==0: return [9,16,21,15,12,9,52,15,94,0,2]
    seen={tuple(r['params']) for r in history}
    if i<32:
        for extra in range(32):
            values=[]
            for j,(lo,hi) in enumerate(RANGES):
                columns=list(range(32))
                random.Random(1159+j).shuffle(columns)
                values.append(min(hi,lo+(hi-lo+1)*columns[(i+extra)%32]//32))
            if tuple(values) not in seen: return values
    leaders=sorted(history,key=lambda r:r['score'],reverse=True)[:8]
    since_best=i-max(range(len(history)),key=lambda j:history[j]['score']) if history else 0
    while True:
        mode=rng.random()
        if mode<(.6 if since_best<32 else .3) and leaders:
            parent=rng.choice(leaders)['params']
            values=[max(lo,min(hi,round(rng.gauss(v,(hi-lo)*.14)))) for v,(lo,hi) in zip(parent,RANGES)]
        else:
            values=[rng.randint(lo,hi) for lo,hi in RANGES]
        if mode>=.85 and leaders:
            values=rng.choice(leaders)['params'].copy()
            values[10]=(values[10]+rng.randint(1,2))%3
            values[0]=rng.randint(*RANGES[0])
        if since_best>=64 and leaders: values[10]=(leaders[0]['params'][10]+1+i%2)%3
        if tuple(values) not in seen: return values


def score(a,b):
    def reduce(k):
        return max(-1,min(1,(a[k]-b[k])/max(a[k],.15)))
    return (.25*(b['receive']-a['receive'])+.20*(b['walk']-a['walk'])+.15*reduce('seconds')+
            .15*reduce('circling')+.10*(b['contact']-a['contact'])+
            .10*(reduce('rotation')+reduce('turns'))/2+.05*reduce('falls'))


def gate(a,b):
    return (b['walk']>=.5 and b['receive']>=.30 and b['walk']>a['walk'] and b['receive']>a['receive'] and
            b['seconds']<=.75*a['seconds'] and b['circling']<=.5*a['circling'] and
            b['falls']<=a['falls']+.10 and b['contact']>=a['contact']-.05)


def compare(i,arm,matches,history,exploratory=False):
    name=f'{PREFIX}_{i}_{"explore" if exploratory else "m"}{matches}'
    status('Exploratory matches' if exploratory else 'Match validation',history,arm=arm,matchesPerArm=matches,
           estimatedMinutes=round((matches*2)*.85),report=name)
    arena.KEYS.add(arm)
    arena.main([name,BASE,arm,'--player','--matches',str(matches),'--record'],GUARD)
    folder=arena.OUT/name
    ok,_=review(folder,'completed')
    data=json.loads((folder/'summary.json').read_text())
    a,b=(data['means'][key] for key in ('0','1'))
    delta=data['difference_low_high']['1']['completed']
    gameplay=(b['attempts']>=2 and b['completed']>=1 and (b['completion'] or 0)>=.45 and
              (b['accuracy'] or 0)>=.45 and b['drops']<=.6 and b['circling']<=a['circling']*.5)
    save(folder/'passing_v2.json',dict(exploratory=exploratory,regressionGate=ok,gameplayGate=gameplay,
         completionDelta95=delta,baseline=a,candidate=b))
    if matches<=6: return ok
    if matches==24: return ok and gameplay
    return ok and gameplay and data['releaseReady'][1] and all(data['sufficientPassSample']) and delta[1]>0


def run(smoke_only):
    arena.EXE=PLAYER
    arena.LIMITS=dict(arena.LIMITS,free_gb=None,critical_gb=None,commit=None,freeze=str(FREEZE),disk_reserve=DISK_RESERVE)
    def fingerprint():
        return dict(**arena.fingerprint(),player=hashlib.sha256(
            (PLAYER.parent/(PLAYER.stem+'_Data')/'Managed/FootballArena.dll').read_bytes()).hexdigest(),
            limits=arena.LIMITS)
    identity=fingerprint()
    manifest=ROOT/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity: raise arena.Halt('Sources or build changed')
    if not manifest.exists(): save(manifest,identity)
    status('Smoke drills',arm=BASE,trials=16)
    initial=run_drill('smoke_base',BASE,956221,16)
    smoke_arm='nav_'+'_'.join(map(str,candidate(0,[])))
    first=run_drill('smoke_nav',smoke_arm,956221,16)
    status('Smoke complete',baseline=initial,candidate=first)
    if smoke_only: return
    compare('pipeline',smoke_arm,2,(),exploratory=True)
    status('Throughput benchmark',estimatedMinutes=5)
    workers=benchmark()
    path=ROOT/'history.json'
    history=json.loads(path.read_text()) if path.exists() else []
    last_explore=json.loads((ROOT/'explored.json').read_text()) if (ROOT/'explored.json').exists() else []
    if history and history[-1].get('confirmed'):
        status('Validated candidate ready for replay review',history,arm=history[-1].get('winningArm',history[-1]['arm']))
        return
    with ThreadPoolExecutor(workers) as pool:
        while True:
            arena.monitor(ROOT,GUARD)
            if fingerprint()!=identity: raise arena.Halt('Sources or build changed')
            i=len(history)
            params=candidate(i,history)
            arm='nav_'+'_'.join(map(str,params))
            group=i//4
            def paired(stage,n,seed):
                status(stage,history,arm=arm,trialCountPerArm=n,estimatedMinutes=round(n*4.7/60*2/workers,1),workers=workers)
                jobs=[pool.submit(run_drill, f'{stage}_{key}',value,seed,n)
                      for key,value in ((f'b{group}' if n<128 else f'b{i}',BASE),(f'c{i}',arm))]
                return [job.result() for job in jobs]
            a,b=paired('screen16',16,960200+group*200)
            level=16
            if b['falls']<=a['falls']+.25 and (i==0 or score(a,b)>0 or b['walk']>=.375):
                a,b=paired('screen48',48,1070200+group*200)
                level=48
            confirmed=False
            if level==48 and (i==0 or (b['walk']>=.35 and b['receive']>=.19 and score(a,b)>.065)):
                a,b=paired('verify128',128,1220200+i*160)
                level=128
                if gate(a,b) and compare(i,arm,6,history) and compare(i,arm,24,history):
                    confirmed=compare(i,arm,72,history)
            result=dict(arm=arm,params=params,control=a,candidate=b,score=score(a,b),trials=level,confirmed=confirmed)
            history.append(result)
            save(path,history)
            status('Candidate evaluated',history,**result)
            if confirmed:
                status('Validated candidate ready for replay review',history,arm=arm)
                return

            # Give the user recorded gameplay early, then periodically review a stronger challenger.
            if (i==0 or (i+1)%32==0) and i not in last_explore:
                candidates=[(j,r) for j,r in enumerate(history) if r['trials']>=48 and
                            r['candidate']['falls']<=r['control']['falls']+.15 and r['candidate']['contact']>=.65]
                if candidates:
                    index,best=max(candidates,key=lambda pair:pair[1]['score'])
                    if (i+1)%96==0:
                        status('Plateau holdout',history,arm=best['arm'],trialCountPerArm=128)
                        seed=1860200+i*160
                        checks=[pool.submit(run_drill,f'plateau_{i}_{j}',value,seed,128)
                                for j,value in enumerate((BASE,best['arm']))]
                        control,challenger=[job.result() for job in checks]
                        save(ROOT/f'plateau_{i}.json',dict(arm=best['arm'],control=control,candidate=challenger))
                        if gate(control,challenger) and compare(f'{i}_fresh',best['arm'],24,history) and compare(f'{i}_fresh',best['arm'],72,history):
                            history[-1]['confirmed']=True
                            history[-1]['winningArm']=best['arm']
                            save(path,history)
                            status('Validated candidate ready for replay review',history,arm=best['arm'])
                            return
                    compare(f'{i}_{index}',best['arm'],6,history,exploratory=True)
                last_explore.append(i)
                save(ROOT/'explored.json',last_explore)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke-only',action='store_true')
    parser.add_argument('--revision',choices=['routecommit'])
    args=parser.parse_args()
    if args.revision:
        PREFIX=f'pv2_{args.revision}'
        ROOT=arena.OUT/f'pass_search_v2_{args.revision}'
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.smoke_only)
        except (Exception,KeyboardInterrupt) as error:
            status('Stopped',reason=str(error))
            raise
