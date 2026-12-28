"""Local evolutionary search. From repository root: python -u experiments/pass_search.py"""
import csv, hashlib, json, random, shutil, time, traceback, msvcrt
from datetime import date
import arena_runner as ar
from arena_review import review

folder=ar.OUT/'pass_search01'
player=ar.PROJECT/'Builds/PassSearch/PassSearch.exe'
class SearchGuard(ar.Guard):
    # Search only. monitor() still logs the original physical and committed memory.
    def check(self,t,temp,ac,free,commit):
        return super().check(t,temp,ac,free=float('inf'),commit=0)

guard=SearchGuard()
limits=[(30,140),(16,55),(3,18),(80,108)]

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def status(stage,**fields):
    data=dict(time=time.ctime(),stage=stage,**fields)
    save(folder/'status.json',data)
    print(data,flush=True)

def ready():
    waiting=False
    while True:
        if date.today()>=date(2026,12,22): raise ar.Halt('Demo freeze')
        if shutil.disk_usage(folder).free<6*2**30: raise ar.Halt('Disk reserve')
        if ar.monitor(folder,guard)=='go': return
        if not waiting: status('Waiting for safe resources')
        waiting=True
        time.sleep(10)

def propose(i,history):
    rng=random.Random(723991+i)
    used={tuple(r['params']) for r in history}
    if not history: return [90,32,10,94]
    best=sorted(history,key=lambda r:r['fitness'],reverse=True)[:5]
    while True:
        if i%3==0: x=[rng.randint(lo,hi) for lo,hi in limits]
        else:
            parent=rng.choice(best)['params']
            x=[max(lo,min(hi,round(rng.gauss(p,(hi-lo)*.15)))) for p,(lo,hi) in zip(parent,limits)]
        if tuple(x) not in used: return x

def read_trials(path,n):
    with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=n or n%16: raise ValueError('Partial drills')
    for i,r in enumerate(rows):
        if (int(r['trial'])!=i or r['mode']!='brain' or int(r['walkIn'])!=i//8%2 or
            r['struck'] not in ('0','1') or not r['stage'] or None in r or r['cause'] is None):
            raise ValueError('Malformed drill')
    def rate(key): return sum(key(r) for r in rows)/n
    return dict(walk=2*rate(lambda r:r['walkIn']=='1' and r['struck']=='1'),
                attempt=rate(lambda r:r['struck']=='1'),
                flight=rate(lambda r:bool(r['outcome'])),
                success=rate(lambda r:r['outcome']=='receiver' and float(r['duration'])<=4))

def drills(name,arm,seed,n):
    path=folder/(name+'.json')
    if path.exists():
        d=json.loads(path.read_text())
        if (d['arm'],d['seed'],d['n'])!=(arm,seed,n): raise ar.Halt('Drill mismatch')
        return read_trials(ar.OUT/d['file'],n)
    for attempt in range(2):
        ready()
        label=f'ps01_{name}_{time.time_ns()}'
        status('Drills',name=name,arm=arm,seed=seed,n=n)
        try:
            ar.player_block(folder,guard,label,arm,n,180,False,seed,drills=True)
            if (ar.OUT/(label+'.done')).read_text()!=f'{arm} {seed} {n}': raise ValueError('Wrong player settings')
            file=label+'.csv'
            stats=read_trials(ar.OUT/file,n)
            save(path,dict(arm=arm,seed=seed,n=n,file=file,stats=stats))
            return stats
        except ar.Halt: raise
        except Exception:
            traceback.print_exc()
            if attempt: raise
            time.sleep(12)

def qualify(a,b):
    return b['walk']>=.5 and b['walk']>a['walk'] and b['success']>a['success'] and b['flight']>=a['flight']

def matches(i,arm,n):
    ready()
    name=f'ps01_{i}_m{n}'
    status('Match validation',name=name,arm=arm,n=n)
    ar.KEYS.add(arm)
    ar.main([name,'base',arm,'--player','--matches',str(n),'--record'],guard)
    directory=ar.OUT/name
    ok,_=review(directory,'completed')
    m=json.loads((directory/'summary.json').read_text())['means']['1']
    if n==6: return ok
    return (ok and m['attempts']>=2 and m['completed']>=1 and (m['completion'] or 0)>=.45
            and (m['accuracy'] or 0)>=.45 and m['drops']<=.6)

def run():
    ar.EXE=player
    ar.LIMITS=dict(ar.LIMITS,free_gb=None,critical_gb=None,commit=None)
    ready()
    dll=player.parent/'PassSearch_Data/Managed/FootballArena.dll'
    identity=dict(**ar.fingerprint(),dll=hashlib.sha256(dll.read_bytes()).hexdigest(),limits=ar.LIMITS)
    manifest=folder/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity: raise ar.Halt('Changed inputs')
    if not manifest.exists(): save(manifest,identity)
    path=folder/'history.json'
    history=json.loads(path.read_text()) if path.exists() else []
    while not history or not history[-1]['confirmed']:
        ready()
        if any(identity[k]!=v for k,v in ar.fingerprint().items()) or hashlib.sha256(dll.read_bytes()).hexdigest()!=identity['dll']:
            raise ar.Halt('Changed inputs')
        i=len(history)
        params=propose(i,history)
        arm='tune_'+'_'.join(map(str,params))
        seed=441701+i*3
        # Four challengers share a single measured baseline. Holdouts never repeat.
        screen_seed=seed-3*(i%4)
        a=drills(f'control_{i//4}','base',screen_seed,16)
        b=drills(f'{i}_1',arm,screen_seed,16)
        fit=sum(w*(b[k]-a[k]) for k,w in zip(['success','walk','flight'],[4,2,1]))
        passed=False
        if b['walk']>=.375 and b['success']>=a['success'] and fit>0:
            pairs=[]
            for k in (1,2):
                pairs.append([drills(f'{i}_verify{k}_{j}',v,seed+k,64) for j,v in enumerate(['base',arm])])
            avg=[{key:sum(pair[j][key] for pair in pairs)/2 for key in b} for j in (0,1)]
            fit=sum(w*(avg[1][k]-avg[0][k]) for k,w in zip(['success','walk','flight'],[4,2,1]))
            passed=qualify(*avg) and matches(i,arm,6) and matches(i,arm,24)
        history.append(dict(params=params,arm=arm,fitness=fit,control=a,candidate=b,confirmed=passed))
        save(path,history)
        status('Candidate evaluated',iteration=i,**history[-1])
    status('Confirmed candidate for review',**history[-1])

if __name__=='__main__':
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try: run()
        except BaseException as exc:
            status('Stopped',reason=str(exc))
            raise
