"""Run from the project root with Windows Python 3.10 and psutil."""
import argparse, ctypes, hashlib, json, re, subprocess, time, traceback
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT/'UnityProject'
OUT = ROOT/'experiments/arena_runs'
REPORT = ROOT/'experiments/humanoid_match'
NS = 'FootballArena.EditorTools.'
LIMITS = dict(warm=85, hot=87, warm_seconds=60, cool=78, cool_seconds=180,
              free_gb=3, critical_gb=1.5, commit=.90, timeout=180, failures=2, pauses=3)
KEYS = set('base meet precise steady intercept escape both edge recover swap v2 touch adjust space receive utility return defend adaptive long break short'.split())
KEYS.update(t+s for t in ('Blue','Orange') for s in ('Support','Cautious','Press'))

def run(*args, timeout=30):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, encoding='utf8', errors='replace', timeout=timeout)
    if p.returncode:
        raise RuntimeError((p.stdout+p.stderr)[-600:])
    return p.stdout.strip()

def cmd(*args):
    return run('unity','command','--caller','plugin','--skill','unity-cli','--project-path',str(PROJECT),*args)

def cs(code):
    return cmd('script','eval',code).splitlines()[0]

def read_sensors():
    # GetPerformanceInfo returns commit total and limit in pages, not pagefile usage.
    info = (ctypes.c_size_t*16)()
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info),ctypes.sizeof(info)) or not info[2]:
        raise OSError('Commit information unavailable')
    temp = int(run('nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits',timeout=6).splitlines()[0])
    power = psutil.sensors_battery()
    if power is None or power.power_plugged is None or not 0 < temp < 120:
        raise OSError('Missing power or GPU data')
    return dict(temp=temp,ac=power.power_plugged,free=psutil.virtual_memory().available/2**30,commit=info[1]/info[2])

class Guard:
    def __init__(self):
        self.warm=self.cool=None
        self.pauses=[]
        self.hot=False
    def check(self,t,temp,ac,free,commit):
        self.pauses=[x for x in self.pauses if t-x<3600]
        if temp<85: self.warm=None
        elif self.warm is None: self.warm=t
        if not self.hot and (temp>=87 or (self.warm is not None and t-self.warm>=60)):
            self.hot=True
            self.pauses.append(t)
        if len(self.pauses)>=3: return 'stop'
        if self.hot:
            if temp>=78: self.cool=None
            elif self.cool is None: self.cool=t
            elif t-self.cool>=180: self.hot=False; self.cool=None
        if not ac or self.hot or free<1.5: return 'pause'
        if free<3 or commit>.9: return 'restart'
        return 'go'

def fingerprint():
    models=PROJECT/'Assets/Models'
    files=sorted(p for sub in ('Scripts','Editor','Tests') for p in (PROJECT/'Assets'/sub).rglob('*.cs'))
    files += [PROJECT/'Assets/Scenes/HumanoidMatch.unity',PROJECT/'ProjectSettings/TimeManager.asset']
    digest=hashlib.sha256()
    for p in files:
        digest.update(p.relative_to(PROJECT).as_posix().encode()+p.read_bytes())
    return dict(revision=run('git','rev-parse','HEAD'),source=digest.hexdigest(),
                models={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in models.glob('*.onnx')})

def scene_model(const):
    """The model the match scene plays: the WalkModel or KickModel constant in ArenaBatch.cs."""
    source=(PROJECT/'Assets/Scripts/ArenaBatch.cs').read_text(encoding='utf-8')
    model=re.search(r'\b%s\s*=\s*"([A-Za-z0-9_]+)"'%const,source)
    if not model:
        raise ValueError('Cannot identify the configured '+const)
    return model.group(1)

def default_kick():
    return scene_model('KickModel')

def default_walk():
    return scene_model('WalkModel')

def validate(r,label,settings,n,seconds):
    kick='motor_kick_touch_v2' if 'v2' in settings.split(',') else default_kick()
    if not isinstance(r,dict) or not all(k in r for k in ('schemaVersion','label','configuration','matches','perMatch','matchSeconds','timeScale','walkModel','kickModel')):
        return False
    return (r['schemaVersion']==2 and r['label']==label and r['configuration']==settings
            and r['matches']==len(r['perMatch'])==n and r['matchSeconds']==seconds and r['timeScale']==4
            and r['walkModel'].endswith('/'+default_walk()+'.onnx') and r['kickModel'].endswith('/'+kick+'.onnx')
            and all(abs(x['seconds']-seconds)<.2 and 0<=x['play']['openPlayCompleted']<=x['play']['openPlayAttempts']
                    for x in r['perMatch'])
            and all(sum(x['play'][k] for x in r['perMatch'])==r[k] for k in ('openPlayAttempts','openPlayCompleted','kickOffAttempts'))
            and all(sum(x[k] for x in r['perMatch'])==r[k] for k in ('kicks','kicksTouched','falls','dropBalls')))

class Halt(Exception): pass
class Restart(Exception): pass

def editor_ready():
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        try:
            if cs('!UnityEditor.EditorApplication.isCompiling && !UnityEditor.EditorUtility.scriptCompilationFailed && !UnityEditor.EditorApplication.isPlaying')=='true':
                if cs('UnityEditor.SceneManagement.EditorSceneManager.GetActiveScene().name')!='HumanoidMatch':
                    raise Halt('Open the HumanoidMatch scene before starting')
                return
        except (RuntimeError,IndexError,subprocess.TimeoutExpired): pass
        time.sleep(4)
    raise Halt('Editor not ready')

def restart():
    editor_ready()
    if cs('UnityEngine.SceneManagement.SceneManager.loadedSceneCount == 1 && !UnityEditor.SceneManagement.EditorSceneManager.GetActiveScene().isDirty')!='true':
        raise Halt('Preserving dirty or multiple scenes')
    run('unity','close',str(PROJECT),timeout=90)
    time.sleep(12)
    run('unity','open',str(PROJECT),'--args','-job-worker-count 2 -assetImportWorkerCount 1',timeout=120)
    editor_ready()

def monitor(folder,guard):
    try: data=read_sensors()
    except Exception as exc: raise Halt('Sensor failure') from exc
    action=guard.check(time.time(),**data)
    with (folder/'hardware.jsonl').open('a') as f:
        print(json.dumps(dict(time=time.time(),action=action,**data)),file=f)
    if (OUT/'STOP').exists(): raise Halt('Stop requested')
    if action=='stop': raise Halt('Thermal pause limit')
    return action

def block(folder,guard,label,settings,n,seconds,record):
    editor_ready()
    while (action:=monitor(folder,guard))!='go':
        if action=='restart': raise Restart('Memory')
        time.sleep(10)
    cmd('editor.playmode','start')
    try:
        time.sleep(8)
        result=cs(f'{NS}ArenaSession.Start("{label}","{settings}",{n},{seconds},{str(record).lower()})')
        print(label,result,flush=True)
        if not result.startswith('Evaluating'): raise RuntimeError(result)
        last=None
        changed=time.monotonic()
        while True:
            action=monitor(folder,guard)
            if action=='restart': raise Restart('Memory')
            progress=cs(f'{NS}ArenaSession.Poll({str(action=="pause").lower()})')
            if progress.startswith(f'{n}/{n} '): break
            if progress=='inactive': raise RuntimeError(progress)
            if last!=progress or action=='pause':
                changed=time.monotonic()
                if last!=progress: print(progress,flush=True)
                last=progress
            if time.monotonic()-changed>180: raise Restart('No progress')
            time.sleep(4 if action=='go' else 12)
        cs(f'{NS}HumanoidMatchEvaluation.Report("{label}")')
        if record: cs(f'{NS}MatchReplayRecorder.Save("experiments/arena_runs/{label}_replay.json","{settings}")')
    finally:
        cmd('editor.playmode','stop')
        time.sleep(6)

EXE=PROJECT/'Builds/ArenaSeeded/ArenaSeeded.exe'

def scenario_seed(name,block):
    return 1 + int(hashlib.sha256(name.encode()).hexdigest()[:7],16)*7 + block*100

def check_starts(data,seed,n):
    if seed is None: return
    rows=data['perMatch']
    if [r.get('scenarioSeed') for r in rows]!=list(range(seed,seed+n)):
        raise Halt('Unexpected or repeated match seeds')
    offsets=[r.get('defenderOffset') for r in rows]
    if len(set(offsets))!=n or any(x is None or abs(x)>.401 for x in offsets):
        raise Halt('Invalid starting positions')

def player_block(folder,guard,label,settings,n,seconds,record,seed):
    while (action:=monitor(folder,guard))!='go':
        if action=='restart': raise Halt('Not enough memory to launch player')
        time.sleep(10)
    prefix=OUT/label
    control=prefix.with_suffix('.control')
    progress=prefix.with_suffix('.progress')
    control.write_text('go')
    args=[str(EXE),'-batchmode','-nographics','-logFile',str(prefix.with_suffix('.log')),
          '-arena',str(prefix),settings,str(n),str(seconds),str(seed)]
    if record: args.append('-recordArena')
    proc=subprocess.Popen(args,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
    changed=time.monotonic()
    last=''
    try:
        while proc.poll() is None:
            action=monitor(folder,guard)
            if action=='restart': raise Restart('Memory')
            control.write_text(action)
            now=progress.read_text() if progress.exists() else ''
            if now!=last or action=='pause':
                if now!=last: print(label,now,flush=True)
                last=now
                changed=time.monotonic()
            if time.monotonic()-changed>180: raise Restart('Player stalled')
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: pass
        if proc.returncode: raise RuntimeError(f'Player exited {proc.returncode}')
    finally:
        if proc.poll() is None:
            control.write_text('stop')
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.terminate(); proc.wait(timeout=10)

def ensure_replay(label,n):
    recording=json.loads((OUT/(label+'_replay.json')).read_text())
    if recording.get('stride')!=19 or len(recording['matches'])!=n:
        raise ValueError('Invalid replay header')
    for match in recording['matches']:
        frames=match['frames']
        if len(frames)<19*100 or len(frames)%19 or not match.get('diagnostics'):
            raise ValueError('Invalid replay frames')
        if any(a>b for a,b in zip(frames[::19],frames[19::19])):
            raise ValueError('Non-monotonic frame times')

def main(argv=None,guard=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('arms',nargs='+')
    ap.add_argument('--matches',type=int,choices=[2,4,6,12,24,72],default=6)
    ap.add_argument('--seconds',type=int,choices=[12,180],default=180)
    ap.add_argument('--player',action='store_true')
    ap.add_argument('--record',action='store_true')
    args=ap.parse_args(argv)
    if not re.fullmatch('[a-zA-Z0-9_]+',args.id) or args.record and args.seconds!=180: ap.error('Invalid ID or duration')
    for arm in args.arms:
        flags=set(arm.split(','))
        if not arm or len(flags)!=len(arm.split(",")): ap.error("Empty or duplicate settings")
        if args.player and "v2" in flags: ap.error("v2 requires Editor mode")
        if flags-KEYS or flags & {'touch','adjust'} and 'v2' not in flags: ap.error('Invalid features or missing v2')
    folder=OUT/args.id
    folder.mkdir(exist_ok=True,parents=True)
    n=min(12,args.matches)
    jobs=[(i,j,arm) for i in range(args.matches//n) for j,arm in
          list(enumerate(args.arms))[::1 if i%2==0 else -1]]
    manifest=dict(**vars(args),**fingerprint(),jobs=jobs,limits=LIMITS,block=n,scale=4,seed=scenario_seed(args.id,0) if args.player else None,output=str(folder))
    if args.player:
        manifest['player']=hashlib.sha256((EXE.parent/'ArenaSeeded_Data/Managed/FootballArena.dll').read_bytes()).hexdigest()
    path=folder/'manifest.json'
    raw=json.dumps(manifest,sort_keys=True,indent=2)
    if path.exists() and path.read_text()!=raw: raise Halt('Inputs changed, use a new experiment ID')
    if not path.exists(): path.write_text(raw)
    guard=guard or Guard()
    prev=None
    for i,j,arm in jobs:
        seed=scenario_seed(args.id,i) if args.player else None
        key=f'arena_{args.id}_b{i}_a{j}'
        done=folder/(key+'.json')
        if done.exists():
            saved=json.loads(done.read_text())
            if not re.fullmatch(key+r'_t[0-9]+',saved.get('label','')) or not validate(saved,saved['label'],arm,n,args.seconds):
                raise Halt('Invalid saved block')
            check_starts(saved,seed,n)
            if args.record: ensure_replay(saved['label'],n)
            continue
        if not args.player and prev is not None and prev!=i: restart()
        prev=i
        for trial in range(2):
            label=key+'_t'+str(time.time_ns())
            try:
                if args.player: player_block(folder,guard,label,arm,n,args.seconds,args.record,seed)
                else: block(folder,guard,label,arm,n,args.seconds,args.record)
                report=(OUT if args.player else REPORT)/(label+'_eval.json')
                data=json.loads(report.read_text())
                if not validate(data,label,arm,n,args.seconds): raise ValueError('Invalid report')
                check_starts(data,seed,n)
                if args.record: ensure_replay(label,n)
                tmp=done.with_suffix('.tmp')
                tmp.write_bytes(report.read_bytes())
                tmp.replace(done)
                break
            except Halt: raise
            except Exception:
                with (folder/'failures.txt').open('a') as f: traceback.print_exc(file=f)
                if trial: raise
                if not args.player: restart()
    print('Completed',folder)
    if __package__:
        from .arena_summary import summarize
    else:
        from arena_summary import summarize
    summarize(folder)

if __name__=='__main__': main()

