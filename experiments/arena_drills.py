"""Run 100 controlled starts per configuration across two interleaved seeds in a clean editor."""
import json,re,sys,time
from arena_runner import Guard, Halt, NS, OUT, REPORT, KEYS, cmd, cs, editor_ready, fingerprint, monitor

def drills(name,arms):
    if not re.fullmatch('[a-zA-Z0-9_]+',name) or not arms: raise ValueError('Specify an ID and arms')
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(arms=arms,seeds=[1,2],perZone=10,scale=4,**fingerprint())
    path=folder/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=config: raise Halt('Drill inputs changed')
    path.write_text(json.dumps(config,indent=2))
    guard=Guard()
    for seed in (1,2):
        for i,settings in list(enumerate(arms))[::1 if seed==1 else -1]:
            flags=set(settings.split(','))
            if flags-KEYS or flags & {'touch','adjust'} and 'v2' not in flags: raise Halt('Invalid features')
            done=folder/f'seed{seed}_arm{i}.json'
            expected='Both' if 'both' in flags else 'Right'
            def valid(data):
                return data['seed']==seed and data['starts']==len(data['results'])==50 and data['feet']==expected
            if done.exists():
                if not valid(json.loads(done.read_text())): raise Halt('Corrupt drill report')
                continue
            editor_ready()
            if monitor(folder,guard)!='go': raise Halt('Resources unavailable')
            label=f'{name}_{seed}_{i}_{time.time_ns()}'
            cmd('editor.playmode','start')
            try:
                time.sleep(8)
                # Session configures the motor model and provides an Editor heartbeat.
                start=cs(f'{NS}ArenaSession.Start("{label}","{settings}",1,180,false)')
                if not start.startswith('Evaluating'): raise Halt(start)
                result=cs(f'{NS}ApproachDrill.Begin(10,4f,{seed})')
                if '50 starts' not in result: raise Halt(result)
                last=None
                while True:
                    action=monitor(folder,guard)
                    if action=='restart': raise Halt('Restart required')
                    cs(f'{NS}ArenaSession.Poll({str(action=="pause").lower()})')
                    progress=cs(f'{NS}ApproachDrill.Progress()')
                    if progress.endswith('(finished)'): break
                    if progress!=last or action=='pause': last,changed=progress,time.monotonic()
                    if time.monotonic()-changed>180: raise Halt('Drill stalled')
                    time.sleep(6)
                cs(f'{NS}ApproachDrill.Report("{label}")')
                report=REPORT/f'drill_{label}.json'
                data=json.loads(report.read_text())
                if not valid(data): raise Halt('Invalid drill')
                done.write_bytes(report.read_bytes())
                print(label,data['timedOutRate'],data['circlingRate'],data['meanKickScore'])
            finally:
                cmd('editor.playmode','stop')
                time.sleep(6)

if __name__=='__main__': drills(sys.argv[1],sys.argv[2:])

