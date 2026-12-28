"""Compare the pass-window controller with matched drills and games."""
import collections,csv,json,msvcrt
import arena_runner as arena
import pass_search_v2 as search
from simple_football_eval import export_pair
name='moving_align01'
folder=arena.OUT/name
folder.mkdir(exist_ok=True,parents=True)
arena.EXE=arena.PROJECT/'Builds/MovingAlign/MovingAlign.exe'
arena.KEYS.update(['simple','movingalign'])
arena.LIMITS=dict(arena.LIMITS,free_gb=None,critical_gb=None,commit=None)
search.ROOT=folder/'drills'
search.ROOT.mkdir(exist_ok=True)
arms=['simple,space,defend','simple,space,defend,movingalign']
with (arena.OUT/'simple_football.lock').open('a+b') as lock:
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    for i,arm in enumerate(arms):
        stats=search.run_drill('arm'+str(i),arm,65738101,96)
        info=json.loads((search.ROOT/('arm'+str(i)+'.json')).read_text())
        with (arena.OUT/info['file']).open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
        stats['stages']=dict(collections.Counter(r['stage'] for r in rows))
        stats['walkingStages']=dict(collections.Counter(r['stage'] for r in rows if r['walkIn']=='1'))
        (search.ROOT/('analysis'+str(i)+'.json')).write_text(json.dumps(dict(arm=arm,n=len(rows),stats=stats),indent=2))
    arena.main([name,*arms,'--player','--matches','24','--record'],search.Guard())
    manifest=json.loads((folder/'manifest.json').read_text())
    links=[export_pair(folder,manifest,i) for i in sorted({job[0] for job in manifest['jobs']})]
    path=folder/'comparison.html'
    path.write_text(path.read_text(encoding='utf-8')+'<h2>Matched replays</h2><ul>'+''.join(links)+'</ul>',encoding='utf-8')


