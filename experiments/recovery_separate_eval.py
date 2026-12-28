"""Matched pass diagnostics and isolated recovery comparisons."""
import collections,csv,json,msvcrt,time
from pathlib import Path
import arena_runner as arena
import pass_search_v2 as search

name='recovery_separate01'
folder=arena.OUT/name
folder.mkdir(exist_ok=True,parents=True)
arena.EXE=arena.PROJECT/'Builds/ApproachRecovery/ApproachRecovery.exe'
arena.KEYS.add('simple')
arena.LIMITS=dict(arena.LIMITS,free_gb=None,critical_gb=None,commit=None)
search.ROOT=folder/'drills'
search.ROOT.mkdir(exist_ok=True)
arms=['simple,space,defend','simple,space,defend,recover','simple,space,defend,swap','simple,space,defend,recover,swap']
with (arena.OUT/'simple_football.lock').open('a+b') as lock:
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    for i,arm in enumerate(arms):
        print('DRILL',arm,flush=True)
        stats=search.run_drill('arm'+str(i),arm,832201,96)
        info=json.loads((search.ROOT/('arm'+str(i)+'.json')).read_text())
        with (arena.OUT/info['file']).open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
        stats['stages']=dict(collections.Counter(r['stage'] for r in rows))
        stats['outcomes']=dict(collections.Counter(r['outcome'] for r in rows if r['outcome']))
        stats['walkingStages']=dict(collections.Counter(r['stage'] for r in rows if r['walkIn']=='1'))
        (search.ROOT/('analysis'+str(i)+'.json')).write_text(json.dumps(dict(arm=arm,n=len(rows),stats=stats),indent=2))
    print('MATCHES',flush=True)
    arena.main([name,*arms,'--player','--matches','24','--record'],search.Guard())
    manifest=json.loads((folder/'manifest.json').read_text())
    page=(arena.ROOT/'experiments/arena_compare.html').read_text(encoding='utf-8-sig')
    links=[]
    for block in range(2):
        base=json.loads((folder/f'arena_{name}_b{block}_a0.json').read_text())
        for arm in range(1,len(arms)):
            candidate=json.loads((folder/f'arena_{name}_b{block}_a{arm}.json').read_text())
            data=[json.loads((arena.OUT/(x['label']+'_replay.json')).read_text()) for x in (base,candidate)]
            payload=json.dumps(data,separators=(',',':')).replace('<','\\u003c')
            rendered=page.replace('const sources=[null,null];','const sources='+payload+';',1)
            hook='requestAnimationFrame(tick);\n</script>'
            assert rendered.count(hook)==1
            rendered=rendered.replace(hook,"el('game').replaceChildren(...sources[0].matches.map((_,i)=>new Option('Match '+(i+1),i)));\nchoose();\n"+hook)
            filename=f'baseline_vs_arm{arm}_block{block+1}.html'
            (folder/filename).write_text(rendered,encoding='utf-8')
            links.append(f'<li><a href="{filename}">Baseline and {arms[arm]}, block {block+1}</a></li>')
    report=folder/'comparison.html'
    report.write_text(report.read_text(encoding='utf-8')+'<h2>Matched replay comparisons</h2><ul>'+''.join(links)+'</ul>',encoding='utf-8')
