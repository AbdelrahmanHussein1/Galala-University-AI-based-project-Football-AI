"""Run matched full-length games and export a replay with both arms loaded."""
import argparse
import html
import json
import msvcrt

import arena_runner as arena
from pass_search_v2 import DISK_RESERVE, FREEZE, Guard


def export_pair(folder, manifest, index):
    files=[]
    for arm in range(2):
        block=json.loads((folder/f'arena_{manifest["id"]}_b{index}_a{arm}.json').read_text())
        files.append(json.loads((arena.OUT/(block['label']+'_replay.json')).read_text()))
    payload=json.dumps(files,separators=(',',':')).replace('<','\\u003c')
    page=(arena.ROOT/'experiments/arena_compare.html').read_text(encoding='utf-8-sig')
    page=page.replace('const sources=[null,null];','const sources='+payload+';',1)
    hook='requestAnimationFrame(tick);\n</script>'
    assert page.count(hook)==1
    page=page.replace(hook,'''el('game').replaceChildren(...sources[0].matches.map((_,i)=>new Option('Match '+(i+1),i)));
choose();
requestAnimationFrame(tick);
</script>''')
    (folder/f'before_after_block{index+1}.html').write_text(page,encoding='utf-8')
    return f'<li><a href="before_after_block{index+1}.html">Before and after · Block {index+1}</a></li>'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment')
    parser.add_argument('--matches',type=int,choices=[2,4,6,24,72],default=4)
    args=parser.parse_args()
    if not args.experiment.replace('_','').isalnum(): parser.error('Invalid experiment ID')
    arena.EXE=arena.PROJECT/'Builds/SimpleFootball/SimpleFootball.exe'
    arena.KEYS.add('simple')
    arena.LIMITS=dict(arena.LIMITS,free_gb=None,critical_gb=None,commit=None,freeze=str(FREEZE),disk_reserve=DISK_RESERVE)
    folder=arena.OUT/args.experiment
    folder.mkdir(parents=True,exist_ok=True)
    with (arena.OUT/'simple_football.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        arena.main([args.experiment,'base','simple','--player','--matches',str(args.matches),'--record'],Guard())
        manifest=json.loads((folder/'manifest.json').read_text())
        links=[export_pair(folder,manifest,i) for i in sorted({job[0] for job in manifest['jobs']})]
        path=folder/'comparison.html'
        page=path.read_text(encoding='utf-8')
        path.write_text(page+'<h2>Synchronized replays</h2><ul>'+''.join(links)+'</ul>',encoding='utf-8')


if __name__=='__main__':
    main()
