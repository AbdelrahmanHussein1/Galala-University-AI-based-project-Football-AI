"""Matched evaluation of the opt-in simplified approach recovery."""
import json, msvcrt
import arena_runner as arena
from pass_search_v2 import Guard
from simple_football_eval import export_pair
arena.EXE=arena.PROJECT/'Builds/ApproachRecovery/ApproachRecovery.exe'
arena.KEYS.add('simple')
arena.LIMITS=dict(arena.LIMITS,free_gb=None,critical_gb=None,commit=None)
name='simple_recovery01'
with (arena.OUT/'simple_football.lock').open('a+b') as lock:
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    arena.main([name,'simple,space,defend','simple,space,defend,recover,swap','--player','--matches','24','--record'],Guard())
    folder=arena.OUT/name
    manifest=json.loads((folder/'manifest.json').read_text())
    links=[export_pair(folder,manifest,i) for i in sorted({job[0] for job in manifest['jobs']})]
    page=folder/'comparison.html'
    page.write_text(page.read_text(encoding='utf-8')+'<h2>Matched replays</h2><ul>'+''.join(links)+'</ul>',encoding='utf-8')
