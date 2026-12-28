"""Bounded overnight screen. Never change defaults based on short trials."""
import json,sys,time
from arena_runner import OUT,Guard,Halt,main,fingerprint
from arena_review import review

def screen(prefix,revision=False,passing=False):
    if not prefix.isidentifier() or not prefix.isascii(): raise ValueError('Use an ASCII identifier')
    guard=Guard()
    started=time.monotonic()
    source=fingerprint()
    series=[
        ('steady','steady','stationary'),
        ('intercept','intercept','completed'),
        ('handoff','swap','stationary'),
    ] if revision else [
        ('escape','escape','stationary'),
        ('recovery','recover','stationary'),
        ('support','space','lanes'),
        ('receiving','receive','completed'),
        ('passing','utility','completed'),
    ]
    if passing:
        series=[('meet','meet','completed'),('precision','precise','completed')]
    for name,candidate,metric in series:
        if time.monotonic()-started>4*3600: raise Halt('End of evaluation window')
        if fingerprint()!=source: raise Halt('Unity sources or models changed during run')
        key=prefix+'_'+name
        main([key,'base',candidate,'--player','--matches','6','--record'],guard)
        ok,_=review(OUT/key,metric)
        if ok and metric=='lanes':
            m=json.loads((OUT/key/'summary.json').read_text())['means']
            ok=m['1']['completed']>m['0']['completed']
        if ok and metric=='completed':
            m=json.loads((OUT/key/'summary.json').read_text())['means']
            ok=m['1']['turnovers']<=m['0']['turnovers']+1
        if ok:
            if fingerprint()!=source: raise Halt('Inputs changed before confirmation')
            confirm=key+'_confirm'
            main([confirm,'base',candidate,'--player','--matches','24','--record'],guard)
            review(OUT/confirm,metric)
    print('All scheduled screens complete',flush=True)

if __name__=='__main__': screen(sys.argv[1], '--revision' in sys.argv[2:], '--passing' in sys.argv[2:])

