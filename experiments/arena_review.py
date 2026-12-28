"""Review a completed isolated two-arm experiment and optionally confirm it."""
import argparse,json,time
from pathlib import Path
from arena_runner import OUT,Guard,main,ensure_replay,validate,Halt,fingerprint

def decision(a,b,metric):
    reasons=[]
    if metric in ('stationary','drops','stalls','circling','turnovers','falls'):
        if b[metric]>=a[metric]: reasons.append('No reduction in '+metric)
    elif b[metric] is None or a[metric] is None or b[metric]<=a[metric]:
        reasons.append('No increase in '+metric)
    for field,threshold,margin in [('score',.65,.05),('contact',.93,.04)]:
        if a[field] is None or b[field] is None or b[field]<max(threshold,a[field]-margin):
            reasons.append('Kick regression in '+field)
    if b['falls']>min(.30,a['falls']+.08): reasons.append('More falls')
    if b['drops']>a['drops']+.15: reasons.append('More drop balls')
    if 'stationary' in b and b['stationary']>a['stationary']+2:
        reasons.append('Increased time with a stationary ball')
    if b['goals']<2 or b['goals']>6: reasons.append('Scoring outside range')
    return reasons

def review(folder,metric):
    manifest=json.loads((folder/'manifest.json').read_text())
    if len(manifest['arms'])!=2 or manifest['seconds']!=180: raise Halt('Requires full two-arm evaluation')
    for i,j,arm in manifest['jobs']:
        name=f"arena_{manifest['id']}_b{i}_a{j}"
        block=json.loads((folder/(name+'.json')).read_text())
        if not block['label'].startswith(name+'_t') or not validate(block,block['label'],arm,manifest['block'],180):
            raise Halt('Invalid report')
        if manifest['record']: ensure_replay(block['label'],manifest['block'])
    from arena_summary import summarize
    summarize(folder)
    summary=json.loads((folder/'summary.json').read_text())
    reasons=decision(summary['means']['0'],summary['means']['1'],metric)
    if metric=='completion' and not all(summary['sufficientPassSample']): reasons.append('Too few passes')
    result={'metric':metric,'reasons':reasons,'screeningPassed':not reasons,
            'deltaAnd95Interval':summary['difference_low_high']['1'].get(metric),
            'automaticPromotion':False}
    (folder/'review.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    return not reasons,manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment')
    parser.add_argument('metric',choices='stationary drops stalls circling completed completion lanes combinations interceptions accuracy'.split())
    parser.add_argument('--confirm',action='store_true')
    args=parser.parse_args()
    folder=OUT/args.experiment
    ok,config=review(folder,args.metric)
    if ok and args.confirm and config['matches']==6:
        if not config['player'] or any(config[k]!=v for k,v in fingerprint().items()): raise Halt('Input change')
        guard=Guard()
        for line in (folder/'hardware.jsonl').read_text().splitlines():
            row=json.loads(line)
            if time.time()-row['time']<3600:
                guard.check(row['time'],row['temp'],row['ac'],row['free'],row['commit'])
        name=args.experiment+'_confirm'
        main([name,*config['arms'],'--player','--matches','24','--record'],guard)
        review(OUT/name,args.metric)

