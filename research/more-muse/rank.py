"""Conservative estimates that assign a repeated block ID only its longest product."""
from survey import read,save
from collections import defaultdict
def build():
    rows=[]
    raw=read('eso.csv')
    for g in read('overlap.csv'):
        best={}
        for r in raw:
            key=r['obs_id']
            if r['target_name']!=g['target'] or key not in g['ids'].split():continue
            if key not in best or float(r['t_exptime'])>float(best[key]['t_exptime']):best[key]=r
        by_day=defaultdict(float)
        for r in best.values():by_day[int(float(r['t_min']))]+=float(r['t_exptime'])
        if len(by_day)<2:continue
        total=sum(by_day.values())
        def depth(day):
            first=sum(t for d,t in by_day.items() if d<=day)
            return min(first,total-first)
        split=max(sorted(by_day),key=depth)
        rows.append(dict(target=g['target'],ra=g['ra'],dec=g['dec'],ids=len(best),nights=len(by_day),through_mjd=split,
            total=round(total,1),min_seconds=round(depth(split),1),latest=g['latest'],nircam='' if g['error'] else g['nircam'],hst='' if g['error'] else g['hst'],bands=g['bands'],error=g['error']))
    save('rank.csv',sorted(rows,key=lambda r:-r['min_seconds']))
if __name__=='__main__':build()
