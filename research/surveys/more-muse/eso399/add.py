from gather import *
sys.path.append('../preflight')
from lit import query
from inventory399 import lookup
import csv
def blocks():
    more=[t for t in read(dest/'extra.csv') if t['obs_collection']=='MUSE' and t['target_name']=='BID-1063']
    with ThreadPoolExecutor(2) as p:
        data=list(p.map(gs.probe,sorted(more,key=lambda t:float(t['t_min']))))
    save('bid.csv',data)
    print([(r['scale'],r['t_min'],r['t_exptime'],len(r['raw'].split())) for r in data],flush=True)
    raw=[n for t in cubes.blocks+data for n in t['raw'].split()]
    assert len(raw)==len(set(raw))
def papers():
    jobs=[('alias','fulltext "MCG-06-44-017" OR fulltext "MCG -06-44-017" OR fulltext "MCG-6-44-17" OR fulltext "2007.0-3433" OR fulltext "ESO 399-G 020"'),('swift','fulltext "2006.9-3435" OR fulltext "2006.9-3433" OR fulltext "BID-1063" OR fulltext "ESO 399-G 20" OR fulltext "ESO 399-G020"')]
    r=[query(t) for t in jobs]
    save('alias-queries.csv',[t for t,_ in r])
    rows=[t for _,data in r for t in data]
    if rows:save('aliases.csv',rows)
    else:Path('aliases.csv').write_text('search,id,arxiv,title\n')
def props():
    eso='https://archive.eso.org/tap_obs/sync'
    t=lookup(('props',eso,"SELECT TOP 100 prog_id,prog_title,object,ins_mode,dp_id FROM dbo.raw WHERE object IN ('ESO 399-20','BID-1063') AND instrument='MUSE'"))
    save('prop-query.csv',[t])
    if (dest/'props.csv').exists():save('proposals.csv',read(dest/'props.csv'))
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:list(p.map(lambda f:f(),[blocks,papers,props]))
