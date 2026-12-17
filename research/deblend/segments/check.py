"""Reconcile the frozen predictions, spectra, map associations and pair fits."""
from pathlib import Path
from statistics import median
import csv,hashlib
root=Path(__file__).resolve().parent
def read(n):
    with (root/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def audit():
    for line in (root/'freeze.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    alltriage=read('triage')
    allmaps=read('review')
    assert len(alltriage)==len(allmaps)==94
    for k,counts,kept in [('NE',(297,193,16,380,114,84,158,108,54,16),{42,60,71,88,103,109,134,169,245,538}),('SW',(275,175,9,85,20,10,14,8,7,5),{70,148,169})]:
        for stage in ['early','late']:
            a=read(k+'-'+stage)
            b=read('../'+k+'-'+stage)
            assert len(a)==len(b)==40
            assert [[t[c] for c in ['j','start','block','raw','science']] for t in a]==[[t[c] for c in ['j','start','block','raw','science']] for t in b]
        p=[t for t in read(k+'-positions') if t['usable']=='1']
        sec={t['id'] for t in p if t['other']=='1'}
        a,b=read(k+'-trials'),read(k+'-results')
        assert len(a)==len(b) and all(t.items()<=u.items() for t,u in zip(a,b))
        ns=[len(p),len(sec),sum(t['tag']=='residual' and t['id'] in sec for t in p),len(a)]
        for sign in ['1','-1']:
            trials=[t for t in b if t['id'] in sec and t['sign']==sign]
            hits=[t for t in trials if t['repeat']=='1']
            ns.extend([len(trials),len(hits)])
            if sign=='1':positive={t['trial']:t['id'] for t in hits}
        assert positive=={t['trial']:t['id'] for t in alltriage if t['key']==k}
        review=[t for t in allmaps if t['field']==k]
        assert positive=={t['trial']:t['id'] for t in review}
        maps=read(k+'-maps')
        assert len(maps)==len(positive)*6
        assert all(positive[t['trial']]==t['id'] for t in maps)
        passed=[t for t in review if t['keep']=='1']
        assert {int(t['id']) for t in passed}==kept
        assert tuple(ns+[len(set(positive.values())),len(passed)])==counts
    rows=read('pair')
    assert len(rows)==220 and all(float(t['delta'])<0 and t['bs']==t['bn']=='0' for t in rows)
    groups={(t['line'],t['j']) for t in rows}
    assert len(groups)==20
    best=[min((t for t in rows if (t['line'],t['j'])==g),key=lambda t:float(t['ratio'])) for g in groups]
    assert abs(median(float(t['delta']) for t in best)+18.596)<.002
    assert abs(median(float(t['ratio']) for t in best)-1.088)<.001
    r=read('roman-summary')[0]
    assert r['n']=='3870' and r['missing']=='0' and float(r['clearance'])>.053
    d={(t['id'],t['key']):float(t['sep']) for t in read('nearest')}
    assert .89<d['242','vhs']<.9 and .11<d['236','vhs']<.13
    assert .67<d['242','objects']<.69 and .70<d['242','y6_gold']<.72
    c=read('centroids')
    assert len(c)==136 and len({r['measid'] for r in c})==136
    pair=[r for r in c if r['objectid']=='171821_236']
    assert len(set(t['exposure'] for t in pair))==len(pair)==44
    assert all(float(t['d236'])<float(t['d242']) and t['flags']=='0' for t in pair)
    reg=read('registered')
    assert len(reg)==19 and min(int(t['n']) for t in reg)==18
    g,i=[[float(t['corrected']) for t in reg if t['band']==f] for f in 'gi']
    assert len(g)==9 and len(i)==10 and min(g)>max(i)
    assert abs(median(g)-median(i)-.196)<.0001
    ref=read('comparison')
    assert len(ref)==50 and max(abs(float(t['delta'])) for t in ref)<.129
    assert all(t['id']!='171821_236' for t in ref)
    assert (root/'candidates.pdf').read_bytes().startswith(b'%PDF')
    print('SPT segments verified. 572 positions, 368 secondary, 61 with repeats, 13 localized, 20 pair fits across 11 widths.')
if __name__=='__main__':audit()
