"""Check both visit provenance and fixed triplets, allowing late downloads to finish in parallel."""
from line_search import *
def check(i,t,phase):
    name=t[phase]+'_s3d.fits'
    record=json.loads((cache/(name+'.json')).read_text())
    p,h,*_=load(i,phase)
    assert record['url'].endswith(name)
    assert record['hdr_sha']==hashlib.sha256((p.tostring()+h.tostring()).encode()).hexdigest()
    return dict(idx=i,field=t['target'],phase=phase,visit=p['VISIT_ID'],association=p['ASNTABLE'],begin=p['DATE-BEG'],end=p['DATE-END'],
                grating=p['GRATING'],target_ra=p['TARG_RA'],target_dec=p['TARG_DEC'],sci_sha=record['sci_sha'])
if __name__=='__main__':
    assert manifest()==(root/'freeze.sha256').read_text()
    ts=read('selected.csv')
    trials=read('trials.csv')
    visits=[]
    out=[]
    for i,t in enumerate(ts):
        deadline=time.time()+400
        while not (cache/(t['late']+'_s3d.fits.json')).exists() and time.time()<deadline:
            if (root/'late.csv').exists() and read('late.csv')[i]['error']:raise RuntimeError(t)
            time.sleep(3)
        e,l=[check(i,t,phase) for phase in ('early','late')]
        assert e['visit']!=l['visit'] and e['sci_sha']!=l['sci_sha']
        assert (datetime.fromisoformat(l['begin'])-datetime.fromisoformat(e['end'])).total_seconds()>=43200
        visits.extend([e,l])
        q=validate(i,trials) if any(int(r['idx'])==i for r in trials) else []
        out.extend(q)
        print(i,t['target'],len(q),[(r['sign'],r['z'],r['late']) for r in q if r['repeat']],flush=True)
    assert len(out)==len(trials)
    save('visits.csv',visits)
    save('results.csv',out)
