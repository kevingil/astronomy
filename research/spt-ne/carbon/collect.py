"""Retain identifiers and measurements from successful archive responses."""
from prior95 import *
def cached(key,log):
    t=next(t for t in read(log) if t['service']=='C95-'+key)
    p=cache/('prior-C95-'+key)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==t['sha']
    return p
def gather():
    out=[]
    for tag in ['deep','wide_survey']:
        for t in read(cached('list_candidate'+tag,'spectra-queries.csv')):
            q=next(r for r in read('euclid.csv') if r['id']==t['object_id'])
            out.append(dict(release=tag,sep=q['sep'],**{k:t[k] for k in ['object_id','spe_rank','spe_z','spe_z_err','spe_z_prob','spe_z_rel']}))
    save('redshifts.csv',out)
    print(len(set(t['object_id'] for t in out)),min(abs(float(t['spe_z'])-2.6627) for t in out),min(float(t['sep']) for t in out))
    out=[]
    for tag in ['deep','wide_survey']:
        for t in read(cached('list_line'+tag,'spectra-queries.csv')):
            if float(t['spe_line_central_wl_gf'])<=0:continue
            out.append(dict(release=tag,**{k:t[k] for k in ['object_id','spe_rank','spe_line_name','spe_line_flag','spe_line_snr_gf','spe_line_central_wl_gf']}))
    if out:save('nearby-lines.csv',out)
    print(len(out))
    meta=json.loads(cached('mast','queries.csv').read_bytes())
    assert meta['status']=='COMPLETE'
    save('mast.csv',[{k:r[k] for k in ['obsid','obs_collection','obs_id','filters','instrument_name']} for r in meta['data']])
    papers=[]
    for t in json.loads(cached('alias','alternate.csv').read_bytes())['hits']['hits']:
        p=t['metadata']
        papers.append(dict(id=t['id'],arxiv=p.get('arxiv_eprints',[{}])[0].get('value',''),title=p['titles'][0]['title']))
    save('literature.csv',papers)
    if Path('overlap.csv').exists():save('eso.csv',read(cached('eso','overlap.csv')))
if __name__=='__main__':gather()
