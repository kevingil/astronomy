from scan import *
def get(t):
    rec=products[t['name']]
    offset=int(t['offset'])
    k=offset+((2048*8192+2879)//2880)*2880
    for n in range(3):
        raw,hr=part(rec,k,28800)
        s=io.BytesIO(raw)
        h=fits.Header.fromfile(s)
        if h['EXTNAME']=='DQ':break
        k+=s.tell()+((abs(h['BITPIX'])//8*h['NAXIS1']*h['NAXIS2']+2879)//2880)*2880
    assert h['EXTNAME']=='DQ' and h['BITPIX']==32
    axis=t['grism'][-1]
    q=table('trials.csv')[3]
    x,y=detector(t,float(q['x']),float(q['y']))
    ys=[project(x,y,v,axis)[1] for v in [3.89,4.09]]
    start=int(min(ys))-22
    end=int(max(ys))+22
    assert start>0 and end<2048
    _,meta=part(rec,offset+start*8192,(end-start)*8192)
    _,quality=part(rec,k+s.tell()+start*8192,(end-start)*8192)
    meta.update(dq_start=quality['start'],dq_sha=quality['sha'],zero=h.get('BZERO',0),lo=start)
    print(t['name'],flush=True)
    return meta
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:store('strips.csv',list(pool.map(get,records)))
