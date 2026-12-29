from scan import *
def get(t):
    rec=products[t['name']]
    offset=int(t['offset'])
    data,info=part(rec,offset,2048*2048*4)
    assert next(r for k in ['early','late','independent'] for r in table(k+'.csv') if r['name']==t['name'])['sha']==info['sha']
    i=offset+((len(data)+2879)//2880)*2880
    headers=[]
    for n in range(3):
        raw,hr=part(rec,i,28800)
        s=io.BytesIO(raw)
        h=fits.Header.fromfile(s)
        headers.append((h['EXTNAME'],i+s.tell(),h['BITPIX']))
        if h['EXTNAME']=='DQ':break
        i+=s.tell()+((abs(h['BITPIX'])//8*h['NAXIS1']*h['NAXIS2']+2879)//2880)*2880
    print(t['name'],headers,flush=True)
    assert h['EXTNAME']=='DQ' and h['BITPIX']==32
    q=table('trials.csv')[3]
    x,y=detector(t,float(q['x']),float(q['y']))
    u,v=project(x,y,float(q['wave'])*4960.295/5008.24,'R')
    start=int(v)-32
    data,record=part(rec,i+s.tell()+start*8192,64*8192)
    record.update(zero=h.get('BZERO',0),lo=start)
    return record
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:store('dq.csv',list(pool.map(get,select(groups['independent']))))
