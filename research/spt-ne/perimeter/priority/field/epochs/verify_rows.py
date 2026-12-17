from scan import *
origin=Path('../../../../../deblend/segments')
def coords():
    p={k:(x,y) for k,x,y in [('242',ra,dec),('236',62.80337538,-48.31696603),('84',62.804145,-48.317131),('89',62.814962,-48.313324)]}
    for t in read(origin/'triage.csv'):
        if t['key']=='NE':p['s'+t['id']]=(float(t['ra']),float(t['dec']))
    return p
def parse(t,anchor):
    name=t['name']
    z=dict(name=name,url=address(t),sha_head='',sha_rows='',row1='',n='',size='',offset='',confirmed='',err='')
    result=[]
    try:
        b=chunk(z['url'],0,172800)
        z['sha_head']=hashlib.sha256(b).hexdigest()
        p=fits.Header.fromstring(b)
        im,g,start=metadata(b,len(p.tostring()))
        n=g['NAXIS2']
        a=max(0,int(anchor['NUMBER'])-3600)
        count=min(n-a,7201)
        z.update(row1=a+1,n=count,size=g['NAXIS1'],offset=start+a*g['NAXIS1'])
        total=count*g['NAXIS1']
        step=7400000
        data=b''.join(chunk(z['url'],z['offset']+i,min(step,total-i)) for i in range(0,total,step))
        z['sha_rows']=hashlib.sha256(data).hexdigest()
        g['NAXIS2']=count
        buf=fits.PrimaryHDU().header.tostring().encode()+g.tostring().encode()+data+b'\0'*(-len(data)%2880)
        with fits.open(io.BytesIO(buf),memmap=False) as f:
            d=f[1].data
            x,y=d['ALPHA_J2000'],d['DELTA_J2000']
            i=np.argmin(near(d))
            print(anchor['NUMBER'],d['NUMBER'][i],near(d)[i],flush=True)
            z['confirmed']=int(all(float(d[k][i])==float(anchor[k]) for k in ('NUMBER','ALPHA_J2000','DELTA_J2000','FLAGS')))
            for k,(u,v) in coords().items():
                sep0=np.hypot((x-u)*2394,(y-v)*3600)
                j=sep0.argmin()
                if k.startswith('s') and sep0[j]>.5:continue
                r=d[j]
                result.append(dict(obs=t['obs'],target=k,row=a+j+1,number=int(r['NUMBER']),ra=r['ALPHA_J2000'],dec=r['DELTA_J2000'],dist=sep0[j],win_dist=np.hypot((r['ALPHAWIN_J2000']-u)*2394,(r['DELTAWIN_J2000']-v)*3600),snr=r['SNR_WIN'],flags=r['FLAGS'],flags_win=r['FLAGS_WIN'],mag=r['MAG_AUTO']))
    except Exception as e:z['err']=repr(e)[:220];print(z['err'],flush=True)
    return z,result
def run(lo,hi):
    def load(t):
        rows=[r for f in Path().glob('entries-*.csv') for r in read(f) if r['name']==t['name']]
        return parse(t,min(rows,key=lambda a:sep(a['ALPHA_J2000'],a['DELTA_J2000'])))
    ts=[t for t in read('overlap.csv') if t['kind']=='VIS_STA_CATALOG'][lo:hi]
    meta=[];data=[]
    with ThreadPoolExecutor(2) as pool:
        for m,out in pool.map(load,ts):
            meta.append(m)
            data+=out
            save(f'ranges-{lo}.csv',meta)
            if data:save(f'nearby-{lo}.csv',data)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
