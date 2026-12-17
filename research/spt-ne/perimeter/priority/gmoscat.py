from gmos import *
def cat(t):
    meta={k:t[k] for k in ['name','url','md5','band']}
    meta.update(status='',sha='',records='',within='',error='')
    try:
        r=requests.get(t['url'],timeout=85)
        meta['status']=r.status_code
        r.raise_for_status()
        sha=hashlib.sha256(r.content).hexdigest()
        assert sha==t['sha']
        meta['sha']=sha
        with fits.open(io.BytesIO(r.content)) as hd:
            tab=hd['OBJCAT'].data
            print(t['name'],len(tab),tab.names[:30],flush=True)
            w=WCS(hd['SCI'].header).celestial
            a,b=w.all_pix2world(tab['X_IMAGE'],tab['Y_IMAGE'],1)
            out=[]
            for i in range(len(a)):
                if sep(a[i],b[i])>38:continue
                out.append(dict(row=i,ra=a[i],dec=b[i],sep=sep(a[i],b[i]),**{k:tab[k][i] for k in tab.names if k in ('X_IMAGE','Y_IMAGE','X_WORLD','Y_WORLD','NUMBER','FWHM_IMAGE','A_IMAGE','B_IMAGE','THETA_IMAGE','CLASS_STAR','FLAGS','MAG_AUTO','FLUX_AUTO')}))
            meta.update(records=len(tab),within=len(out))
            if out:save(t['name'].split('_')[0]+'-cat.csv',sorted(out,key=lambda d:d['sep']))
            prov=hd['PROVENANCE'].data
            print(prov.names,str(prov[0])[:180],flush=True)
            save(t['name'].split('_')[0]+'-prov.csv',[{k:str(row[k]) for k in prov.names} for row in prov])
    except Exception as e:meta['error']=str(e)[:130] or 'check hash'
    print(t['name'],meta['status'],meta['error'],flush=True)
    return meta
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('gmoscat.csv',list(pool.map(cat,read('gmos.csv'))))
