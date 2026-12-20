from overlap import *
visits=groups['early']+groups['late']
def footprint(ra,dec):
    for r in records:r['xy']=wcs(r).all_world2pix(ra,dec,0,quiet=True)
    for wave in [2.56,2.8,2.893,3.1]:
        masks=[]
        for visit in visits:
            ok=[]
            for r in select([visit]):
                x,y=r['xy']
                ok.append((x>0)&(y>0)&(x<2047)&(y<2047)&test(r,wave,x,y)&test(r,wave*4862.68/5008.24,x,y))
            masks.append(np.sum(ok,axis=0))
        a,b,c,d=masks
        yield wave,dict(all4=(a>=2)&(b>=2)&(c>=2)&(d>=2),R1C1=(a==4)&(b==4),R2C2=(c==4)&(d==4),R1C2=(a==4)&(d==4),R2C1=(c==4)&(b==4),any4=(a+c>=4)&(b+d>=4),any3=(a+c>=3)&(b+d>=3))
if __name__=='__main__':
    y,x=np.mgrid[-4500:4501:40,-4500:4501:40]
    ra,dec=53.159769-x*.063/3599,-27.783219+y*.063/3600
    rows=[]
    for wave,masks in footprint(ra,dec):
        for name,m in masks.items():
            rows.append(dict(wave=wave,region=name,n=m.sum(),area=m.sum()*(40*.063/60)**2/np.cos(np.deg2rad(27.78))))
        print(wave,[(r['region'],round(r['area'],3)) for r in rows[-7:]],flush=True)
    store('footprint.csv',rows)
