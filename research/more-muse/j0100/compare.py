from frames import *
def verify():
    name=read('headers.csv')[0]['name']
    t=next(r for r in read('grism.csv') if r['productFilename']==name)
    raw,row=load(t,n=3800000)
    save('compare.csv',[row])
    with fits.open(gs.io.BytesIO(raw),lazy_load_hdus=True) as file:
        h=file[1].header
        v,y=solution(h['SRCXPOS'],h['SRCYPOS'])
        for j in range(1,9):
            d=file[j]
            print(j,d.name,d.shape)
            if d.name=='WAVELENGTH':
                a=d.data
                i=h['SLTSTRT1']-1+np.arange(a.shape[1])
                delta=np.nanmedian(a,axis=0)-v[i]
                print(a[60,::80],v[i[::80]],np.nanpercentile(delta,[1,50,99]))
                break
if __name__=='__main__':verify()
