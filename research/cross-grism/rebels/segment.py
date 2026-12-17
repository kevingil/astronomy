from prep import *
def run(name):
    def fetch(name,start,n):
        return part(dict(productFilename=name,dataURI='mast:JWST/product/'+name),start,n)
    data,r=fetch(name,0,86400)
    stream=io.BytesIO(data)
    h=fits.Header.fromfile(stream)
    if not h['NAXIS']:h=fits.Header.fromfile(stream)
    print(name,h['NAXIS1'],h['NAXIS2'],h['BITPIX'],h.get('CTYPE1'),flush=True)
    assert h['BITPIX'] in (16,32,64)
    w=WCS(h).celestial
    coords=[t for t in table('joint.csv') if t['stage']=='early']
    x,y=np.rint(w.all_world2pix([float(t['ra']) for t in coords],[float(t['dec']) for t in coords],0)).astype(int)
    width=h['NAXIS1']; b=h['BITPIX']//8
    lo=min(y)-4;hi=max(y)+5
    assert 0<lo<hi<h['NAXIS2'] and min(x)>4 and max(x)<width-4
    raw,row=fetch(name,stream.tell()+lo*width*b,(hi-lo)*width*b)
    d=np.frombuffer(raw,dtype=f'>i{b}').reshape(-1,width).astype('int64')+h.get('BZERO',0)
    for u,v,t in zip(x,y-lo,coords):
        a=d[v-2:v+3,u-2:u+3]
        k=t['id']
        row.update({k+'_x':u,k+'_y':v+lo,k+'_label':d[v,u],k+'_same25':np.sum(a==d[v,u])})
    row.update(header_sha=r['sha'])
    print(row,flush=True)
    return row
if __name__=='__main__':
    store('segments.csv',[run(p.name.replace('_cat.ecsv','_segm.fits')) for p in sorted(folder.glob('*f4*cat.ecsv'))])
