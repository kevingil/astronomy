from gemini import *
def image(name):
    url=root+'file/'+name+'.fits'
    r=requests.get(url,timeout=70)
    r.raise_for_status()
    hd=fits.open(io.BytesIO(r.content))
    hdr=hd[0].header
    fields=['MASKNAME','OBJECT','GRATING','EXPTIME','PA','RA','DEC','OBSTYPE','FILTER1','FILTER2']
    item=dict(name=name,sha=hashlib.sha256(r.content).hexdigest(),**{k:hdr.get(k,'') for k in fields})
    print(item,flush=True)
    print(hd[1].shape,[(k,hd[1].header.get(k)) for k in ['CCDSUM','CD1_1','CD1_2','CD2_2','CRPIX1','CRPIX2','CRVAL1','CRVAL2','DATASEC']],flush=True)
    if name.endswith('0101'):
        import matplotlib.pyplot as plt
        z=hd[2].data.astype(float)
        fig,ax=plt.subplots(figsize=(5,7),layout='constrained')
        ax.imshow(z,origin='lower',vmin=np.median(z)-7,vmax=np.median(z)+70,cmap='gray')
        fig.savefig('/tmp/gacq.png',dpi=103)
    return item
if __name__=='__main__':
    save('acquisition.csv',[image(name) for name in ['S20131107S0101','S20131107S0100']])
