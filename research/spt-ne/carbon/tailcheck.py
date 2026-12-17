from controls import *
from scipy.ndimage import map_coordinates
from astropy.wcs import WCS
def ridge():
    rows=[]
    center=read('distance.csv')[0]
    a,b=float(center['ra']),float(center['dec'])
    for key in ['VIS','Q1','Y','J','H']:
        m,h=uv.fits.getdata(uv.cache/(key+'.fits'),header=True)
        w=WCS(h)
        cross=np.arange(-16,17)*.05
        for delta in np.arange(2,14)*.2:
            ra=a-(delta+cross)/np.sqrt(2)/3600/np.cos(np.deg2rad(b))
            dec=b+(delta-cross)/np.sqrt(2)/3600
            u,v=w.all_world2pix(ra,dec,0)
            f=map_coordinates(m,[v,u],order=1)
            i=np.argmax(np.where(abs(cross)<=.301,f,-np.inf))
            left=np.median(f[(cross<-.44)&(cross>-.76)])
            right=np.median(f[(cross>.44)&(cross<.76)])
            rows.append(dict(band=key,along=delta,across=cross[i],peak=f[i],left=left,right=right,excess=f[i]-.5*(left+right)))
    save('ridge.csv',rows)
if __name__=='__main__':
    import controls as ctl
    import runpy
    ridge()
    # Locate the northwestern light peak and transform it back into each block.
    pos=read('distance.csv')[0]
    ra,dec=float(pos['ra']),float(pos['dec'])
    dx=2/np.sqrt(2)
    x,y=uv.w.all_world2pix(ra-dx/3600/np.cos(np.deg2rad(dec)),dec+dx/3600,0)
    orig=ctl.save
    def shifted(j,ls):
        off=read('position.csv')[j]
        ctl.x0=x+(float(off['xshift'])-.05)/.4
        ctl.y0=y+(float(off['yshift'])+.27)/.4
        return ctl.load(j,ls)
    out=[]
    raw=[]
    for label,names in [('CIV',['CIV1548','CIV1551']),('OIII',['OIII1666']),('CIII',['CIII1907','CIII1909'])]:
        lams=air(np.array([lines[n] for n in names])*(1+z0))
        for j in range(4):raw.extend(dict(line=label,**r) for r in shifted(j,lams))
        for kind in ['wave','sky']:
            for band in (['total'] if label=='OIII' else ['total','blue','red']):
                values=np.array([[r[band] for r in raw if r['line']==label and r['kind']==kind and r['block']==j] for j in range(4)])
                for stage,g in [('early',values[:2]),('late',values[2:]),('all',values)]:
                    d=np.median(g,axis=0)
                    bg=d[1:][np.isfinite(d[1:])]
                    score=(d[0]-np.median(bg))/mad(bg,scale='normal')
                    out.append(dict(line=label,kind=kind,component=band,stage=stage,signal=d[0],contrast=score,higher=np.sum(bg>=d[0]),controls=len(bg)))
    save('tail.csv',out)
    save('tail-scores.csv',raw)
