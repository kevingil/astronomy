"""Fit native [O III] 5007 and H beta emission at the three positive peaks."""
from screen import *
from fit import fit,centroid,image,extract
from astropy.coordinates import SkyCoord

def native():
    out=[]
    offsets=read('early-offsets.csv')+read('late-offsets.csv')
    for r in read('tests.csv'):
        if r['sign']!='1': continue
        for j in range(5):
            for name,rest in [('OIII',5006.84),('Hb',4861.33)]:
                mu=(1+float(r['z']))*rest
                start=max(t for t in starts if t<=mu)
                v,d,w0=load(j,start)
                shift=np.array([float(offsets[j][k]) for k in ['dx','dy']])
                px,py=np.array(w0.all_world2pix(float(r['ra']),float(r['dec']),0))-shift
                i,l=round(py),round(px)
                sy,sx=np.s_[i-12:i+13,l-12:l+13]
                y,x=np.mgrid[sy,sx]
                x,y=(x-px)*.2,(y-py)*.2
                d=d[:,sy,sx]
                u,q,s,amp,bg=centroid(image(v,d,mu),x,y)
                ra,dec=w0.all_pix2world(px+u/.2+shift[0],py+q/.2+shift[1],0)
                dist,index=tree.query(w.all_world2pix(ra,dec,0))
                spec=extract(v,d,x,y,u,q)
                lam,width,flux,snr=fit(v,spec,mu)
                out.append(dict(id=r['id'],block=j,line=name,ra=round(float(ra),8),dec=round(float(dec),8),
                     z=round(lam/rest-1,6),peak=round(snr,2),west=round(u,3),north=round(q,3),
                     sep=round(dist*.4,3),catalog=cat[index]['product'],label=cat[index]['label']))
    save('refined.csv',out)
if __name__=='__main__':
    native()
