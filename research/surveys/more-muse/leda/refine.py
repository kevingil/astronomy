"""Use a fixed aperture for the spectrum and log the separate line image offset."""
from screen import *
from fit import fit,centroid,image,extract
import functools
@functools.lru_cache(maxsize=3)
def memo(j,k):return load(j,k)
def native():
    rows=[]
    offsets={int(t['j']):t for t in read('early-offsets.csv')+read('late-offsets.csv')}
    for j in early+late:
        for t in read('tests.csv'):
            if t['sign']!='1' or t['repeat']!='1':continue
            for line,rest in [('OII',3727.42),('Hb',4861.33),('weak',4958.91),('OIII',5006.84),('Ha',6562.80)]:
                mu=rest*(1+float(t['z']))
                if not 4806<mu<9294:continue
                k=max(k for k in starts if k<=mu)
                v,d,w0=memo(j,k)
                shift=np.array([float(offsets[j][n]) for n in ['dx','dy']])
                px,py=np.array(w0.all_world2pix(float(t['ra']),float(t['dec']),0))-shift
                i,l=round(py),round(px)
                sy,sx=np.s_[max(i-12,0):i+13,max(l-12,0):l+13]
                y,x=np.indices(d[0,sy,sx].shape)
                x,y=(x+sx.start-px)*.2,(y+sy.start-py)*.2
                a=d[:,sy,sx]
                im=image(v,a,mu)
                if not np.isfinite(im[np.hypot(x,y)<.62]).all():continue
                west,north,s,amp,bg=centroid(im,x,y)
                ra,dec=w0.all_pix2world(px+west/.2+shift[0],py+north/.2+shift[1],0)
                dist,idx=tree.query(w.all_world2pix(ra,dec,0))
                spec=extract(v,a,x,y,0,0)
                lam,width,flux,snr=fit(v,spec,mu)
                rows.append(dict(id=t['id'],block=j,line=line,z=round(lam/rest-1,7),flux=round(flux,3),
                    peak=round(snr,2),west=round(west,3),north=round(north,3),spatial_sigma=round(s,3),
                    ra=round(float(ra),8),dec=round(float(dec),8),sep=round(dist*.4,3),catalog=cat[idx]['product'],label=cat[idx]['label']))
        print(j,len(rows),flush=True)
    if rows:save('refined.csv',rows)
if __name__=='__main__':native()
