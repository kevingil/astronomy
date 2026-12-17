from scan import *
from collections import Counter
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
def evaluate():
    rows=table('results.csv')
    cat=table('catalog.csv')
    def coords(rr):return SkyCoord([float(t['ra']) for t in rr],[float(t['dec']) for t in rr],unit='deg')
    i,d,_=coords(rows).match_to_catalog_sky(coords(cat))
    for q,j,dist in zip(rows,i,d):
        q.update(sep=dist.arcsec,product=cat[j]['name'],label=cat[j]['id'])
        q['hb_both']=int(min(float(q[s+'_'+a+'_Hb']) for s in ['early','late'] for a in 'RC')>1)
        q['stronger']=int(all(float(q[s+'_'+a+'_strong'])>float(q[s+'_'+a+'_weak']) for s in ['early','late'] for a in 'RC'))
    store('matches.csv',rows)
    pos=[r for r in rows if r['sign']==r['repeat']=='1']
    print('offset',[(t['id'],round(t['sep'],3)) for t in pos if t['sep']>.19])
    print('hb',[(t['id'],t['stronger'],round(t['sep'],3)) for t in pos if t['hb_both']])
    print('next',max(t['sep'] for t in pos if t['id']!='57'))
    q=next(t for t in pos if t['id']=='57')
    v=np.arange(3.76,4.035,.0005)
    fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
    for ax,axis in zip(axes,'RC'):
        for stage in ('early','late'):
            vals=[]
            for t in select(groups[stage]):
                if t['grism'][-1]!=axis:continue
                d=np.load(folder/(t['name']+'.npy'),mmap_mode='r')
                x,y=detector(t,float(q['x']),float(q['y']))
                u,h=project(np.full_like(v,x),np.full_like(v,y),v,axis)
                vals.append(map_coordinates(d,[h,u],order=1))
            ax.plot(v,sum(vals)/2,lw=1.1,label=stage)
        for f,label in [(4862.68,'Hβ'),(4960.295,'4960'),(5008.24,'5008')]:
            lam=float(q['wave'])*f/5008.24
            ax.axvline(lam,lw=.8,c='black',ls='--')
            ax.text(lam,.95,label,ha='left',va='top',transform=ax.get_xaxis_transform())
        ax.set_ylabel('Row' if axis=='R' else 'Column')
        ax.legend(loc='upper right',fontsize=8)
    fig.supxlabel('Trial 57 predicted observed wavelength (µm)')
    fig.supylabel('Signed filter score')
    fig.tight_layout()
    fig.savefig('spectra.png',dpi=108)
if __name__=='__main__':evaluate()
