"""Which Gemini slitlets could have covered peak 89?"""
from gemini import *
from scipy.ndimage import median_filter,label,find_objects
def distances():
    rows=[]
    for mask in ['GS2012BQ059-15','GS2011AC003-13','GS2011AC003-14']:
        for item in read('mask-'+mask+'.csv'):
            t={k.lower():v for k,v in item.items()}
            x,y=rel(float(t['ra'])*15,float(t['dec']))
            bound=.5*np.hypot(float(t['slitsize_x']),float(t['slitsize_y']))+np.hypot(float(t['slitpos_x']),float(t['slitpos_y']))
            rows.append(dict(mask=mask,id=t['id'],west=x,north=y,dist=np.hypot(x,y),bound=bound,clearance=np.hypot(x,y)-bound))
    save('clearance.csv',sorted(rows,key=lambda t:t['clearance']))
def measure(name):
    r=requests.get(root+'file/'+name+'.fits',timeout=65)
    r.raise_for_status()
    digest=hashlib.sha256(r.content).hexdigest()
    hd=fits.open(io.BytesIO(r.content))
    h=hd[2].header
    x,y=WCS(h).all_world2pix(a,b,0)
    out=[]
    for u in [180,370,500,630,820]:
        levels=np.median(hd[2].data[:,u-35:u+35],axis=1)
        levels=median_filter(levels,5)
        lo,hi=np.percentile(levels,[3,95])
        print(name,u,np.round([lo,hi,y,levels[round(float(y))]],2),flush=True)
        for p in [.15,.35,.55]:
            cut=lo+(hi-lo)*p
            sl=find_objects(label(levels>cut)[0])
            for i,(s,) in enumerate(sl):
                if s.stop-s.start<10 or abs(.5*(s.start+s.stop)-y)>460:continue
                out.append(dict(name=name,sha=digest,mask=hd[0].header['MASKNAME'],u=u,lo=lo,hi=hi,p=p,start=s.start,end=s.stop-1,predicted=float(y),delta=max(s.start-float(y),float(y)-s.stop+1,0)))
    return out
if __name__=='__main__':
    distances()
    rows=[]
    for name in ['S20131107S0103','S20131107S0106','S20130828S0140']:rows+=measure(name)
    save('slits.csv',rows)
