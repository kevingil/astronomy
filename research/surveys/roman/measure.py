from query import *
from scipy.ndimage import map_coordinates
from collections import defaultdict
def score(a):
    sky=a[1:]
    if not np.isfinite(a[0]) or np.isfinite(sky).sum()<20:return "",0,int(np.isfinite(sky).sum())
    m=np.nanmedian(sky);s=1.4826*np.nanmedian(abs(sky-m))
    return round((a[0]-m)/s,2),int(np.sum(sky>=a[0])),int(np.isfinite(sky).sum())
def extract(z,xy,mat):
    # Register onto the same east/north tangent plane for date and band splits.
    y,x=np.mgrid[-40:41,-40:41]*.05
    u,v=np.linalg.solve(mat,np.stack([-x,y]).reshape(2,-1))
    img=map_coordinates(z,[26+v+xy[1]%1-(xy[1]%1>.5),26+u+xy[0]%1-(xy[0]%1>.5)],order=1,cval=np.nan).reshape(x.shape)
    if np.isfinite(img).any():img-=np.nanmedian(img)
    def measure(i,j):
        r=np.hypot(x-i,y-j)
        core=img[r<=.20001];ann=img[(r>.4)&(r<.65)]
        if np.mean(np.isfinite(core))<.85 or np.mean(np.isfinite(ann))<.75:return np.nan
        return np.nanmean(core)-np.nanmedian(ann)
    positions=[(0,0)]+[(i*.45,j*.45) for i in range(-3,4) for j in range(-3,4) if i*i+j*j>=4]
    return np.array([measure(*p) for p in positions]),img
def main():
    pieces=defaultdict(list);details=[]
    for i,t in enumerate(read('images.csv')):
        if t['calib_level']=='3' and 'REBELS' not in t['targets']:continue
        if not Path(f'cut{i:02d}.npz').exists():print('missing',i);continue
        with np.load(f'cut{i:02d}.npz') as d:
            assert str(d['uri'])==t['dataURL']
            date=Time(float(t['t_min']),format='mjd').iso[:10]
            for j,k in enumerate(t['targets'].split('|')):
                a,img=extract(d[f'z{j}'],d[f'xy{j}'],d[f'mat{j}'])
                s,n,m=score(a)
                details.append(dict(i=i,target=k,band=t['filters'],date=date,contrast=s,above=n,controls=m,sha=str(d['sha'])))
                if s!="":pieces[k,t['filters']].append((date,a,img))
    save('individual.csv',details)
    out=[];stacks={}
    for (k,band),seq in sorted(pieces.items()):
        for date in sorted(set(t[0] for t in seq))+['all']:
            sub=[t for t in seq if date=='all' or t[0]==date]
            a=np.nanmedian(np.stack([t[1] for t in sub]),axis=0)
            s,n,m=score(a)
            out.append(dict(target=k,band=band,date=date,count=len(sub),contrast=s,above=n,controls=m))
            if date=='all':
                arr=np.ma.masked_invalid(np.stack([t[2] for t in sub]))
                v=np.ma.median(arr,axis=0).filled(np.nan)
                v[arr.count(axis=0)<=len(sub)//2]=np.nan
                stacks[k,band]=v
    save('measurements.csv',out)
    return stacks
if __name__=='__main__':main()
