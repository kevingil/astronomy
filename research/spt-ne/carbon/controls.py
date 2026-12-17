from gas import *
from scipy.ndimage import map_coordinates
def solve(lam,v,spec):
    mid=np.mean(lam)
    use=abs(v-mid)<=18
    vel=v[use]
    A=np.column_stack([np.ones(len(vel)),vel-mid]+[np.exp(-.5*((vel-l)/1.2)**2) for l in lam])
    return np.linalg.pinv(A)[2:]@spec[use]
def load(j,ls):
    b=min(uv.bands,key=lambda k:abs(k+112.5-np.mean(ls)))
    v,a,xy=uv.grid.load(j,b)
    center=xy+[2*(x0-70)+.25,2*(y0-70)-1.35]
    spatial_center=center
    def cut(a,dx,dy):
        cx,cy=center+[dx/.2,dy/.2]
        ix,iy=int(round(cx)),int(round(cy))
        y,x=np.mgrid[iy-9:iy+10,ix-9:ix+10]
        return extract(None,a[:,iy-9:iy+10,ix-9:ix+10],.2*(x-cx),.2*(y-cy),0,0)
    f=[cut(a,0,0)]
    wave=[v]
    for k in [b-225,b+225]:
        u,g,xy=uv.grid.load(j,k)
        center=xy+[2*(x0-70)+.25,2*(y0-70)-1.35]
        ok=(u<v[0]-.5)|(u>v[-1]+.5)
        f.append(cut(g,0,0)[ok])
        wave.append(u[ok])
    w=np.concatenate(wave)
    ix=np.argsort(w)
    w=w[ix]
    f=np.concatenate(f)[ix]
    raw=[]
    for step in [0]+[k for k in range(-104,105) if abs(k)>16]:
        l=ls+step*1.25
        if max(l)+18>=5778 and min(l)-18<=5990:continue
        flux=solve(l,w,f)
        raw.append(dict(block=j,kind='wave',step=step,x=0,y=0,blue=flux[0],red=flux[-1],total=sum(flux)))
    center=spatial_center
    sel=abs(v-np.mean(ls))<=18
    g=a[sel]
    for x,y in [(0,0)]+[(x,y) for x in range(-10,11) for y in range(-10,11) if np.hypot(x,y)*1.2>=2]:
        flux=solve(ls,v[sel],cut(g,x*1.2,y*1.2))
        raw.append(dict(block=j,kind='sky',step=0,x=x,y=y,blue=flux[0],red=flux[-1],total=sum(flux)))
    return raw
x0,y0=int(q['x']),int(q['y'])
if __name__=='__main__':
    raw=[]
    out=[]
    for label,names in [('CIV',['CIV1548','CIV1551']),('OIII',['OIII1666']),('CIII',['CIII1907','CIII1909'])]:
        lams=air(np.array([lines[n] for n in names])*(1+z0))
        for j in range(4):
            raw.extend(dict(line=label,**r) for r in load(j,lams))
        for kind in ['wave','sky']:
            a=np.array([[r['total'] for r in raw if r['line']==label and r['kind']==kind and r['block']==j] for j in range(4)])
            for stage,g in [('early',a[:2]),('late',a[2:]),('all',a)]:
                d=np.median(g,axis=0)
                bg=d[1:][np.isfinite(d[1:])]
                score=(d[0]-np.median(bg))/mad(bg,scale='normal')
                out.append(dict(line=label,kind=kind,stage=stage,signal=d[0],contrast=score,higher=np.sum(bg>=d[0]),controls=len(bg)))
        print(label,flush=True)
    save('controls.csv',out)
    save('control-scores.csv',raw)
