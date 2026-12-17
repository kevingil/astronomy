"""Check the oxygen displacement against other lines and aperture angles."""
from velocity import *
if __name__=='__main__':
    rows=[]
    for phase in ['early','late']:
        p,h,a,w,v=load(4,phase)
        g=next(r for r in read('gas.csv') if r['phase']==phase)
        t=next(r for r in read('native.csv') if r['idx']=='4' and r['phase']==phase and r['line']=='OIII')
        y,x=np.indices(a.shape[1:])
        x=(x-int(t['star_x']))*.1
        y=(y-int(t['star_y']))*.1
        l=rest[0]*(1+float(t['z']))
        cont=np.nanmedian(a[(abs(v/l-1)>.019)&(abs(v/l-1)<.045)],axis=0)
        psf,u0,v0,h0=fit(cont,x,y,0,0,.38,.105)
        x-=u0+float(g['west'])
        y-=v0+float(g['north'])
        for name,l0 in zip(['OIII','weak','Hb','Ha'],rest):
            vel=(v/(l0*(1+float(t['z'])))-1)*299792.458
            vec=response(a,vel,x,y)
            r=dict(phase=phase,line=name,aperture=h['PA_APER'],west='',north='',length='',pa='',relative='')
            if vec is not None:
                pa=np.rad2deg(np.arctan2(-vec[0],vec[1]))%360
                r.update(west=vec[0],north=vec[1],length=np.linalg.norm(vec),pa=pa,relative=(pa-h['PA_APER'])%360)
            rows.append(r)
    save('crosslines.csv',rows)
