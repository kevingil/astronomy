from q318 import *
def measure():
    rows=[]
    for k in ['VIS','Q1','Y','J','H']:
        m,h=fits.getdata(cache/(k+'.fits'),header=True)
        w=WCS(h).celestial
        assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.1,.1]),atol=.0001)
        x,y=w.all_world2pix(ras,decs,0)
        i,j=np.rint([x,y]).astype(int)
        Y,X=np.mgrid[-14:15,-14:15]
        c,r=np.mgrid[-12:13,-12:13]
        ok=(np.hypot(c,r)<12)&(np.hypot(c,r)>2)
        U,V=c[ok]*10,r[ok]*10
        sk=m[j+Y+V[:,None,None],i+X+U[:,None,None]].astype(float)
        sig=.1 if k in ('Q1','VIS') else .23
        for s in [sig,np.hypot(sig,.17)]:
            for degree in [1,2]:
                def weights(a,b):
                    A=(X-a)*.1;B=(Y-b)*.1
                    mask=np.hypot(A,B)<(1.2 if s>.21 else .9)
                    G=np.exp(-.5*(A*A+B*B)/s**2)
                    T=np.stack([G,A*0+1,A,B,A*A,A*B,B*B])[:4 if degree==1 else 7,mask]
                    W=np.zeros_like(G);W[mask]=np.linalg.pinv(T.T)[0]*2*np.pi*(s/.1)**2
                    return W
                S=weights(x-i,y-j)
                f=sk.reshape(len(sk),-1)@S.ravel()
                good=np.isfinite(f)
                med=np.median(f[good]);scale=mad(f[good],scale='normal')
                for name,a,b in [('318',0.,0.)]+[(t['id'],t['west'],t['north']) for t in sky()]:
                    u=x+a*10;v=y+b*10;ii,jj=np.rint([u,v]).astype(int)
                    W=weights(u-ii,v-jj)
                    flux=(m[jj+Y,ii+X]*W).sum()
                    rows.append(dict(band=k,id=name,s=round(s,3),degree=degree,nJy=round(flux*10**((31.4-h['MAGZERO'])/2.5),3),score=round((flux-med)/scale,2),above=sum(f>=flux),n=sum(good)))
    return rows
if __name__=='__main__':
    q=measure();save('q318-light.csv',q)
    for k in ['VIS','Q1','Y','J','H']:
        print(k,[[t['id'],float(t['score']),float(t['nJy'])] for t in q if t['band']==k and t['id'] in ['318','3643']])
