from geometry import *
ref=wcs(records[0])
if __name__=='__main__':
    rows=[]
    y,x=np.mgrid[64:1985:32,64:1985:32]
    ra,dec=ref.all_pix2world(x,y,0)
    for wave in [4.04,4.12,4.20,4.28]:
        masks={}
        for group,ids in groups.items():
            ok=np.ones_like(x,dtype=bool)
            angles=[]
            for r in select(ids):
                w=wcs(r)
                a,b=w.all_world2pix(ra,dec,0)
                angles.append(np.rad2deg(np.arctan2(*w.pixel_scale_matrix[:,1])))
                for ratio in [1,4960.295/5008.24,4862.68/5008.24]:
                    dx,dy=displacement(a,b,wave*ratio,r['grism'][-1])
                    ok&=(a+dx>36)&(a+dx<2012)&(b+dy>36)&(b+dy<2012)
            masks[group]=ok
            rows.append(dict(wave=wave,group=group,n=len(angles),pa=np.median(angles),fraction=ok.mean()))
        rows.append(dict(wave=wave,group='joint',n=24,pa='',fraction=np.logical_and.reduce(list(masks.values())).mean()))
    store('overlap.csv',rows)
