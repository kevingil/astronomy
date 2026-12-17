"""Test whether the local VIS extension survives changes to the foreground fit."""
import sys
sys.path.insert(0,'../spt-ne')
from morph import fit_stamp, widths
from retrieve import read,save,cache,fits,WCS,np,Path
sys.path.insert(0,'../ab/catalog')
import act_vis
from scipy.stats import median_abs_deviation as mad
from astropy.coordinates import SkyCoord

if __name__=='__main__':
    act_vis.cache=cache
    products=[]
    for r in read('../ab/catalog/act-tiles.csv'):
        if r['key'] in ['ACT-VIS','ACT-Q1']:
            products.append(act_vis.cut((r['key'],r['url'])))
    save('tiles.csv',products)
    rows=[]
    for band in ('ACT-VIS','ACT-Q1'):
        m,h=fits.getdata(cache/(band+'.fits'),header=True)
        w=WCS(h)
        for trial,ra,dec in [(200,63.547706,-46.207190),(192,63.55375165,-46.20732676)]:
            x,y=w.all_world2pix(ra,dec,0)
            j,i=round(float(x)),round(float(y))
            for radius in [5,6,7,8,9,10]:
                for degree in (1,2):
                    p,g,b,err,a=fit_stamp(m,i,j,radius,degree)
                    xx,yy=w.all_pix2world(j+p[0],i+p[1],0)
                    sep=SkyCoord(ra,dec,unit='deg').separation(SkyCoord(xx,yy,unit='deg')).arcsec
                    rows.append(dict(trial=trial,band=band,radius=radius,degree=degree,sep=round(sep,3),
                                     major=round(widths(p)[0],3),minor=round(widths(p)[1],3),
                                     peak=round(p[2],6),resid=round(mad((a-b-g).ravel(),scale='normal'),6),
                                     bound=int(any(abs(p[:2])>1.99) or any(p[3:5]>3.99) or any(p[3:5]<.51) or abs(p[5])>.849)))
    save('widths.csv',rows)
