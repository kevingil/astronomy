"""Two local light maxima, with free intrinsic apparent widths and gradients."""
import direct
from direct import *
from scipy.optimize import least_squares
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
from astropy.table import Table
def fit_pair(x,y,d):
    def component(p):
        x0,y0,sx,sy,rho,amp=p
        a,b=(x-x0)/sx,(y-y0)/sy
        return amp*np.exp(-.5*(a*a+b*b-2*rho*a*b)/(1-rho*rho))
    def model(p):return component(p[:6])+component(p[6:12])+p[12]+p[13]*x+p[14]*y
    guesses=[];lo=[];hi=[]
    for u,v in [(0,0),(.093,-.45)]:
        guesses.extend([u,v,.07,.07,0,max(1,np.max(d[np.hypot(x-u,y-v)<.13]))])
        lo.extend([u-.13,v-.13,.013,.013,-.88,0])
        hi.extend([u+.13,v+.13,.23,.23,.88,np.inf])
    fit=least_squares(lambda p:model(p)-d,guesses+[0,0,0],bounds=(lo+[-np.inf]*3,hi+[np.inf]*3),loss='soft_l1',f_scale=2)
    return fit.x
def stamps(t,margin=30):
    name=t['obs_id']+'_i2d.fits'
    rec=next(r for r in table('stamp.csv')+table('second-stamp.csv') if r['name']==name and r['trial']=='3')
    data=cache/(name+'-'+rec['start']+'-'+rec['n'])
    assert hashlib.sha256(data.read_bytes()).hexdigest()==rec['sha']
    hdr=cache/(name+'-0-172800')
    with hdr.open('rb') as f:
        fits.Header.fromfile(f)
        h=fits.Header.fromfile(f)
        first=(int(rec['start'])-f.tell())//(4*h['NAXIS1'])
    w=WCS(h).celestial
    d=np.fromfile(data,dtype='>f4').reshape(-1,h['NAXIS1'])
    u0,v0=w.all_world2pix(ra,dec,0)
    yy,xx=np.indices(d[:,int(u0)-margin:int(u0)+margin+1].shape)
    xx+=int(u0)-margin
    a,b=w.all_pix2world(xx,yy+first,0)
    x,y=(ra-a)*3598,(b-dec)*3600
    m=d[yy,xx].astype(float)
    bg=m[(np.hypot(x,y)>.9)&(np.hypot(x,y)<1.85)&(abs(xx-int(u0))<=30)]
    m=(m-np.nanmedian(bg))/mad(bg,scale='normal',nan_policy='omit')
    mask=(abs(x)<.4)&(y>-.8)&(y<.34)&np.isfinite(m)
    return x,y,m,fit_pair(x[mask],y[mask],m[mask])
def compare():
    rows=table('follow.csv')
    cat=table('catalog.csv')+table('second-cat.csv')
    def coord(rr):return SkyCoord([float(t['ra']) for t in rr],[float(t['dec']) for t in rr],unit='deg')
    i,d,_=coord(rows).match_to_catalog_sky(coord(cat))
    for q,k,v in zip(rows,i,d):q.update(sep=v.arcsec,nearest=cat[k]['name'],label=cat[k]['id'])
    store('matches.csv',rows)
    dist=coord(rows)[0].separation(coord(rows)[3]).arcsec
    z=np.mean([float(rows[k]['z']) for k in [0,3]])
    store('scale.csv',[dict(grid_z=z,luminosity_Gpc=Planck18.luminosity_distance(z).value/1000,comoving_Gpc=Planck18.comoving_distance(z).value/1000,
        lookback_Gyr=Planck18.lookback_time(z).value,sep_arcsec=dist,projected_kpc=dist*Planck18.kpc_proper_per_arcmin(z).value/60,one_pixel_dz=.00098/.500824)])
if __name__=='__main__':
    compare()
    q=table('trials.csv')[3]
    ra,dec=float(q['ra']),float(q['dec'])
    out=[]
    fig,axes=plt.subplots(2,4,figsize=(10,6))
    for axs,program in zip(axes,['6036','6480']):
        jobs=sorted([t for t in table('pair.csv') if t['instrument_name']=='NIRCAM/IMAGE' and t['proposal_id']==program],key=lambda t:t['filters'])
        for ax,t in zip(axs,jobs):
            x,y,m,p=stamps(t)
            ax.pcolormesh(x,y,np.arcsinh(gaussian_filter(np.nan_to_num(m),.63)),cmap='gray',vmin=-1.3,vmax=3.5,shading='auto')
            ax.set(xlim=(-.62,.62),ylim=(-.85,.39),aspect='equal',title=program+'   '+t['filters'])
            for i,label,color in [(0,'north','orange'),(6,'south','cyan')]:
                u,v,sx,sy,rho,amp=p[i:i+6]
                widths=2.355*np.sqrt(np.linalg.eigvalsh([[sx*sx,sx*sy*rho],[sx*sy*rho,sy*sy]]))
                out.append(dict(program=program,filter=t['filters'],peak=label,west=u,north=v,major=widths[1],minor=widths[0],height=amp))
                if amp>2:ax.add_patch(plt.Circle((u,v),.12,color=color,fill=False,lw=.8))
    fig.supxlabel('West of trial 3 (arcsec)')
    fig.supylabel('North (arcsec)')
    fig.tight_layout()
    fig.savefig('shape.png',dpi=110)
    store('shape.csv',out)
