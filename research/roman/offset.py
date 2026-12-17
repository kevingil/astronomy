from measure import *
from scipy.ndimage import gaussian_filter

def compare():
    # Exploratory location selected from the combined F062 image, near the line.
    k='E0525–5274 (B)'
    y,x=np.mgrid[-40:41,-40:41]*.05
    chips=[]
    for i,t in enumerate(read('images.csv')):
        if k not in t['targets'] or t['calib_level']!='2':continue
        j=t['targets'].split('|').index(k)
        with np.load(f'cut{i:02d}.npz') as d:
            _,im=extract(d[f'z{j}'],d[f'xy{j}'],d[f'mat{j}'])
            img=gaussian_filter(np.nan_to_num(im-np.nanmedian(im)),1.45)
            chips.append((i,t['filters'],Time(float(t['t_min']),format='mjd').iso[:10],img))
    mask=np.hypot(x,y)<=.4
    def peak(z):return np.unravel_index(np.argmax(np.where(mask,z,-np.inf)),z.shape)
    r=peak(np.median([im for _,f,_,im in chips if f=='F062'],axis=0))
    print('F062',-x[r],y[r])
    rows=[]
    for f in ('F062','F158'):
        for day in ('2026-10-24','2026-11-12','both'):
            sub=[im for _,b,d,im in chips if f==b and (d==day or day=='both')]
            v=np.mean(sub,axis=0)
            p=peak(v)
            sky=v[(np.hypot(x,y)>.6)&(np.hypot(x,y)<1.8)]
            m=np.median(sky);s=1.4826*np.median(np.abs(sky-m))
            rows.append(dict(filter=f,date=day,peak_east=round(-x[p],3),peak_north=round(y[p],3),contrast_at_F062=round((v[r]-m)/s,2),peak_contrast=round((v[p]-m)/s,2),per_image=' '.join(str(round(im[r]/(1.4826*np.median(abs(im))),2)) for im in sub)))
    save('offset.csv',rows)
if __name__=='__main__':compare()
