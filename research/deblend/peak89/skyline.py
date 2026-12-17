from gemini import *
from scipy.ndimage import median_filter,gaussian_filter1d
from scipy.signal import find_peaks
def raw(name):
    r=requests.get(root+'file/'+name+'.fits',timeout=65)
    r.raise_for_status()
    meta=next(t for t in read('archive-gemini.csv') if t['name']==name+'.fits')
    assert hashlib.md5(r.content).hexdigest()==meta['data_md5']
    hd=fits.open(io.BytesIO(r.content))
    return hd[2].data.astype(float),hd[2].header
def peaks(name):
    d,h=raw(name)
    out=[]
    for i in range(15,len(d)-15,6):
        f=np.median(d[i-5:i+6,:1024],axis=0)
        a=gaussian_filter1d(f-median_filter(f,39),1.6)
        pk=find_peaks(a,distance=10)[0]
        pk=pk[(pk>20)&(pk<1000)]
        p=pk[np.argsort(-a[pk])[:3]]
        out.append(dict(name=name,y=i,x=p[0],height=a[p[0]],x2=p[1],h2=a[p[1]],x3=p[2],h3=a[p[2]],level=np.median(f)))
    return out
if __name__=='__main__':
    names=['S20130828S0139','S20131107S0102','S20130828S0142','S20131107S0107']
    with ThreadPoolExecutor(2) as pool:save('sky.csv',[t for rows in pool.map(peaks,names) for t in rows])
