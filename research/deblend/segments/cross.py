from products import *
from astropy.coordinates import SkyCoord
targets={'242':(62.80317584,-48.31678627),'236':(62.80337538,-48.31696603),'84':(62.804145,-48.317131),'89':(62.814962,-48.313324),'60':(62.81379542,-48.31682422),'80':(62.81379522,-48.3166020)}
def run():
    out=[]
    for name in ['survey1','survey2','survey3']:
        if not Path(name+'.csv').exists(): continue
        for r in read(name+'.csv'):
            if r['key']=='extra' or not r['n'] or int(r['n'])==0:continue
            cat=read('cone-'+r['key']+'.csv')
            assert len(cat)==int(r['n'])
            arr=np.array([list(t.values())[:2] for t in cat],float)
            c=SkyCoord(*arr.T,unit='deg')
            for label,(ra,dec) in targets.items():
                sep=c.separation(SkyCoord(ra,dec,unit='deg')).arcsec
                idx=np.argsort(sep)[:2]
                i=idx[0]
                out.append(dict(id=label,key=r['key'],count=len(cat),sep=sep[i],ra=arr[i,0],dec=arr[i,1],source=list(cat[i].values())[2],second=sep[idx[1]] if len(idx)>1 else '',within1=int(sum(sep<=1))))
            print(r['key'],len(cat),*(round(t['sep'],3) for t in out[-len(targets):]))
    save('nearest.csv',out)
if __name__=='__main__':run()
