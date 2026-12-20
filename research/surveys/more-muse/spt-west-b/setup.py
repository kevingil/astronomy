from prepare import *
sys.path.insert(0,"../spt-west")
from imaging import fetch
from tractor import get
def direct():
    x,y=gs.a,gs.b
    url=make('https://www.legacysurvey.org/viewer/fits-cutout',ra=x,dec=y,size=240,pixscale=.2,layer='ls-dr11',bands='griz')
    save('imaging.csv',[fetch(('ls-dr11.fits',url))])
    m,cat=get('0917m447')
    save('tractor.csv',[m])
    save('catalog.csv',[t for t in cat if t['primary']])
def space():
    req=dict(service='Mast.Caom.Cone',params=dict(ra=gs.a,dec=gs.b,radius=.001),format='json',pagesize=1000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    save('archive.csv',[fetch(('mastcone.json',url))])
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:list(p.map(lambda f:f(),[direct,space]))
