"""Check the frozen perimeter screen, foreground identification and archive follow-up."""
import csv,hashlib
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent
def rows(n,**kwargs):
    with (root/(n+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kwargs.items())]
def audit():
    for record in (root/'freeze.sha256').read_text().splitlines():
        sha,path=record.split('  ')
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==sha
    for k,q in [('early','discover'),('later','validate')]:
        assert len(rows(k))==40
        assert {(t['j'],t['start'],t['science']) for t in rows(k)}=={(t['j'],t['start'],t['science']) for t in rows('../'+q)}
    sites=rows('sites',edge=1)
    assert len(sites)==2234 and all(max(abs(float(t[c])) for c in ['west','north'])>28 for t in sites)
    assert len(rows('results'))==len(rows('trials'))==23
    assert len(rows('results',repeat=1,sign=-1))==8
    assert [t['id'] for t in rows('results',repeat=1,sign=1)]==['0','2','5','6','11','15','17']
    assert len(rows('units',calibration='AWAV',provenance='True'))==4
    for j in range(4):
        for ap in [.6,1.2]:
            data={r['line']:r for r in rows('native',j=j,ap=ap)}
            for line in ['OII','Hb','weak','OIII','Ha']:
                assert .32041<float(data[line]['z'])<.32053
            assert sum(float(r['nJy']) for r in data.values())<175
            if ap==.6:assert 3.01<float(data['OIII']['flux'])/float(data['weak']['flux'])<3.38
    assert len(rows('positions'))==15
    assert all(float(t['fg_distance'])<.09 and float(t['bg_distance'])>.80 for t in rows('positions'))
    assert len(rows('size'))==42
    assert all(float(t['major'])>float(t['minor'])>float(t['upper']) and float(t['nJy'])>1090 for t in rows('size'))
    for stage in ['first','later']:
        for width in [.32,.42,.5]:
            assert .3206<=float(rows('absorption',id=242,template=24,stage=stage,width=width)[0]['z'])<=.3208
            for template in [23,24]:
                assert float(rows('absorption',id=236,template=template,stage=stage,width=width)[0]['z'])==.424
    assert .47<float(rows('catalog-distances')[0]['foreground'])<.48
    assert 6.87<float(rows('ned0.5')[0]['sep'])<6.88
    assert rows('sky',area=2,key='SIMBAD')[0]['z']=='0.740524'
    assert len(rows('articles',status=200))>=20 and (root/'foreground.pdf').read_bytes().startswith(b'%PDF')
    assert len(rows('catalogs',status=200))==8
    q='../../deblend/peak89/'
    assert len(rows(q+'archive-gemini',observation_class='science'))==4
    assert min(float(t['clearance']) for t in rows(q+'clearance',mask='GS2012BQ059-15'))>10
    assert len(rows(q+'slit-fit'))==19 and max(abs(float(t['residual'])) for t in rows(q+'slit-fit'))<1.2
    assert all(-59<float(t['estimated_west'])<-57 for t in rows(q+'row-test') if abs(float(t['row'])-2532)<30)
    print('Perimeter checks passed. 2234 outer centers, 23 trials, seven positive and eight negative repeats. Two redshifts at trial 0.')
if __name__=='__main__':audit()
