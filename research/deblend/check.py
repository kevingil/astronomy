"""Offline review of the joint SPT fits and follow-up measurements."""
import csv,hashlib
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def audit():
    for row in (root/'freeze.sha256').read_text().splitlines():
        h,n=row.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    raw=set()
    for key,folder,counts in [('NE','spt-ne',(308,98,31,28,30,20,18)),('SW','spt-core',(279,77,6,3,1,0,3))]:
        for mode,original in [('early','discover'),('late','validate')]:
            files=read(key+'-'+mode)
            reference=read('../'+folder+'/'+original)
            assert len(files)==len(reference)==40
            assert {(r['j'],r['block'],r['start'],r['science'],r['raw']) for r in files}=={(r['j'],r['block'],r['start'],r['science'],r['raw']) for r in reference}
            for r in files:
                if r['start']=='4800':
                    frames=r['raw'].split()
                    assert not raw.intersection(frames)
                    raw.update(frames)
        p=[t for t in read(key+'-positions') if t['usable']=='1']
        nr=sum(min(float(t['sep']),float(t['d11']))>.65 for t in p)
        a,b=read(key+'-trials'),read(key+'-results')
        assert len(a)==len(b) and all(t.items()<=u.items() for t,u in zip(a,b))
        plus=[r for r in b if float(r['dist'])>.65 and r['sign']=='1']
        minus=[r for r in b if float(r['dist'])>.65 and r['sign']=='-1']
        ok=[r for r in plus if r['repeat']=='1']
        assert (len(p),nr,len(plus),len(ok),len(minus),sum(r['repeat']=='1' for r in minus),len({r['id'] for r in ok}))==counts
    assert len(raw)==16
    profiles=read('profiles')
    for group in ('first','later'):
        q=[float(r['velocity']) for r in profiles if r['group']==group and r['line']=='O2' and r['bin'] in ('3','5','7','9','11')]
        assert len(q)==5 and all(a>b for a,b in zip(q,q[1:])) and q[0]-q[-1]>170
    t=read('masked')
    use=[r for r in t if r['line'] in ('O2','Hb')]
    assert len(use)==16 and all(r['rank']=='1' and r['tested']=='24' for r in use)
    t=read('robust')
    for group in ('first','later'):
        for angle in ('10','15','20'):
            for ratio in ('0.7','1.1','1.5'):
                q=[float(r['velocity']) for r in t if (r['angle'],r['group'],r['ratio'])==(angle,group,ratio)]
                assert len(q)==6 and q[0]-q[4]>110
    t=read('widths')
    p=[float(r['width']) for r in t if r['bin']=='0']
    s=[float(r['width']) for r in t if r['bin'] in ('3','5')]
    assert len(p)==4 and len(s)==16 and max(p)<1<1.58<min(s)
    t=read('absorption')
    def stars(idx):
        return [float(r['z']) for r in t if r['id']==str(idx) and r['stage']!='both' and r['width']!='local']
    assert all(.4293<v<.4297 for v in stars(41)) and len(stars(41))==8
    assert max(stars(89))-min(stars(89))>.3
    assert len(read('annulus'))==144
    print('Joint SPT study verified. 16 exposures, 587 positions, 21 unique positive positions outside the comparison radius.')
if __name__=='__main__':audit()
