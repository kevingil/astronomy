"""Audit both UV searches and test associations with earlier optical line systems."""
import csv,hashlib,math
from pathlib import Path
from collections import Counter
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
root=Path(__file__).resolve().parent
def audit(path,write=False):
    for line in (path/'freeze.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((path/n).read_bytes()).hexdigest()==h
    trials=read(path/'uv.csv')
    tests=read(path/'results.csv') if trials else []
    for name,old in [('early','discover'),('late','validate')]:
        if name=='late' and not tests:continue
        records=read(path/(name+'.csv'))
        assert len(records)==40
        assert {t['science'] for t in records}=={t['science'] for t in read(path.parent/(old+'.csv'))}
    assert len(tests)==len(trials)
    optical=[q for q in read(path.parent/'validation.csv') if q['sign']=='1' and q['repeated']=='1']
    lines={'OII':3727.42,'Hb':4861.33,'weak':4958.91,'OIII':5006.84,'Ha':6562.8,'NII':6583.45}
    rows=[]
    for q,t in zip(trials,tests):
        assert q.items()<=t.items()
        u,v=sorted([float(t['late1']),float(t['late2'])])
        assert int(float(t['late_alpha'])>=4 and min(float(t[k]) for k in ['block2','block3'])>0 and u>=1.5 and v>=2.5)==int(t['repeat'])
        nearby=[]
        for z in optical:
            d=.4*math.hypot(float(z['i'])-float(t['i']),float(z['j'])-float(t['j']))
            if d>1.2:continue
            for name,l in lines.items():
                nearby.append((abs(float(t['wave'])-l*(1+float(z['z']))),name,z['id'],d,z['z']))
        dl,line,oid,dist,red=min(nearby) if nearby else ('','','','','')
        rows.append(dict(id=q['id'],sign=q['sign'],wave=q['wave'],sep=q['sep'],radius=t['radius'],repeat=t['repeat'],alpha=t['late_alpha'],optical=oid,z_low=red,distance=dist,line=line,delta_air=dl))
    print(path.parent.name,Counter((t['sign'],t['repeat']) for t in rows))
    if rows and write:
        with (path/'associations.csv').open('w') as f:
            w=csv.DictWriter(f,rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)
    if rows:
        archived=read(path/'associations.csv')
        assert archived==[{k:str(v) for k,v in t.items()} for t in rows]
if __name__=='__main__':
    import sys
    for p in [root,root.parents[1]/'spt-core/uv']:audit(p,'--write' in sys.argv)
