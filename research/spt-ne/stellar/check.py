import hashlib,csv
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
for line in (root/'freeze.sha256').read_text().splitlines():
    h,n=line.split('  ',1)
    assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
assert len(read('positions'))==110
assert len([r for r in read('coverage') if r['role']=='peak' and min(float(r['block'+str(k)]) for k in range(4))>.9])==91
rows=read('results')
assert len(rows)==len(read('trials'))==40 and all(a.items()<=b.items() for a,b in zip(read('trials'),rows))
assert Counter((t['role'],t['sign']) for t in rows if t['repeat']=='1')=={('peak','1'):1,('peak','-1'):5,('control','1'):11,('control','-1'):7}
assert next(t for t in rows if t['role']=='peak' and t['repeat']==t['sign']=='1')['id']=='83'
m=read('local')
assert len(m)==24
for j in range(4):
    t={r['method']:r for r in m if r['j']==str(j)}
    assert float(t['Original']['Hd'])>0>float(t['Reflected']['Hd'])
    assert float(t['Reflected']['continuum'])<0 and float(t['Neighbor']['Hd'])<0
print('SPT stellar pilot verified. Peak 83 fails local attribution.')
