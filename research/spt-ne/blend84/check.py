from pathlib import Path
import csv
folder=Path(__file__).resolve().parent
def read(name):
    with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
data=read('data')
assert len({(r['kind'],r['band']) for r in data})==12
assert all(len(r['sha'])==len(r['sub'])==64 for r in data)
rows=[r for r in read('scene') if r['band']=='r']
assert len(rows)==18 and min(float(t['difference']) for t in rows)>7.5
assert all(float(t['both_E'])<0 for t in rows)
v=read('second')
assert len(v)==18 and all(-2.4<float(t['flux_njy'])<0 for t in v)
faint=[t for t in read('registration') if float(t['snr'])<10 and float(t['blend'])>=.5]
assert len(faint)==39 and sum(float(t['sep'])>.35 for t in faint)==12
print('SPT northeast 84, crowding and two-source checks verified')
