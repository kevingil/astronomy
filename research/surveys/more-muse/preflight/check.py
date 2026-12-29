from pathlib import Path
import csv
def table(key):
    with (Path(__file__).resolve().parent/(key+'.csv')).open() as f:return list(csv.DictReader(f))
assert 'TILE102034444' in table('vis-check')[0]['science']
q=table('coverage')
assert len(q)==21 and all(not t['science'] and not t['error'] and t['sha'] for t in q)
ids=[]
for size,count,nights in [(.02542,22,5),(.2,10,2)]:
    selected=[t for t in table('ESO399-20-blocks') if abs(float(t['scale'])-size)<1e-6]
    assert len({int(float(t['t_min'])) for t in selected})==nights
    raw=[r for t in selected for r in t['raw'].split()]
    assert len(raw)==count
    ids+=raw
assert len(set(ids))==32
print('Field selection verified. Two sampling scales and 32 unique exposures for ESO 399-20.')
