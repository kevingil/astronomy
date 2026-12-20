"""Offline check of UDS selection, visit and raw exposure independence."""
import hashlib,csv,os
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def read(s):
    with (root/s).open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    for s in (root/'freeze.sha256').read_text().splitlines():
        sha,name=s.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    blocks=read('muse.csv')
    assert len(blocks)==7 and read('../uds-muse.csv')==blocks
    frames=set()
    days=set()
    seconds=0
    for k,table in enumerate(['discover.csv','validate.csv']):
        idx=range(0,3) if k==0 else range(3,7)
        data=read(table)
        assert {int(t['j']) for t in data}==set(idx)
        old=days.copy()
        for j in idx:
            group=[r for r in data if int(r['j'])==j]
            t=blocks[j]
            seconds+=float(t['t_exptime'])
            assert sorted(int(r['start']) for r in group)==list(range(4800,9300,750))
            assert all(r['raw']==t['raw'] and r['block']==t['obs_id'] for r in group)
            raw=t['raw'].split()
            assert raw and not frames.intersection(raw)
            frames.update(raw)
            days.add(int(float(t['t_min'])))
            assert int(float(t['t_min'])) not in old
    print(len(frames),'independent exposures on',len(days),'dates',seconds,'s')
    tests=read('tests.csv')
    trials=read('trials.csv')
    assert len(tests)==len(trials)==17 and all(a.items()<=b.items() for a,b in zip(trials,tests))
    print(Counter((t['sign'],t['repeat']) for t in tests))
