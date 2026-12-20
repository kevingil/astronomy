"""Verify reach and missing-data accounting in the archive inventory."""
from collections import Counter
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    rows=read('rank.csv')
    source=read('groups.csv')
    queries=read('footprints.csv')
    names={t['target'] for t in source}
    assert len(names)==len(source)==len(queries)==88
    assert names=={t['target'] for t in queries}
    images=read('images.csv')
    assert all(t['dataRights']=='PUBLIC' for t in images)
    assert sum(int(t['total'] or 0) for t in queries)==len(images)
    assert all(t['error'] or t['status']=='200' for t in queries)
    assert all(float(t['min_seconds'])<=float(t['total'])/2+.1 for t in rows)
    assert len({t['target'] for t in rows})==len(rows)
    assert all(int(t['nights'])>=2 and int(t['ids'])>=int(t['nights']) for t in rows)
    print(len(read('eso.csv')),'ESO rows',len(names),'initial fields',len(rows),'ranked fields')
    print(sum(bool(t['error']) for t in queries),'unresolved initial requests')
    print(Counter('unknown' if t['error'] else 'both' if int(t['nircam']) and int(t['hst']) else 'webb' if int(t['nircam']) else 'hst' if int(t['hst']) else 'neither' for t in rows))
    print(len(images),'public image links including repeats')
