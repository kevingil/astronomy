"""Overlap discovery processing with downloads. Never evaluate a late spectrum before freezing."""
from line_search import *
def start():
    jobs=list(range(len(read('selected.csv'))))
    allrows={}
    deadline=time.time()+1000
    while jobs and time.time()<deadline:
        for i in jobs.copy():
            t=read('selected.csv')[i]
            if not (cache/(t['early']+'_s3d.fits.json')).exists():continue
            q=discovery(i)
            allrows[i]=q
            print(i,len(q),sum(r['keep'] for r in q),flush=True)
            jobs.remove(i)
        if (root/'early.csv').exists() and jobs:
            jobs=[i for i in jobs if not read('early.csv')[i]['error']]
        if jobs:time.sleep(2)
    while not (root/'early.csv').exists() and time.time()<deadline:time.sleep(2)
    assert not jobs and set(allrows)=={int(t['idx']) for t in read('early.csv') if not t['error']}
    peaks=[r for i in sorted(allrows) for r in allrows[i]]
    save('peaks.csv',peaks)
    save('trials.csv',[r for r in peaks if r['keep']])
    with (root/'freeze.sha256').open('x') as h:h.write(manifest())
if __name__=='__main__':start()
