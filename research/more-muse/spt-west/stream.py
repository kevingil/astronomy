from gather import *
import tempfile,runpy
def run(stage):
    group=early if stage=='early' else late
    worker=runpy.run_path('../lrd2/stream.py')
    rows=[]
    for k in [7050,6300,4800,5550,7800,8550]:
        for j in group:
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                cubes.folder=Path(tmp)
                worker['align'].dest=cubes.folder
                rows.append(worker['process']((j,k)))
    save(stage+'-offsets.csv',[read(dest/f'offset-{j}.csv')[0] for j in group])
    save(('discover' if stage=='early' else 'validate')+'.csv',rows)
if __name__=='__main__':
    assert sys.argv[1] in ['early','late']
    run(sys.argv[1])
