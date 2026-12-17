from pathlib import Path
import sys,subprocess,time
for stage in ['early','late']:
    if stage=='early' and Path('freeze.sha256').exists():continue
    end=time.time()+900
    while not Path(stage+'.csv').exists() and time.time()<end:time.sleep(4)
    assert Path(stage+'.csv').exists()
    subprocess.run([sys.executable,'scan.py',stage],check=True)
