from pathlib import Path
import sys,subprocess,time
for stage in ['early','late','visit']:
    if stage=='early' and Path('freeze.sha256').exists():continue
    manifest='independent' if stage=='visit' else stage
    end=time.time()+900
    while not Path(manifest+'.csv').exists() and time.time()<end:time.sleep(4)
    assert Path(manifest+'.csv').exists()
    subprocess.run([sys.executable,'scan.py',stage],check=True)
