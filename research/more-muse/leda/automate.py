"""Wait for complete cached stages. Never update a frozen discovery table."""
import time,subprocess,sys
from pathlib import Path
for step,manifest in [('early','discover.csv'),('late','validate.csv')]:
    if step=='early' and Path('freeze.sha256').exists():continue
    end=time.time()+800
    while not Path(manifest).exists() and time.time()<end:time.sleep(5)
    assert Path(manifest).exists()
    subprocess.run([sys.executable,'screen.py',step],check=True)
