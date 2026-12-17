from archive import *
import os
here=Path.cwd()
os.chdir(here.parent)
try:
    from companions import target,centerof,spatial
finally:
    os.chdir(here)
from deep import *
if __name__=='__main__':
    m,wave,f,v,w=get('O3')
    save('pilot.csv',[m])
