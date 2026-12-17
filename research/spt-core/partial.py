"""Exploratory screen while waiting for the high wavelength end of the cubes."""
import run
run.setup()
from search import stack,scan,tabulate,save,base
rows=tabulate(scan(stack(0,range(4800,8175,225))))
save(base/'partial.csv',rows)
