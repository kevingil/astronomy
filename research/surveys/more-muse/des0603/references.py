from carousel import *
from look import grab
if __name__=='__main__':
    jobs=[('bricks','https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/south/tractor/090/'),('brickdef','https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/survey-bricks.fits.gz')]
    with ThreadPoolExecutor(2) as p:
        save('brickquery.csv',list(p.map(grab,jobs)))
        save('lens-more.csv',list(p.map(get,['2602.16077','2610.37971'])))
