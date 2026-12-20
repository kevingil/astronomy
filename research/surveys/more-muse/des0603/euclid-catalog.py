from field2 import *
rows=[]
for t in read(dest/'opt2-carouselwide_survey'):
    ra,dec=float(t['ra']),float(t['dec'])
    x,y=(a-ra)*c*3600,(dec-b)*3600
    rows.append(dict(id=t['object_id'],seg=t['segmentation_map_id'],ra=ra,dec=dec,west=x,north=y,distance=np.hypot(x,y)))
save('euclid-objects.csv',sorted(rows,key=lambda t:t['distance']))
save('euclid-spectra.csv',read(dest/'opt2-paths'))
save('euclid-z.csv',read(dest/'opt2-redshifts'))
