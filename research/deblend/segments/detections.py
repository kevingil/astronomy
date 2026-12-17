from datalab import *
def run():
    out=[]
    for name,x,y in [('pair',62.80317584,-48.31678627),('plume',62.814962,-48.313324)]:
        q=f'SELECT ra,dec,objectid,measid,mjd,filter,exposure,ccdnum,fwhm,flags,mag_auto,magerr_auto,raerr,decerr FROM nsc_dr2.meas WHERE q3c_radial_query(ra,dec,{x},{y},0.00125)'
        m,r=sql(name,q)
        if r:save('nsc-'+name+'.csv',r)
        out.append(m)
        save('nsc-query.csv',out)
if __name__=='__main__':run()
