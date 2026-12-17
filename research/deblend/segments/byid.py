from datalab import *
def run():
    ids="('171821_236','171821_15985','171821_173','171821_172','171821_185')"
    out=[]
    for name,q in [('objects','SELECT id,ra,dec,ndet,ndetu,ndetg,ndetr,ndeti,ndetz,ndety,flags,parent FROM nsc_dr2.object WHERE id IN '+ids),('measurements','SELECT ra,dec,objectid,measid,mjd,filter,exposure,ccdnum,fwhm,flags,mag_auto,magerr_auto,raerr,decerr FROM nsc_dr2.meas WHERE objectid IN '+ids)]:
        m,r=sql(name,q)
        if r:save('nsc-'+name+'.csv',r)
        out.append(m)
        save('nsc-byid.csv',out)
if __name__=='__main__':run()
