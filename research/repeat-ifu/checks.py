from prior import *
def other():
    for k,host in enumerate(['vizier.nao.ac.jp','vizier.hia.nrc.ca','vizier.iucaa.in','vizier.u-strasbg.fr']):
        yield 'vizier'+str(k),url('https://'+host+'/viz-bin/asu-tsv',**{'-c':'36.10993 -47.19147','-c.rs':3,'-out.max':80,'-out.add':'_r,_RAJ,_DEJ'})
    yield 'Gaia',url('https://gea.esac.esa.int/tap-server/tap/sync',REQUEST='doQuery',LANG='ADQL',QUERY="SELECT source_id,ra,dec FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',36.10993,-47.19147,0.0015))",FORMAT='csv')
    yield 'DES',url('https://datalab.noirlab.edu/tap/sync',REQUEST='doQuery',LANG='ADQL',QUERY='SELECT coadd_object_id,ra,dec FROM des_dr2.main WHERE ra BETWEEN 36.1085 AND 36.1115 AND dec BETWEEN -47.1925 AND -47.1905',FORMAT='csv')
    yield 'LS',url('https://datalab.noirlab.edu/tap/sync',REQUEST='doQuery',LANG='ADQL',QUERY='SELECT objid,ra,dec FROM ls_dr10.tractor WHERE ra BETWEEN 36.1085 AND 36.1115 AND dec BETWEEN -47.1925 AND -47.1905',FORMAT='csv')
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('checks.csv',list(p.map(get,other())))
