from photometry import *
def run():
    jobs=[('smcols',sm,"SELECT table_name,column_name FROM TAP_SCHEMA.columns WHERE table_name IN ('ext.vhs_dr6','ext.des_dr2','ext.spec_ozdes_dr2','ext.catwise2020','dr4.master')"),('esocols',eso,"SELECT table_name,column_name FROM TAP_SCHEMA.columns WHERE table_name LIKE '%AMUSED%'"),('spec',sm,'SELECT table_name FROM TAP_SCHEMA.tables'),('dlcols',noir,"SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE 'delve%' OR table_name LIKE 'nsc_dr3.%' OR table_name LIKE 'des_dr2.%'")]
    with ThreadPoolExecutor(4) as pool:
        meta=[]
        for m,rows in pool.map(query,jobs):
            meta.append(m)
            if rows: save(m['key']+'.csv',rows)
        save('column-meta.csv',meta)
if __name__=='__main__':run()
