from datalab import *
def go():
    out=[]
    for t in tables[:4]:
        k=t.split('.')[1]
        m,r=query((k,noir,'SELECT TOP 200 * FROM '+t+' WHERE ra BETWEEN 62.800 AND 62.818 AND dec BETWEEN -48.319 AND -48.311'))
        if r:
            names=list(r[0].keys())
            print(names[:16],len(names),flush=True)
            save('names-'+k+'.csv',[dict(name=c) for c in names])
            sel=['ra','dec']+[c for c in names if ('id' in c.lower() or c.lower() in ('name','z','z_phot','z_spec','mag_i','mag_r','mag_g','mag_z','zmean','dnnz','dnf_zmean_sof','dnf_zmode_sof')) and 'width' not in c.lower()]
            save('subset-'+k+'.csv',[{c:a[c] for c in sel} for a in r])
        out.append(m)
        save('gold.csv',out)
if __name__=='__main__':go()
