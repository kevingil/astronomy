from gather import *
def est():
    out=[]
    for chip in ['UVIS1','UVIS2']:
        q=np.loadtxt('throughput-'+chip+'.csv',skiprows=1,delimiter=',')
        w,t=q.T
        photflam=float(read('independent.csv')[-1]['photflam'])
        for j in range(4):
            tab={int(r['k']):r for r in read('fits.csv') if int(r['j'])==j}
            spent=0
            for k in [7488,7417,7270,5575,6492,6135]:
                f=max(0,float(tab[k]['fixed_flux']))*1e-20
                rate=f*k*np.interp(k,w,t)/(np.trapezoid(w*t,w)*photflam)
                spent+=rate
            out.append(dict(j=j,chip=chip,rate=spent))
    save('budget.csv',out)
if __name__=='__main__':est()
