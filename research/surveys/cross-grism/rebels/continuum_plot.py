from continuum import *
if __name__=='__main__':
    shape.ra,shape.dec=ra,dec
    metrics=table('continuum.csv')
    fig,ax=plt.subplots(2,4,figsize=(12.2,6),layout='constrained',width_ratios=[1,1,1,1.38])
    for row,program in zip(ax,['6036','6480']):
        for a,band in zip(row,['F090W','F150W','F200W']):
            t=next(t for t in table('pair.csv') if t['proposal_id']==program and t['filters']==band)
            x,y,d,p=stamps(t,100)
            xx,yy=np.meshgrid(np.arange(-.55,.551,.006),np.arange(-.78,.321,.006))
            j,i=np.indices(x.shape)
            inv=np.linalg.lstsq(np.c_[x.ravel(),y.ravel(),np.ones(x.size)],np.c_[j.ravel(),i.ravel()],rcond=None)[0]
            v,u=np.einsum('ijk,il->ljk',np.array([xx,yy,np.ones_like(xx)]),inv)
            img=map_coordinates(gaussian_filter(np.nan_to_num(d),.65),[v,u],order=1)
            a.imshow(np.arcsinh(img),vmin=-1.2,vmax=2.8,origin='lower',cmap='gray',extent=(-.55,.55,-.78,.32))
            for u,v,col in [(0,0,'#ffb126'),(west,north,'#56e2ea')]:
                a.add_patch(plt.Circle((u,v),.06,fill=False,lw=1.25,color=col))
            a.set_xticks([]);a.set_yticks([])
            if band=='F090W':a.set_ylabel('Program '+program,fontsize=12)
            a.set_title(band)
        a=row[-1]
        for peak,c,off in [('north','#984910',-.09),('south','#006b7b',.09)]:
            z=[t for t in metrics if t['stat']=='inner' and t['peak']==peak and t['program']==program]
            a.errorbar(np.arange(3)+off,[float(t['flux']) for t in z],yerr=[float(t['scatter']) for t in z],fmt='o',color=c,capsize=3,label=peak.title())
        a.set_xticks(range(3),['F090W','F150W','F200W'])
        a.set_title('Aperture flux (nJy)')
        a.set_xlim(-.5,2.5);a.set_ylim(-9,16)
        a.axhline(0,color='#888888',lw=.7)
        a.grid(axis='y',alpha=.2)
        a.spines[['top','right']].set_visible(False)
        a.legend(frameon=False,ncols=2,loc='lower right')
    fig.savefig('continuum.png',dpi=110)
