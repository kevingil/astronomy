from retrieve_vis import *
def summarize():
    fits=read('shapes.csv')
    out=[]
    for v in read('vis.csv'):
        if v['tile_index']=='101284308':continue
        k=v['mosaic_product_oid']
        exp=[t for t in fits if t['oid']==k and t['kind']=='exp']
        pt={t['psf']:t for t in fits if t['oid']==k and t['kind']=='point'}
        assert len(exp)==len(pt)==11
        obs=v['observation_id_list'].split()
        label=next(t for t in read('../labels.csv') if t['observations'].split(',')==obs)
        row=dict(oid=k,reduction=label['reduction'],obs=' '.join(obs),segment=label['catalog'])
        z=[float(t['sse'])/float(pt[t['psf']]['sse']) for t in exp]
        row['worst_ratio']=max(z)
        row['max_shift']=max(np.hypot(float(t['fgdx']),float(t['fgdy'])) for t in exp)
        row['min_fg']=min(float(t['fg']) for t in exp)
        row['bound']=sum(int(t['active'])!=0 for t in exp+list(pt.values()))
        row['failed']=sum(t['ok']!='True' for t in exp+list(pt.values()))
        for c in ['major_re','minor_re','pa']:
            a=[float(t[c]) for t in exp]
            row[c]=np.median(a);row[c+'_lo']=min(a);row[c+'_hi']=max(a)
        out.append(row)
        print(k,*(round(row[c],4) for c in ['worst_ratio','max_shift','major_re','minor_re','pa','bound','failed']))
    save('axes.csv',out)
if __name__=='__main__':summarize()
