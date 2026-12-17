from mosaic import *
previous=read('stacks.csv')
d=dict(np.load('optical.npz'))
for i,t in enumerate(previous):
    if not t['error']:continue
    q=next(x for x in read('visits.csv') if x['mosaic_product_oid']==t['oid'])
    row,images=loadimage(q)
    if not row['error']:previous[i]=row;d.update(images)
save('retry.csv',previous)
if len(d)>len(np.load('optical.npz').files):
    np.savez_compressed('optical.npz',**d)
