from coverage import *
def selection():
    rows=read('coverage.csv')
    out=[]
    for t in read('cones.csv'):
        if not int(t['n']) or t['ra'].startswith('58.566'):continue
        z=requests.get(t['url'],timeout=65).json()
        assert z['status']=='COMPLETE' and len(z['data'])==int(t['n'])
        for x in z['data']:
            if x['dataRights']!='PUBLIC' or x['filters'] in ('DARK',None):continue
            matches=[p['target'] for p in rows if p['cone_ra']==t['ra'] and inside(float(p['ra']),float(p['dec']),x['s_region'])]
            if matches:out.append(dict(targets='|'.join(matches),**{k:x[k] for k in ['proposal_id','filters','calib_level','t_min','t_obs_release','dataURL']}))
    save('images.csv',out)
    from collections import Counter
    print(Counter((x['targets'],x['filters'],x['calib_level']) for x in out))
def product(t):
    return 'https://mast.stsci.edu/api/v0.1/Download/file?'+urllib.parse.urlencode(dict(uri=t['dataURL']))
if __name__=='__main__':selection()
