from gemini import *
def info(path):
    r=requests.get(root+path,timeout=45)
    print(path,r.status_code,flush=True)
    data=dict(path=path,status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),n='')
    if r.ok:
        a=r.json()
        data['n']=len(a)
        if a:
            out=[{k:o[k] for k in ['name','program_id','object','instrument','ra','dec','observation_type','focal_plane_mask']} for o in a]
            save('list-'+path.split('/')[1]+'.csv',out)
            print([o['name'] for o in a if '0411' in o['object']],flush=True)
    return data
def tasks():
    yield 'jsonsummary/GS-2012B-Q-29/MASK'
    yield 'jsonsummary/GS-2012B-Q-59/MASK'
    yield 'jsonsummary/object=SPT-CLJ0411-4819/MASK'
    yield 'jsonsummary/GS2012BQ059-16'
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('mask-index.csv',list(pool.map(info,tasks())))
