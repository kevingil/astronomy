from papers import *
keys=['2503.15330','2503.15324','2611.15877','2603.28580']
def lookup():
    with ThreadPoolExecutor(2) as p:save('lens-papers.csv',list(p.map(pull,keys)))
if __name__=='__main__':lookup()
