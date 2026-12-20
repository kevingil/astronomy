from locate import *
if __name__=='__main__':
    cubes.blocks+=read('bid.csv')
    with ThreadPoolExecutor(2) as p:save('bid-preview.csv',list(p.map(fetch,range(8,11))))
    save('bid-peaks.csv',[t for j in range(8,11) for t in centers(j)])
