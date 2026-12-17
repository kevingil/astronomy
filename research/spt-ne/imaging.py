from retrieve import base, cache, save, read, sys, ThreadPoolExecutor

sys.path.insert(0, str(base/'../ab/catalog'))
from vis import cut

if __name__ == '__main__':
    pairs = [(r['key'], r['url']) for r in read(base/'../ab/catalog/tiles.csv')]
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda p: cut(p, sl=410, destination=cache), pairs))
    save(base/'imaging.csv', rows)
