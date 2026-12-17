"""Check for location bias by injecting one artificial source into adjacent channels."""
import numpy as np
from verify import HERE, REST, Z, grid, positions, residuals


def control_maps(values):
    images = []
    for i, rest in enumerate(REST):
        raw = values[values[:,0] == i, 1:]
        w, flux = raw[:,0] - rest*(1+Z), raw[:,1:]
        # Two sidebands at each feature. Subtract the opposite band to remove
        # continuum. Swapping signs is a sensitivity check, not another sample.
        left = (w < -9) & (w > -19)
        right = (w > 9) & (w < 19)
        images.append((flux[left].mean(axis=0)-flux[right].mean(axis=0))*4)
    return np.asarray(images)


if __name__ == '__main__':
    maps = np.loadtxt(HERE/'controls.csv',delimiter=',',skiprows=1)
    table = np.loadtxt(HERE/'measurements.csv',delimiter=',',skiprows=1)
    assert maps.shape == (20,289)
    hits = np.zeros((2,2),int)
    for row, delta in zip(table,maps):
        j = int(row[0])
        for index, pos in enumerate(positions()):
            radius = np.linalg.norm(grid(j)-pos,axis=1)
            # A Moffat profile with FWHM 0.8 arcsec and beta 2.5, distinct
            # from the Gaussian used for recovery. Match the map's peak height.
            source = row[2:291].max() * (1+(radius/.4)**2*(2**.4-1))**-2.5
            for noise in [delta,-delta]:
                ratio = residuals(j,source+noise)[0]
                hits[index,int(ratio>1)] += 1
    print('Rows are injected locations. Columns are preferred fits. Order 3648, 3647.')
    print(hits)
