"""Known geometry and labeled masks for transport/registration acceptance."""
import numpy as np
import tifffile


def make_fixture(folder):
    rng = np.random.default_rng(821)
    points = []
    while len(points) < 65:
        point = rng.uniform(30, 260, 2)
        if not points or np.min(np.linalg.norm(np.asarray(points) - point, axis=1)) > 17:
            points.append(point)
    points = np.asarray(points)
    angle = np.deg2rad(27.)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    scale, offset = 1.3, np.array([220., 70.])
    flipped = points.copy()
    flipped[:, 1] = 319 - flipped[:, 1]
    target = scale * (flipped @ rotation.T) + offset
    def masks(pts, shape):
        result = np.zeros(shape, np.uint16)
        for i, (r, c) in enumerate(np.rint(pts).astype(int), 1):
            result[r-2:r+3, c-2:c+3] = i
        return result
    a = masks(points, (320, 320))
    b = masks(target, (700, 700))
    invivo, exvivo = folder / "in.tif", folder / "ex.tif"
    tifffile.imwrite(invivo, (a > 0).astype(np.uint16) * 3000)
    # A blank plane tests failure vs a successful zero-count segmentation.
    ex_masks = [b, np.zeros_like(b), masks(target + [12, 7], b.shape)]
    tifffile.imwrite(exvivo, np.stack([(m > 0).astype(np.uint16) * 3000 for m in ex_masks]),
                     photometric="minisblack", metadata={"axes": "ZYX"})
    np.save(folder / "in_mask.npy", a)
    for plane, mask in enumerate(ex_masks, 1):
        np.save(folder / f"mask_{plane}.npy", mask)
    return dict(invivo=str(invivo), exvivo=str(exvivo), in_mask=str(folder / "in_mask.npy"),
        ex_masks=[str(folder / f"mask_{p}.npy") for p in (1, 2, 3)],
        truth=dict(scale=scale, R=rotation.tolist(), t=offset.tolist(), flip=True, theta=27.))
