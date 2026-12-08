"""
Vineyard analysis (pixel version, no Google Earth image or scale bar needed): finds the vineyards in a mask,
saves one mask per vineyard and measures row spacing (in PIXELS of the mask), row orientation and number of
rows for each of them.

    python vineyard_analysis_px.py                    # every .png / .jpg in the folder  targets/
    python vineyard_analysis_px.py path/to/folder     # every image in that folder
    python vineyard_analysis_px.py path/to/mask.png   # a single mask
    python vineyard_analysis_px.py --tol 10 --min-region-width 1

Masks: black = vineyard, white = rows / background.  To get metres: metres = pixels x (metres per pixel).

A VINEYARD is a connected area whose rows all point in about the same direction: the row orientation stays
within +-15 degrees (--tol) of the vineyard's mean orientation, unless two distinct straight-row sections meet
at a sharp seam (bimodal split).  Areas separated by a gap (road, path, ...) are
different vineyards even if their rows are parallel.  A block of the mask whose rows turn gradually (a fan, a
curved terrace) is only cut when its orientation turns beyond --tol.  To avoid thin slivers a vineyard must be at least
--min-region-width row spacings wide (default 3.0, measured as the radius of the largest circle that fits in it)
and --min-region-area square row spacings large (default 35); smaller pieces are merged into their neighbour,
which can push a few row points outside the +-tol window (see pct_within_tol below).

Outputs in --out (default results/):
    masks/<image>_<n>.jpg   one mask per vineyard, same size as the input mask, WHITE = this vineyard
                            (e.g. 315_1.jpg, 315_2.jpg, ...; numbered left to right)
    <image>_labeled.png     overview: every vineyard tinted, outlined and numbered
    results.csv             one line per vineyard, columns:
        mask                   file name of the vineyard mask
        mean_spacing_px        mean distance between neighbouring rows (centre to centre), pixels
        std_spacing_px         standard deviation of that distance (spread of the individual measurements)
        mean_orientation_deg   mean row direction, degrees from the image x-axis, positive = rows slope
                               downwards to the right, range (-90, 90]
        std_orientation_deg    standard deviation of the row direction around that mean (degrees)
        mean_bearing_deg       the same direction as a bearing, clockwise from the image top, 0-180
                               (= compass bearing if the image is north-up)
        num_rows               number of rows inside the vineyard (a row broken in the mask counts once; a row
                               that runs through two vineyards is counted in both)
        pct_within_tol         % of the measured row points within +-tol of the mean orientation (quality check)
        spacing_samples        number of spacing measurements behind the mean/std

Spacing is measured along the local normal of each row, so it does not depend on the vineyard's direction.
Mean/std of spacing use all measurements except those further than 30 % from the median (gaps at row ends,
junctions).  Mean/std of orientation are circular statistics (a row at 179 deg and one at -1 deg are 2 deg apart).
Size parameters are tuned for masks about 8000 px wide and scale automatically with the mask width.

Needs: opencv-python (or opencv-python-headless), numpy, scipy, scikit-image
"""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

EXTS = {".png", ".jpg", ".jpeg"}

def list_masks(path):
    p = Path(path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise SystemExit(f"'{path}' is not a file or folder")
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"no .png/.jpg images found in '{path}'")
    return files


# ------------------------------------------------------------------ vineyard detection
def odd(v):
    v = max(3, int(round(v)))
    return v if v % 2 else v + 1

def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

def find_vineyards(bw, s):
    """Candidate areas = solid black shapes (separated by gaps).  Parameters were tuned on an 8000 px wide mask;
    s = width / 8000.

    Step 1 labels the shapes with a SMALL closing (just above the row-line thickness) and 4-connectivity, so shapes
    stay separate even where the gap between them is barely wider than a row line.
    Step 2 fills each shape's own row lines with a larger closing (done per shape, so it cannot merge neighbours).
    Returns a list of (x0, y0, filled_mask_crop), left to right."""
    black = (bw == 0).astype(np.uint8)
    k_close = max(11, odd(9 * s))
    m = cv2.morphologyEx(black, cv2.MORPH_CLOSE, ellipse(k_close))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 50000 * s * s]
    ids.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    k_fill, H, W = max(31, odd(31 * s)), *bw.shape
    out = []
    for i in ids:
        x, y, w, h = stats[i, :4]
        y0, y1, x0, x1 = max(0, y - k_fill), min(H, y + h + k_fill), max(0, x - k_fill), min(W, x + w + k_fill)
        comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        out.append((x0, y0, cv2.morphologyEx(comp, cv2.MORPH_CLOSE, ellipse(k_fill))))
    return out


# ------------------------------------------------------------------ angles (rows have a direction only modulo 180 deg)
def circ_dev(a_deg, mu_deg):
    """Signed difference a - mu wrapped into (-90, 90] degrees."""
    return ((np.asarray(a_deg, float) - mu_deg + 90.0) % 180.0) - 90.0

def circ_mean(a_deg):
    """Mean direction in degrees, (-90, 90].  Angles are doubled so that 179 deg and -1 deg average to 0."""
    a = np.radians(2 * np.asarray(a_deg, float))
    return float(0.5 * np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))


# ------------------------------------------------------------------ row geometry
def row_geometry(crop_bw, vm, s, f=None, max_seeds=30000):
    """Skeleton of the row lines inside the shape (edge margin removed) + local tangent at sampled points.
    Returns white (full-res row mask), pts (N,2 x/y full-res), tangents (N,2 unit vectors)."""
    f = f or min(1.0, max(0.5, 0.4 / s))                     # work at reduced size for speed
    margin = odd(31 * s)
    white = ((crop_bw > 127) & (vm > 0)).astype(np.uint8)
    w_s = cv2.resize(white, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0.5
    vm_s = cv2.resize(vm, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    m_s = max(1, int(round(margin * f)))
    inner_s = cv2.erode(vm_s, np.ones((2 * m_s + 1, 2 * m_s + 1), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    sk = skeletonize(w_s)
    ys, xs = np.where(sk & inner_s)
    empty = (white, np.zeros((0, 2)), np.zeros((0, 2)))
    if len(xs) < 50:
        return empty
    pts = np.column_stack([xs, ys]).astype(float)
    if len(pts) > max_seeds:
        pts = pts[np.random.RandomState(0).choice(len(pts), max_seeds, replace=False)]
    all_pts = np.column_stack(np.where(sk)[::-1]).astype(float)
    tree = cKDTree(all_pts)
    tang = np.zeros_like(pts); ok = np.zeros(len(pts), bool)
    for i, idx in enumerate(tree.query_ball_point(pts, r=max(6.0, 25.0 * s * f))):
        if len(idx) < 8: continue
        q = all_pts[idx] - all_pts[idx].mean(0)
        w, v = np.linalg.eigh(q.T @ q)
        if w[1] < 4 * w[0] + 1e-9: continue                  # junction / blob, not a clean line
        tang[i] = v[:, 1]; ok[i] = True
    return white, pts[ok] / f, tang[ok]

def row_spacing_samples(white, pts, tang, s):
    """Centre-to-centre distance between neighbouring rows, measured along the local normal of each row on a
    smoothed image (sub-pixel peak positions).  Every seed point gives one sample per neighbouring row.
    Returns (seed_index, distance_px) arrays."""
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
    g = cv2.GaussianBlur(white.astype(np.float32), (0, 0), sigmaX=max(2.0, 9 * s * 0.45))
    step = 0.5
    max_r = max(250.0, 320.0 * s)
    R = np.arange(-max_r, max_r + step, step)
    X = pts[:, 0, None] + nrm[:, 0, None] * R[None, :]
    Y = pts[:, 1, None] + nrm[:, 1, None] * R[None, :]
    prof = ndi.map_coordinates(g, [Y, X], order=1, mode="constant", cval=0)
    mid, thr, min_gap = len(R) // 2, 0.35 * prof.max(), 25 * s
    half = int(max(3.0, 6 * s) / step)
    idx, val = [], []
    for i, p in enumerate(prof):
        i0 = mid - half + int(np.argmax(p[mid - half: mid + half + 1]))
        if p[i0] < thr: continue
        pk = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > thr))[0] + 1
        def refine(j):
            a, b, c = p[j - 1], p[j], p[j + 1]; den = a - 2 * b + c
            return R[j] + (0.5 * (a - c) / den * step if abs(den) > 1e-9 else 0.0)
        r0 = refine(i0)
        right = [refine(j) for j in pk if R[j] > r0 + min_gap]
        left = [refine(j) for j in pk if R[j] < r0 - min_gap]
        if right: idx.append(i); val.append(min(right) - r0)
        if left: idx.append(i); val.append(r0 - max(left))
    return np.array(idx, int), np.array(val)

def trimmed_stats(v):
    """Mean and standard deviation after dropping values further than 30 % from the median (gaps at row ends,
    junctions).  Returns (mean, std, n_used)."""
    v = np.asarray(v, float)
    med = np.median(v)
    k = v[(v > 0.7 * med) & (v < 1.3 * med)]
    return float(k.mean()), float(k.std()), len(k)


# ------------------------------------------------------------------ vineyards = connected areas of similar row orientation
def _smooth_orientations(pts, tang, shape, inside, sigma, gf=0.125):
    """Normalised Gaussian convolution of doubled-angle tangent vectors onto the coarse grid."""
    gh, gw = inside.shape
    gx = np.clip((pts[:, 0] * gf).astype(int), 0, gw - 1)
    gy = np.clip((pts[:, 1] * gf).astype(int), 0, gh - 1)
    a2 = 2 * np.arctan2(tang[:, 1], tang[:, 0])
    C = np.zeros((gh, gw), np.float32); S = np.zeros_like(C); N = np.zeros_like(C)
    np.add.at(C, (gy, gx), np.cos(a2)); np.add.at(S, (gy, gx), np.sin(a2)); np.add.at(N, (gy, gx), 1.0)
    Cb, Sb, Nb = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (C, S, N))
    valid = inside & (Nb > 1e-5)
    theta = np.zeros((gh, gw), np.float32)
    theta[valid] = 0.5 * np.degrees(np.arctan2(Sb[valid] / Nb[valid], Cb[valid] / Nb[valid]))
    return theta, valid

def orientation_grid(pts, tang, shape, vm, spacing_px, gf=0.125):
    """Smooth map of the row orientation (deg) on a coarse grid (cell = 1/gf px).  Orientation is averaged as
    doubled-angle vectors and extrapolated to the whole shape (normalised Gaussian convolution)."""
    H, W = shape
    gh, gw = int(np.ceil(H * gf)), int(np.ceil(W * gf))
    inside = cv2.resize(vm.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
    theta, valid = _smooth_orientations(pts, tang, shape, inside, max(1.5, spacing_px * gf), gf)
    return theta, valid, inside

def segment_orientation(theta, valid, tol, min_cells, min_radius):
    """Greedy: find the orientation window (+-tol) that covers most of the remaining cells, keep every connected
    piece of it that is large enough (area >= min_cells AND wide enough: an inscribed circle of radius
    min_radius cells fits) as one vineyard, remove it, repeat.  Returns (label grid, centres)."""
    labels = np.zeros(theta.shape, np.int32)
    remaining = valid.copy()
    centres = []
    itol = int(round(tol))
    while remaining.sum() >= min_cells:
        vals = theta[remaining]
        hist = np.bincount(np.floor(vals + 90).astype(int) % 180, minlength=180).astype(float)
        ext = np.concatenate([hist[-itol:], hist, hist[:itol]])
        win = np.convolve(ext, np.ones(2 * itol + 1), mode="valid")       # window sum centred on each 1-degree bin
        centre = float(np.argmax(win)) + 0.5 - 90
        for _ in range(6):                                                # mean-shift refinement of the centre
            sel = np.abs(circ_dev(vals, centre)) <= tol
            if not sel.any(): break
            centre = circ_mean(vals[sel])
        cand = remaining & (np.abs(circ_dev(theta, centre)) <= tol)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        got = False
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= min_cells and ndi.distance_transform_edt(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i).max() >= min_radius:
                m = lab == i
                centres.append(circ_mean(theta[m])); labels[m] = len(centres); remaining[m] = False; got = True
        if not got:
            remaining[cand] = False                                       # too small everywhere: leave it for merging
    return labels, centres

def fill_and_clean(labels, inside, valid, min_cells, min_radius):
    """Give every cell of the shape to a region: cells that fit no window (transition zones, small pieces) join the
    nearest region.  Pieces of a region that are too small or too thin are merged into the neighbouring region too."""
    if labels.max() == 0:                                                 # shape too small / uniform: one region
        labels = np.where(valid, 1, 0).astype(np.int32)
    for _ in range(3):
        idx = ndi.distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
        labels = np.where(inside, labels[idx[0], idx[1]], 0).astype(np.int32)
        small = np.zeros(labels.shape, bool)
        for j in range(1, labels.max() + 1):
            n, lab, st, _ = cv2.connectedComponentsWithStats((labels == j).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                sub = lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
                if st[i, cv2.CC_STAT_AREA] < min_cells or ndi.distance_transform_edt(sub).max() < min_radius:
                    small |= lab == i
        if not small.any() or small.sum() == inside.sum(): break
        labels = np.where(small, 0, labels)
    return labels

def _has_large_piece(mask, min_cells, min_radius):
    """True if mask has at least one 8-connected component meeting both area and inscribed-radius thresholds."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_cells:
            continue
        sub = lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
        if ndi.distance_transform_edt(sub).max() >= min_radius:
            return True
    return False

def split_bimodal(theta, valid, labels, min_cells, min_radius, min_sep=8.0, min_var_red=0.88):
    """Split any region composed of two sharp straight-row sub-blocks meeting at a seam (high variance reduction
    under 2-means clustering on doubled angles), even if their separation is smaller than tol."""
    next_id = int(labels.max()) + 1
    changed = False
    for j in range(1, int(labels.max()) + 1):
        reg_valid = valid & (labels == j)
        if reg_valid.sum() < 2 * min_cells:
            continue
        angs = theta[reg_valid]
        std = float(np.sqrt((circ_dev(angs, circ_mean(angs)) ** 2).mean()))
        if std < 2.5:
            continue
        vecs = np.column_stack([np.cos(np.radians(2 * angs)), np.sin(np.radians(2 * angs))])
        vc = vecs - vecs.mean(0)
        _, ev = np.linalg.eigh(vc.T @ vc)
        proj = vc @ ev[:, 1]
        if not (proj < 0).any() or not (proj >= 0).any():
            continue
        c1, c2 = vecs[proj < 0].mean(0), vecs[proj >= 0].mean(0)
        m1 = proj < 0
        for _ in range(10):
            m1_new = ((vecs - c1) ** 2).sum(1) < ((vecs - c2) ** 2).sum(1)
            if not m1_new.any() or m1_new.all():
                m1 = m1_new
                break
            if np.array_equal(m1_new, m1):
                break
            m1 = m1_new
            c1, c2 = vecs[m1].mean(0), vecs[~m1].mean(0)
        if not m1.any() or m1.all():
            continue
        a1 = 0.5 * np.degrees(np.arctan2(c1[1], c1[0]))
        a2 = 0.5 * np.degrees(np.arctan2(c2[1], c2[0]))
        sep = abs(circ_dev(a1, a2))
        s1 = float(np.sqrt((circ_dev(angs[m1], a1) ** 2).mean()))
        s2 = float(np.sqrt((circ_dev(angs[~m1], a2) ** 2).mean()))
        f1 = m1.mean()
        var_red = 1.0 - (f1 * s1 ** 2 + (1 - f1) * s2 ** 2) / max(1e-6, std ** 2)
        if sep < min_sep or var_red < min_var_red:
            continue
        ys, xs = np.where(reg_valid)
        m1_grid = np.zeros_like(valid)
        m2_grid = np.zeros_like(valid)
        m1_grid[ys[m1], xs[m1]] = True
        m2_grid[ys[~m1], xs[~m1]] = True
        if _has_large_piece(m1_grid, min_cells, min_radius) and _has_large_piece(m2_grid, min_cells, min_radius):
            labels[m2_grid] = next_id
            labels[(labels == j) & (~reg_valid)] = 0
            next_id += 1
            changed = True
    return labels, changed

def _orientation_jump_map(theta, valid, step):
    """Max circular orientation difference across +-step grid cells along 4 directions."""
    gh, gw = theta.shape
    diffs = []
    for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
        y1s, y1e = max(0, -dy), gh - max(0, dy)
        x1s, x1e = max(0, -dx), gw - max(0, dx)
        y2s, y2e = max(0, dy), gh - max(0, -dy)
        x2s, x2e = max(0, dx), gw - max(0, -dx)
        ok = valid[y1s:y1e, x1s:x1e] & valid[y2s:y2e, x2s:x2e]
        d = np.zeros((gh, gw), np.float32)
        cy_s, cx_s = (y1s + y2s) // 2, (x1s + x2s) // 2
        d[cy_s:cy_s + (y1e - y1s), cx_s:cx_s + (x1e - x1s)] = np.where(
            ok, np.abs(circ_dev(theta[y1s:y1e, x1s:x1e], theta[y2s:y2e, x2s:x2e])), 0)
        diffs.append(d)
    return np.maximum.reduce(diffs)

def split_seams(pts, tang, shape, inside, valid, sp_est, labels, min_cells, min_radius, seam_thr=6.0, min_jump=6.0, gf=0.125):
    """Split regions along sharp spatial orientation seams (where local orientation jumps abruptly across a
    boundary line), using watershed from flat interior cores and merging pairs whose boundary jump is weak."""
    th, v2 = _smooth_orientations(pts, tang, shape, inside, max(1.2, 0.75 * sp_est * gf), gf)
    step = max(2, int(round(1.5 * sp_est * gf)))
    gmax = _orientation_jump_map(th, v2, step)

    r_erode = max(2, int(round(2.0 * sp_est * gf)))
    k_er = ellipse(2 * r_erode + 1)
    k_band = ellipse(2 * max(4, int(round(4.0 * sp_est * gf))) + 1)
    core_min_r = max(2.0, min_radius - r_erode)
    core_min_a = max(30, 0.2 * min_cells)

    next_id = int(labels.max()) + 1
    changed = False
    for j in range(1, int(labels.max()) + 1):
        reg = (labels == j) & inside
        if (reg & valid).sum() < 2 * min_cells:
            continue
        flat = reg & v2 & (gmax <= seam_thr)
        cores = cv2.erode(flat.astype(np.uint8), k_er, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        n, cc, st, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=4)
        markers = np.zeros(inside.shape, np.int32)
        m_cnt = 0
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < core_min_a:
                continue
            sub = cc[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
            if ndi.distance_transform_edt(sub).max() >= core_min_r:
                m_cnt += 1
                markers[cc == i] = m_cnt
        if m_cnt < 2:
            continue

        ws = watershed(gmax, markers=markers, mask=reg)
        ws_ids = list(range(1, m_cnt + 1))
        while len(ws_ids) >= 2:
            best_pair, best_jump = None, 1e9
            for a_i in range(len(ws_ids)):
                ua = ws_ids[a_i]
                ma = ws == ua
                da_1 = cv2.dilate(ma.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                da_b = cv2.dilate(ma.astype(np.uint8), k_band) > 0
                for ub in ws_ids[a_i + 1:]:
                    mb = ws == ub
                    if not (da_1 & mb).any():
                        continue
                    db_b = cv2.dilate(mb.astype(np.uint8), k_band) > 0
                    near_a = ma & db_b & v2 & (gmax <= seam_thr)
                    near_b = mb & da_b & v2 & (gmax <= seam_thr)
                    jump = (abs(circ_dev(circ_mean(th[near_a]), circ_mean(th[near_b])))
                            if near_a.sum() >= 10 and near_b.sum() >= 10 else 0.0)
                    if jump < best_jump:
                        best_jump, best_pair = jump, (ua, ub)
            if best_pair is not None and best_jump < min_jump:
                ws[ws == best_pair[1]] = best_pair[0]
                ws_ids.remove(best_pair[1])
            else:
                break
        if len(ws_ids) < 2:
            continue
        ws_clean = fill_and_clean(ws, reg, reg & v2, min_cells, min_radius)
        final_ids = [int(u) for u in np.unique(ws_clean) if u > 0]
        if len(final_ids) < 2:
            continue
        for k_idx, u in enumerate(final_ids):
            lbl = j if k_idx == 0 else next_id
            if k_idx > 0:
                next_id += 1
            labels[ws_clean == u] = lbl
        changed = True
    return labels, changed

def local_boundary_refine(theta, valid, inside, labels, sp_est, min_cells, min_radius):
    """Re-assign boundary cells to whichever adjacent region mean is closest in angle, removing greedy
    discovery-order bias without letting a label jump across another region."""
    ids = [j for j in range(1, int(labels.max()) + 1) if (valid & (labels == j)).any()]
    if len(ids) <= 1:
        return labels
    mus = {j: circ_mean(theta[valid & (labels == j)]) for j in ids}
    r_cells = max(2, int(round(1.5 * sp_est * 0.125)))
    k = ellipse(2 * r_cells + 1)
    present = {j: cv2.dilate((labels == j).astype(np.uint8), k) > 0 for j in ids}
    bnd = valid & (sum(present[j].astype(np.int32) for j in ids) >= 2)
    if not bnd.any():
        return labels
    best_lab = labels.copy()
    best_dist = np.full(theta.shape, 1e9, np.float32)
    for j in ids:
        d = np.abs(circ_dev(theta, mus[j]))
        better = bnd & present[j] & (d < best_dist)
        best_dist[better] = d[better]
        best_lab[better] = j
    return fill_and_clean(best_lab, inside, valid, min_cells, min_radius)

def snap_to_rows(lab_full, white, vm, pts, tang, s, sp_est):
    """Prevent region boundaries from cutting straight row lines in half: assign each straight row segment
    spanning a boundary to the touched region with closest orientation, then fill nearby soil to the nearest row."""
    ids = [int(j) for j in np.unique(lab_full[vm > 0]) if j > 0]
    if len(ids) <= 1:
        return lab_full
    seed_lab = lab_full[np.clip(pts[:, 1].astype(int), 0, vm.shape[0] - 1),
                        np.clip(pts[:, 0].astype(int), 0, vm.shape[1] - 1)]
    mus = {}
    for j in ids:
        sel = seed_lab == j
        if sel.sum() >= 30:
            mus[j] = circ_mean(np.degrees(np.arctan2(tang[sel, 1], tang[sel, 0])))
    if len(mus) <= 1:
        return lab_full

    margin = odd(31 * s)
    inner = cv2.erode(vm, np.ones((margin, margin), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    rows = ((white > 0) & (inner > 0)).astype(np.uint8)
    n, ll, st, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)

    row_lab = np.zeros_like(lab_full)
    changed = False
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] <= 150 * s * s:
            continue
        ys, xs = np.where(ll == i)
        lv = lab_full[ys, xs]
        u, c = np.unique(lv[lv > 0], return_counts=True)
        if len(u) == 0:
            continue
        if len(u) == 1:
            row_lab[ys, xs] = u[0]
            continue
        P = np.column_stack([xs, ys]).astype(float)
        if len(P) > 600:
            P = P[np.random.RandomState(i).choice(len(P), 600, replace=False)]
        cm = P.mean(0)
        w, v = np.linalg.eigh(np.cov((P - cm).T))
        # Only snap genuinely straight row segments (small perpendicular spread, strongly elongated)
        if np.sqrt(max(0.0, w[0])) > max(8.0, 12.0 * s) or w[1] < 16 * w[0] + 1e-9:
            row_lab[ys, xs] = lv
            continue
        cands = [int(k) for k in u if int(k) in mus]
        if not cands:
            row_lab[ys, xs] = lv
            continue
        ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
        best = min(cands, key=lambda k: (abs(circ_dev(ang, mus[k])), -int(c[u == k][0])))
        row_lab[ys, xs] = best
        changed = True

    if not changed:
        return lab_full
    # Only propagate row labels within ~1.5 row spacings so empty headlands/margins keep lab_full intact
    dist, idx = ndi.distance_transform_edt(row_lab == 0, return_distances=True, return_indices=True)
    near = (vm > 0) & (dist <= 1.5 * sp_est)
    return np.where(near, row_lab[idx[0], idx[1]], lab_full).astype(np.int32)

def upsample_labels(labels, shape, qf=0.25):
    """Grid labels -> full-resolution label map with smooth boundaries (bilinear on one-hot maps, then argmax)."""
    H, W = shape
    ids = [j for j in range(1, labels.max() + 1) if (labels == j).any()]
    hq, wq = int(np.ceil(H * qf)), int(np.ceil(W * qf))
    stack = np.stack([cv2.resize((labels == j).astype(np.float32), (wq, hq), interpolation=cv2.INTER_LINEAR) for j in ids])
    lab_q = np.array(ids, np.int32)[np.argmax(stack, axis=0)]
    return cv2.resize(lab_q, (W, H), interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------ row counting
def count_rows(rows, spacing_px, s, min_len_px, tol=0.35):
    """Fit a line to every row segment; segments lying on the same line are pieces of one row and are merged
    (a row broken in the mask counts once).  Rows shorter than min_len_px (all pieces together) are ignored."""
    n, labels, st, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)
    comps = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] <= 150 * s * s: continue
        ys, xs = np.where(labels == i)
        P = np.column_stack([xs, ys]).astype(float)
        if len(P) > 400: P = P[np.random.RandomState(i).choice(len(P), 400, replace=False)]
        c = P.mean(0); _, v = np.linalg.eigh(np.cov((P - c).T))
        t = (P - c) @ v[:, 1]
        comps.append(dict(P=P, c=c, nrm=v[:, 0], ext=t.max() - t.min()))
    comps.sort(key=lambda c: -c["ext"])                           # long segments first: they define the lines
    parent = list(range(len(comps)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def off(P, ref):                                              # mean distance of points P from ref's line
        return np.abs((P - ref["c"]) @ ref["nrm"]).mean()
    for a in range(len(comps)):
        for b in range(a + 1, len(comps)):
            A, B = comps[a], comps[b]
            if off(B["P"], A) >= tol * spacing_px: continue
            if B["ext"] >= 2 * spacing_px and off(A["P"], B) >= tol * spacing_px: continue
            parent[find(b)] = find(a)
    length = {}
    for i, c in enumerate(comps):
        length[find(i)] = length.get(find(i), 0.0) + c["ext"]
    return sum(1 for L in length.values() if L >= min_len_px)


# ------------------------------------------------------------------ analysis of one mask
MIN_ANALYSIS_WIDTH = 2000     # masks narrower than this are upscaled so scaled parameters stay in their tuned regime

def analyse(mask_path, out_dir, metres_per_px=None, tol=15.0, min_region=35.0, min_width=3.0, min_row_len=0.25, quality=100):
    """Finds the vineyards of one mask, saves one mask image per vineyard (<stem>_<n>.jpg in out_dir/masks) and a
    labelled overview (<stem>_labeled.png in out_dir).  Returns one record (dict) per vineyard."""
    mask_path, out_dir = Path(mask_path), Path(out_dir)
    img_orig = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    H_orig, W_orig = img_orig.shape

    # Upscale small masks so that all size-dependent parameters stay in their tuned regime.
    # INTER_NEAREST preserves the binary edges; spacing is reported in original-image pixels.
    if W_orig < MIN_ANALYSIS_WIDTH:
        up = MIN_ANALYSIS_WIDTH / W_orig                           # upscale factor (>1)
        img = cv2.resize(img_orig, (MIN_ANALYSIS_WIDTH, int(round(H_orig * up))), interpolation=cv2.INTER_NEAREST)
    else:
        up = 1.0
        img = img_orig

    H, W = img.shape
    s = W / 8000.0
    margin = odd(31 * s)
    _, bw = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)       # white = rows/background, black = vineyard
    regions = []
    for x0, y0, vm in find_vineyards(bw, s):
        crop = bw[y0:y0 + vm.shape[0], x0:x0 + vm.shape[1]]
        white, pts, tang = row_geometry(crop, vm, s)
        if len(pts) < 50: continue
        idx, vals = row_spacing_samples(white, pts, tang, s)
        if len(vals) < 50: continue
        sp_est = float(np.median(vals))
        min_cells = min_region * sp_est ** 2 * 0.125 ** 2             # grid cells are 8 px
        min_radius = min_width * sp_est * 0.125                       # inscribed-circle radius, in grid cells
        theta, valid, inside = orientation_grid(pts, tang, vm.shape, vm, sp_est)
        labels, _ = segment_orientation(theta, valid, tol, min_cells, min_radius)
        labels = fill_and_clean(labels, inside, valid, min_cells, min_radius)
        labels, split_changed = split_bimodal(theta, valid, labels, min_cells, min_radius)
        if split_changed:
            labels = fill_and_clean(labels, inside, valid, min_cells, min_radius)
        labels, seam_changed = split_seams(pts, tang, vm.shape, inside, valid, sp_est, labels, min_cells, min_radius)
        if seam_changed:
            labels = fill_and_clean(labels, inside, valid, min_cells, min_radius)
        labels = local_boundary_refine(theta, valid, inside, labels, sp_est, min_cells, min_radius)
        lab_full = upsample_labels(labels, vm.shape)
        lab_full = snap_to_rows(lab_full, white, vm, pts, tang, s, sp_est)
        seed_lab = lab_full[np.clip(pts[:, 1].astype(int), 0, vm.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, vm.shape[1] - 1)]
        inner = cv2.erode(vm, np.ones((margin, margin), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        for j in np.unique(lab_full[vm > 0]):
            if j == 0: continue
            sel = seed_lab == j
            if sel.sum() < 30: continue                                # too few row points to measure
            reg = (lab_full == j) & (vm > 0)
            v = vals[sel[idx]]
            if len(v) < 30: continue
            sp_mean, sp_std, n_sp = trimmed_stats(v)
            ang = np.degrees(np.arctan2(tang[sel, 1], tang[sel, 0]))
            mu = circ_mean(ang); dev = circ_dev(ang, mu)
            rows = ((white > 0) & reg & (inner > 0)).astype(np.uint8)
            ys, xs = np.where(reg)
            regions.append(dict(x0=x0, y0=y0, reg=reg, cx=float(xs.mean() + x0), cy=float(ys.mean() + y0),
                                mean_spacing_px=sp_mean, std_spacing_px=sp_std,
                                mean_orientation_deg=mu, std_orientation_deg=float(np.sqrt((dev ** 2).mean())),
                                pct_within_tol=float(100 * (np.abs(dev) <= tol).mean()),
                                num_rows=count_rows(rows, sp_mean, s, min_row_len * sp_mean),
                                spacing_samples=n_sp))
    regions.sort(key=lambda r: (r["cx"], r["cy"]))                     # number the vineyards left to right

    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    vis = cv2.cvtColor(img_orig, cv2.COLOR_GRAY2BGR)                   # labelled overview at original resolution
    results = []
    for k, r in enumerate(regions, 1):
        name = f"{mask_path.stem}_{k}.jpg"
        # Build region mask at analysis resolution, then map back to original size
        canvas = np.zeros((H, W), np.uint8)
        h, w = r["reg"].shape
        canvas[r["y0"]:r["y0"] + h, r["x0"]:r["x0"] + w][r["reg"]] = 255
        if up != 1.0:
            canvas = cv2.resize(canvas, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_dir / "masks" / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])

        # Coordinates in original-image space for the overlay
        ox0, oy0 = int(round(r["x0"] / up)), int(round(r["y0"] / up))
        oh, ow = int(round(h / up)), int(round(w / up))
        oh, ow = min(oh, H_orig - oy0), min(ow, W_orig - ox0)
        reg_orig = cv2.resize(r["reg"].astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST) > 0
        colour = cv2.cvtColor(np.uint8([[[int(k * 37) % 180, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        sub = vis[oy0:oy0 + oh, ox0:ox0 + ow]
        dark = reg_orig & (img_orig[oy0:oy0 + oh, ox0:ox0 + ow] < 128)
        sub[dark] = (0.6 * sub[dark] + 0.4 * np.array(colour)).astype(np.uint8)
        cnts, _ = cv2.findContours(reg_orig.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        s_orig = W_orig / 8000.0
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), max(2, int(8 * s_orig)), offset=(ox0, oy0))
        ocx, ocy = int(round(r["cx"] / up)), int(round(r["cy"] / up))
        cv2.putText(vis, str(k), (ocx, ocy), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 8 * s_orig), (0, 160, 0), max(2, int(18 * s_orig)))

        # Spacing in ORIGINAL pixels (divide out the upscale factor)
        sp_mean_orig = r["mean_spacing_px"] / up
        sp_std_orig = r["std_spacing_px"] / up
        rec = dict(mask=name,
                   mean_spacing_px=round(sp_mean_orig, 2), std_spacing_px=round(sp_std_orig, 2))
        if metres_per_px is not None:
            rec["mean_spacing_m"] = round(sp_mean_orig * metres_per_px, 3)
            rec["std_spacing_m"] = round(sp_std_orig * metres_per_px, 3)
        rec.update(mean_orientation_deg=round(r["mean_orientation_deg"], 1),
                   std_orientation_deg=round(r["std_orientation_deg"], 1),
                   mean_bearing_deg=round((90 + r["mean_orientation_deg"]) % 180, 1),
                   num_rows=r["num_rows"], pct_within_tol=round(r["pct_within_tol"], 1),
                   spacing_samples=r["spacing_samples"])
        results.append(rec)
    cv2.imwrite(str(out_dir / f"{mask_path.stem}_labeled.png"), vis)
    return results

# ------------------------------------------------------------------ main
def print_result(r, mpp=None):
    sp = f"spacing {r['mean_spacing_px']} ± {r['std_spacing_px']} px"
    if mpp is not None:
        sp += f" ({r['mean_spacing_m']} ± {r['std_spacing_m']} m)"
    print(f"  {r['mask']}: {sp} | orientation {r['mean_orientation_deg']}° ± {r['std_orientation_deg']}° "
          f"(bearing {r['mean_bearing_deg']}°) | rows {r['num_rows']} | {r['pct_within_tol']}% within tolerance")

def add_region_args(ap):
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--tol", type=float, default=15.0,
                    help="a vineyard's rows stay within this many degrees of its mean orientation (default 15)")
    ap.add_argument("--min-region-area", type=float, default=35.0,
                    help="smallest vineyard, in square row spacings (default 35); smaller pieces are merged into a neighbour")
    ap.add_argument("--min-region-width", type=float, default=3.0,
                    help="a vineyard must be at least this wide, in row spacings (radius of the largest circle that fits; default 3.0). "
                         "Lower = more, thinner vineyards that follow the tolerance more closely")
    ap.add_argument("--min-row-len", type=float, default=0.25,
                    help="shortest row that counts, in row spacings (default 0.25)")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("masks", nargs="?", default="targets", help="mask file or folder of masks (default: targets)")
    add_region_args(ap)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    masks = list_masks(args.masks)
    print(f"{len(masks)} mask(s) found\n")

    csv_rows = []
    for mask_path in masks:
        print(f"=== {mask_path.name}")
        res = analyse(mask_path, out, None, args.tol, args.min_region_area, args.min_region_width, args.min_row_len)
        print(f"Vineyards found: {len(res)}")
        for r in res:
            print_result(r)
            csv_rows.append(dict(image=mask_path.stem, **r))
        print()

    if csv_rows:
        with open(out / "results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            wr.writeheader(); wr.writerows(csv_rows)
        print(f"Saved {out / 'results.csv'}, one mask per vineyard in {out / 'masks'}/ and overview images in {out}/")

if __name__ == "__main__":
    main()