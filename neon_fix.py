"""
Vineyard analysis (pixel version, no Google Earth image or scale bar needed): finds the vineyards in a mask,
saves one mask per vineyard and measures row spacing (in PIXELS of the mask), row orientation and number of
rows for each of them.

    python vineyard_analysis_px.py                    # every .png / .jpg in the folder  targets/
    python vineyard_analysis_px.py path/to/folder     # every image in that folder
    python vineyard_analysis_px.py mask1.png mask2.png
    python vineyard_analysis_px.py --tol 5 --min-region-width 1.5

Masks: black = vineyard, white = rows / background.  To get metres: metres = pixels x (metres per pixel).

A VINEYARD is a connected area whose rows all point in about the same direction: the row orientation stays
within +-5 degrees (--tol) of the vineyard's mean orientation.  Areas separated by a gap (road, path, ...) are
different vineyards even if their rows are parallel.  A block of the mask whose rows turn gradually (a fan, a
curved terrace) is cut along row directions rather than across individual rows.  To avoid thin slivers a
vineyard must be at least --min-region-width row spacings wide (default 1.5, measured as the radius of the
largest circle that fits in it) and --min-region-area square row spacings large (default 12); smaller pieces
are merged into their neighbour, which can push a few row points outside the +-tol window (see pct_within_tol).

Outputs in --out (default results/):
    masks/<image>_<n>.jpg   one mask per vineyard, same size as the input mask, WHITE = this vineyard
                            (e.g. 315_1.jpg, 315_2.jpg, ...; numbered left to right)
    <image>_labeled.png     overview: every vineyard tinted, outlined and numbered
    results.csv             one line per vineyard, columns:
        image                  stem of the input mask
        mask                   file name of the vineyard mask
        mean_spacing_px        mean distance between neighbouring rows (centre to centre), pixels
        std_spacing_px         standard deviation of that distance (spread of the individual measurements)
        mean_orientation_deg   mean row direction, degrees from the image x-axis, positive = rows slope
                               downwards to the right, range (-90, 90]
        std_orientation_deg    standard deviation of the row direction around that mean (degrees)
        mean_bearing_deg       the same direction as a bearing, clockwise from the image top, 0-180
                               (= compass bearing if the image is north-up)
        num_rows               number of rows inside the vineyard (broken pieces of the same row count once;
                               a row that runs through two vineyards is counted in both)
        pct_within_tol         % of the measured row points within +-tol of the mean orientation (quality check)
        spacing_samples        number of spacing measurements behind the mean/std

Needs: opencv-python (or opencv-python-headless), numpy, scipy, scikit-image
"""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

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

def morph_close_padded(mask, k):
    """Morphological closing with zero-padding so shapes never bleed across white image borders."""
    pad = k // 2 + 1
    p = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    c = cv2.morphologyEx(p, cv2.MORPH_CLOSE, ellipse(k))
    return c[pad:-pad, pad:-pad]

def find_vineyards(bw, s):
    """Candidate areas = solid black shapes (separated by gaps). Parameters scale with s = width / 8000.

    Step 1 labels shapes with a SMALL closing (just above row-line thickness) and 4-connectivity.
    Step 2 fills each shape's own row lines with a larger closing per shape so neighbours cannot merge.
    Returns a list of (x0, y0, filled_mask_crop), left to right."""
    black = (bw == 0).astype(np.uint8)
    k_close = max(11, odd(9 * s))
    m = morph_close_padded(black, k_close)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 50000 * s * s]
    ids.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    k_fill, H, W = max(31, odd(31 * s)), *bw.shape
    out = []
    for i in ids:
        x, y, w, h = stats[i, :4]
        y0, y1 = max(0, y - k_fill), min(H, y + h + k_fill)
        x0, x1 = max(0, x - k_fill), min(W, x + w + k_fill)
        comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        out.append((x0, y0, morph_close_padded(comp, k_fill)))
    return out


# ------------------------------------------------------------------ angles (modulo 180 deg)
def circ_dev(a_deg, mu_deg):
    """Signed difference a - mu wrapped into (-90, 90] degrees."""
    return ((np.asarray(a_deg, float) - mu_deg + 90.0) % 180.0) - 90.0

def circ_mean(a_deg):
    """Mean direction in degrees, (-90, 90]."""
    a = np.radians(2 * np.asarray(a_deg, float))
    return float(0.5 * np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))


# ------------------------------------------------------------------ row geometry & spacing
def _break_skeleton_junctions(sk_u8):
    """Remove pixels with >= 3 eight-connected neighbours (dilated by 3x3) so touching rows split cleanly."""
    nbr_k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
    nbrs = cv2.filter2D(sk_u8, cv2.CV_16S, nbr_k, borderType=cv2.BORDER_CONSTANT)
    junc = ((sk_u8 > 0) & (nbrs >= 3)).astype(np.uint8)
    out = sk_u8.copy()
    if junc.any():
        out[cv2.dilate(junc, np.ones((3, 3), np.uint8)) > 0] = 0
    return out

def _extract_clean_skeleton(rows, sp_s, f):
    """Lightly smooth binary row mask, skeletonise, prune short spurs, and break junctions."""
    rows_f = cv2.resize(rows.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    rows_s = cv2.GaussianBlur(rows_f, (0, 0), sigmaX=max(0.8, 0.06 * sp_s)) > 0.35
    sk = skeletonize(rows_s).astype(np.uint8)
    if sk.sum() < 4:
        return sk

    nbr_k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
    nbrs = cv2.filter2D(sk, cv2.CV_16S, nbr_k, borderType=cv2.BORDER_CONSTANT)
    junc = (sk > 0) & (nbrs >= 3)
    if junc.any():
        no_j = (sk > 0) & (~junc)
        nb, bcc, bst, _ = cv2.connectedComponentsWithStats(no_j.astype(np.uint8), connectivity=8)
        spur_max = max(6, int(round(0.6 * sp_s)))
        junc_dil = cv2.dilate(junc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for i in range(1, nb):
            if bst[i, cv2.CC_STAT_AREA] < spur_max:
                bm = bcc == i
                if (bm & junc_dil).any() and (bm & (nbrs <= 1)).any():
                    sk[bm] = 0
        sk = _break_skeleton_junctions(skeletonize(sk > 0).astype(np.uint8))
    return sk

def _link_1to1(links, n_segs, can_merge=None):
    """Greedy sorted 1-to-1 union-find linking of collinear row segments."""
    links.sort(key=lambda x: x[0])
    parent = list(range(n_segs))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    used_hi, used_lo = set(), set()
    members = {i: [i] for i in range(n_segs)}
    for _, a, b in links:
        if a in used_hi or b in used_lo:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if can_merge is not None and not can_merge(members[ra], members[rb]):
            continue
        parent[rb] = ra
        members[ra].extend(members[rb])
        del members[rb]
        used_hi.add(a)
        used_lo.add(b)
    return parent, find, members

def row_geometry(crop_bw, vm, s, f=None, max_seeds=30000):
    """Skeleton of row lines inside the shape (edge margin removed) and local unit tangents.
    Returns white (full-res row mask), pts (N,2 full-res), tang (N,2 local unit vectors)."""
    f = f or min(1.0, max(0.5, 0.4 / s))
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
        if len(idx) < 8:
            continue
        q = all_pts[idx] - all_pts[idx].mean(0)
        w, v = np.linalg.eigh(q.T @ q)
        if w[1] < 4 * w[0] + 1e-9:
            continue
        tang[i] = v[:, 1]; ok[i] = True

    pts_ok = pts[ok]
    tang_ok = tang[ok]
    if len(pts_ok) == 0:
        return empty
    return white, pts_ok / f, tang_ok

def _order_skeleton_component(P):
    """Order pixels of a 1-px skeleton component along its path via 8-connected traversal."""
    n = len(P)
    if n <= 2:
        return np.arange(n)
    pts_int = P.astype(int)
    coord_to_idx = {(int(pts_int[i, 0]), int(pts_int[i, 1])): i for i in range(n)}
    adj = [[] for _ in range(n)]
    for i in range(n):
        x, y = int(pts_int[i, 0]), int(pts_int[i, 1])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = coord_to_idx.get((x + dx, y + dy))
                if j is not None:
                    adj[i].append(j)
    ends = [i for i in range(n) if len(adj[i]) <= 1]
    start = min(ends or range(n), key=lambda i: (pts_int[i, 0], pts_int[i, 1]))
    visited = np.zeros(n, bool)
    order, stack = [], [start]
    while stack:
        u = stack.pop()
        if visited[u]:
            continue
        visited[u] = True
        order.append(u)
        for v in adj[u]:
            if not visited[v]:
                stack.append(v)
    return np.array(order, int)

def row_centerlines(white, vm, sp_est, s, tol=5.0):
    """Extract junction-free row centerlines with one circular-mean orientation per unbroken row
    (splitting an individual row along its arc only when it bends beyond +-tol, and linking
    collinear dashes across unobstructed canopy when combined spread stays within +-tol)."""
    f = min(1.0, max(0.5, 0.4 / s))
    sp_s = sp_est * f
    sk_clean = _extract_clean_skeleton(white, sp_s, f)
    vm_s = cv2.resize(vm, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    m_s = max(1, int(round(odd(31 * s) * f)))
    inner_s = cv2.erode(vm_s, np.ones((2 * m_s + 1, 2 * m_s + 1), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    sk_in = ((sk_clean > 0) & inner_s).astype(np.uint8)
    if sk_in.sum() < 20:
        sk_in = ((sk_clean > 0) & (vm_s > 0)).astype(np.uint8)

    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(sk_in, connectivity=8)
    min_px_strict = max(8, int(round(0.35 * sp_s)))
    min_px_loose = max(4, int(round(0.20 * sp_s)))
    areas = st[1:, cv2.CC_STAT_AREA] if n_cc > 1 else np.array([], int)
    min_px = min_px_strict if (areas >= min_px_strict).sum() >= 3 else min_px_loose
    rad_pca = max(10.0, 0.5 * sp_s, 25.0 * s * f)
    min_piece = max(10, int(round(0.75 * sp_s)))

    raw_units = []
    for c in range(1, n_cc):
        if st[c, cv2.CC_STAT_AREA] < min_px:
            continue
        ys, xs = np.where(cc == c)
        P0 = np.column_stack([xs, ys]).astype(float)
        P = P0[_order_skeleton_component(P0)]
        tree = cKDTree(P)
        angs = np.empty(len(P), float)
        ok = np.zeros(len(P), bool)
        for i, idx in enumerate(tree.query_ball_point(P, r=rad_pca)):
            if len(idx) < 5:
                continue
            q = P[idx] - P[idx].mean(0)
            w, v = np.linalg.eigh(q.T @ q)
            if w[1] < 3 * w[0] + 1e-9:
                continue
            angs[i] = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
            ok[i] = True
        if ok.sum() < 5:
            q = P - P.mean(0)
            w, v = np.linalg.eigh(q.T @ q)
            if w[1] >= 3 * w[0] + 1e-9:
                raw_units.append((P / f, float(np.degrees(np.arctan2(v[1, 1], v[0, 1])))))
            continue

        angs_ok = angs[ok]
        mu_c = circ_mean(angs_ok)
        if np.percentile(np.abs(circ_dev(angs_ok, mu_c)), 95) <= tol:
            raw_units.append((P / f, mu_c))
        else:
            a_unw = np.empty(len(angs_ok), float)
            a_unw[0] = angs_ok[0]
            for k in range(1, len(angs_ok)):
                a_unw[k] = a_unw[k - 1] + circ_dev(angs_ok[k], a_unw[k - 1])
            ok_pos = np.where(ok)[0]
            start, pieces = 0, []
            for k in range(1, len(a_unw)):
                seg_a = a_unw[start:k + 1]
                if np.max(np.abs(seg_a - seg_a.mean())) > tol and (k - start) >= min_piece:
                    pieces.append((start, k))
                    start = k
            if pieces and (len(a_unw) - start) < min_piece // 2:
                s_prev, _ = pieces[-1]
                pieces[-1] = (s_prev, len(a_unw))
            else:
                pieces.append((start, len(a_unw)))
            for p_idx, (s_i, e_i) in enumerate(pieces):
                lo_p = 0 if p_idx == 0 else (ok_pos[s_i - 1] + ok_pos[s_i]) // 2 + 1
                hi_p = len(P) if p_idx == len(pieces) - 1 else (ok_pos[e_i - 1] + ok_pos[e_i]) // 2 + 1
                if hi_p - lo_p >= 4:
                    raw_units.append((P[lo_p:hi_p] / f, circ_mean(angs_ok[s_i:e_i])))

    if len(raw_units) <= 1:
        return raw_units

    sk_block = cv2.dilate((sk_clean > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    vm_s_ok = vm_s > 0
    segs = []
    span = max(6.0, 2.0 * sp_est)
    for P_full, mu in raw_units:
        rad = np.radians(mu)
        u_row = np.array([np.cos(rad), np.sin(rad)], float)
        t = P_full @ u_row
        order = np.argsort(t)
        P_s, t_s = P_full[order], t[order]
        segs.append(dict(pts=P_full, mu=mu, p_lo=P_s[0], p_hi=P_s[-1], u_row=u_row,
                         dir_lo=_local_dir(P_s, t_s, at_high=False, span=span, u_row=u_row),
                         dir_hi=_local_dir(P_s, t_s, at_high=True, span=span, u_row=u_row)))

    max_gap = max(6.0 * sp_est, 120.0)
    links = []
    for a, A in enumerate(segs):
        for b, B in enumerate(segs):
            if a == b:
                continue
            ang_a = np.degrees(np.arctan2(A["dir_hi"][1], A["dir_hi"][0]))
            ang_b = np.degrees(np.arctan2(B["dir_lo"][1], B["dir_lo"][0]))
            if abs(circ_dev(ang_a, ang_b)) > min(22.0, 2.0 * tol) or abs(circ_dev(A["mu"], B["mu"])) > tol:
                continue
            t_mid = A["dir_hi"] + B["dir_lo"]
            norm = np.hypot(t_mid[0], t_mid[1])
            t_mid = t_mid / norm if norm > 1e-9 else A["u_row"]
            dv = B["p_lo"] - A["p_hi"]
            gap_t = float(dv @ t_mid)
            if gap_t < -0.5 * sp_est or gap_t > max_gap:
                continue
            lat = abs(dv[0] * (-t_mid[1]) + dv[1] * t_mid[0])
            if lat > 0.42 * sp_est:
                continue
            lat_a = abs(dv[0] * (-A["dir_hi"][1]) + dv[1] * A["dir_hi"][0])
            lat_b = abs(dv[0] * (-B["dir_lo"][1]) + dv[1] * B["dir_lo"][0])
            if max(lat_a, lat_b) > 0.70 * sp_est:
                continue
            if gap_t > 2.0:
                n_samp = max(5, int(np.ceil(gap_t * f / 2.0)))
                ts = np.linspace(0.15, 0.85, n_samp)
                xs_b = np.clip(np.round((A["p_hi"][0] + ts * dv[0]) * f).astype(int), 0, sk_block.shape[1] - 1)
                ys_b = np.clip(np.round((A["p_hi"][1] + ts * dv[1]) * f).astype(int), 0, sk_block.shape[0] - 1)
                if not vm_s_ok[ys_b, xs_b].all() or sk_block[ys_b, xs_b].any():
                    continue
            links.append((max(0.0, gap_t) + 4.0 * lat, a, b))

    def can_merge(ma, mb):
        comb_angs = np.concatenate([np.full(len(segs[i]["pts"]), segs[i]["mu"]) for i in ma + mb])
        return float(np.max(np.abs(circ_dev(comb_angs, circ_mean(comb_angs))))) <= tol

    _, _, members = _link_1to1(links, len(segs), can_merge=can_merge)
    units = []
    for idxs in members.values():
        pts_u = np.vstack([segs[i]["pts"] for i in idxs])
        angs_u = np.concatenate([np.full(len(segs[i]["pts"]), segs[i]["mu"]) for i in idxs])
        units.append((pts_u, circ_mean(angs_u)))
    return units

def row_spacing_samples(white, pts, tang, s):
    """Centre-to-centre distance between neighbouring rows measured along each row's local normal."""
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]]).astype(np.float32)
    pts32 = pts.astype(np.float32)
    g = cv2.GaussianBlur(white.astype(np.float32), (0, 0), sigmaX=max(2.0, 9 * s * 0.45))
    step = 0.5
    max_r = max(250.0, 320.0 * s)
    R = np.arange(-max_r, max_r + step, step, dtype=np.float32)
    X = pts32[:, 0, None] + nrm[:, 0, None] * R[None, :]
    Y = pts32[:, 1, None] + nrm[:, 1, None] * R[None, :]
    prof = ndi.map_coordinates(g, [Y, X], order=1, mode="constant", cval=0)
    mid, thr, min_gap = len(R) // 2, 0.35 * float(prof.max()), 25 * s
    half = int(max(3.0, 6 * s) / step)
    idx, val = [], []
    for i, p in enumerate(prof):
        i0 = mid - half + int(np.argmax(p[mid - half: mid + half + 1]))
        if p[i0] < thr:
            continue
        pk = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > thr))[0] + 1
        def refine(j):
            a, b, c = float(p[j - 1]), float(p[j]), float(p[j + 1]); den = a - 2 * b + c
            return float(R[j]) + (0.5 * (a - c) / den * step if abs(den) > 1e-9 else 0.0)
        r0 = refine(i0)
        right = [refine(j) for j in pk if R[j] > r0 + min_gap]
        left = [refine(j) for j in pk if R[j] < r0 - min_gap]
        if right:
            idx.append(i); val.append(min(right) - r0)
        if left:
            idx.append(i); val.append(r0 - max(left))
    return np.array(idx, int), np.array(val)

def trimmed_stats(v):
    """Mean and standard deviation after dropping values further than 30% from the median."""
    v = np.asarray(v, float)
    med = np.median(v)
    k = v[(v > 0.7 * med) & (v < 1.3 * med)]
    return float(k.mean()), float(k.std()), len(k)


# ------------------------------------------------------------------ orientation segmentation
def orientation_grid(units, shape, vm, gf=0.125):
    """Coarse orientation grid built via nearest row-unit Voronoi propagation (zero cross-row blur)."""
    H, W = shape
    gh, gw = int(np.ceil(H * gf)), int(np.ceil(W * gf))
    inside = cv2.resize(vm.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
    row_grid = np.zeros((gh, gw), np.int32)
    best_cnt = np.zeros((gh, gw), np.int32)
    row_mu = np.zeros(len(units) + 1, np.float32)

    for rid, (pts_u, mu_u) in enumerate(units, 1):
        row_mu[rid] = mu_u
        gx = np.clip((pts_u[:, 0] * gf).astype(int), 0, gw - 1)
        gy = np.clip((pts_u[:, 1] * gf).astype(int), 0, gh - 1)
        cells, cnts = np.unique(gy * gw + gx, return_counts=True)
        cy, cx = cells // gw, cells % gw
        take = cnts > best_cnt[cy, cx]
        row_grid[cy[take], cx[take]] = rid
        best_cnt[cy[take], cx[take]] = cnts[take]

    if row_grid.max() == 0:
        empty = np.zeros((gh, gw), np.float32)
        return empty, np.zeros((gh, gw), bool), inside, row_grid, row_mu

    idx = ndi.distance_transform_edt(row_grid == 0, return_distances=False, return_indices=True)
    row_id = np.where(inside, row_grid[idx[0], idx[1]], 0).astype(np.int32)
    valid = inside & (row_id > 0)
    theta = np.zeros((gh, gw), np.float32)
    theta[valid] = row_mu[row_id[valid]]
    return theta, valid, inside, row_id, row_mu

def segment_orientation(theta, valid, tol, min_cells, min_radius):
    """Mode-seeking circular-window clustering on the coarse orientation grid."""
    labels = np.zeros(theta.shape, np.int32)
    remaining = valid.copy()
    centres = []
    r_bin = max(1, int(round(tol)))
    sig = max(0.8, 0.35 * tol)
    kx = np.arange(-r_bin, r_bin + 1, dtype=float)
    kern = np.exp(-0.5 * (kx / sig) ** 2)
    kern /= kern.max()

    while remaining.sum() >= min_cells:
        vals = theta[remaining]
        bins = np.floor(vals + 90).astype(int) % 180
        hist = np.bincount(bins, minlength=180).astype(float)
        ext = np.concatenate([hist[-r_bin:], hist, hist[:r_bin]])
        # Gaussian-weighted mode density peaks at true orientation modes rather than empty valleys
        score = np.convolve(ext, kern, mode="valid")
        b_best = int(np.argmax(score))
        centre = float(b_best) + 0.5 - 90
        if not (np.abs(circ_dev(vals, centre)) <= tol).any():
            b_mode = int(np.argmax(hist))
            in_mode = bins == b_mode
            centre = circ_mean(vals[in_mode]) if in_mode.any() else (float(b_mode) + 0.5 - 90)
        for _ in range(6):
            sel = np.abs(circ_dev(vals, centre)) <= tol
            if not sel.any():
                break
            centre = circ_mean(vals[sel])
        cand = remaining & (np.abs(circ_dev(theta, centre)) <= tol)
        if not cand.any():
            break
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        got = False
        for i in range(1, n):
            sub = lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
            if st[i, cv2.CC_STAT_AREA] >= min_cells and ndi.distance_transform_edt(sub).max() >= min_radius:
                m = lab == i
                centres.append(circ_mean(theta[m])); labels[m] = len(centres); remaining[m] = False; got = True
        if not got:
            remaining[cand] = False
    return labels, centres

def _enforce_row_consistency(labels, row_id, valid):
    """Assign every cell of each row unit to its majority positive region label."""
    out = np.zeros_like(labels)
    for rid in np.unique(row_id[valid]):
        m = valid & (row_id == rid)
        pos = labels[m]
        pos = pos[pos > 0]
        if len(pos) > 0:
            u, c = np.unique(pos, return_counts=True)
            out[m] = u[np.argmax(c)]
    return out

def fill_and_clean(labels, inside, valid, min_cells, min_radius, row_id=None):
    """Assign unlabeled interior cells to nearest region, remove small/thin slivers, and ensure every
    label ID corresponds to a single connected component."""
    if labels.max() == 0:
        labels = np.where(valid, 1, 0).astype(np.int32)
    for _ in range(3):
        idx = ndi.distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
        labels = np.where(inside, labels[idx[0], idx[1]], 0).astype(np.int32)
        if row_id is not None:
            labels = _enforce_row_consistency(labels, row_id, valid)
        small = np.zeros(labels.shape, bool)
        for j in range(1, int(labels.max()) + 1):
            n, lab, st, _ = cv2.connectedComponentsWithStats((labels == j).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                sub = lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i
                if st[i, cv2.CC_STAT_AREA] < min_cells or ndi.distance_transform_edt(sub).max() < min_radius:
                    small |= lab == i
        if not small.any() or small.sum() == inside.sum():
            break
        labels = np.where(small, 0, labels)

    # Relabel so every connected component has its own unique ID
    out = np.zeros_like(labels)
    next_id = 1
    for j in range(1, int(labels.max()) + 1):
        m = (labels == j).astype(np.uint8)
        if not m.any():
            continue
        n, lab, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            out[lab == i] = next_id
            next_id += 1
    return out

def local_boundary_refine(theta, valid, inside, labels, row_id, row_mu, sp_est, min_cells, min_radius):
    """Re-assign boundary row units as whole units to whichever adjacent region mean is closest in angle."""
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
    for rid in np.unique(row_id[bnd]):
        m = valid & (row_id == rid)
        adj = [j for j in ids if (present[j] & m).any()]
        if len(adj) >= 2:
            mu_r = float(row_mu[rid])
            best_lab[m] = min(adj, key=lambda j: abs(circ_dev(mu_r, mus[j])))
    return fill_and_clean(best_lab, inside, valid, min_cells, min_radius, row_id=row_id)

def _merge_compatible_neighbors(labels, theta, valid, inside, tol, min_cells, min_radius):
    """Merge adjacent touching regions when both belong to the same +-tol cluster."""
    k3 = np.ones((3, 3), np.uint8)
    while True:
        ids = [j for j in range(1, int(labels.max()) + 1) if (valid & (labels == j)).any()]
        if len(ids) <= 1:
            break
        mus = {j: circ_mean(theta[valid & (labels == j)]) for j in ids}
        dil = {j: cv2.dilate((labels == j).astype(np.uint8), k3) > 0 for j in ids}
        best_pair, best_diff = None, 1e9
        for ia, a in enumerate(ids):
            for b in ids[ia + 1:]:
                if not (dil[a] & (labels == b)).any():
                    continue
                diff = abs(circ_dev(mus[a], mus[b]))
                if diff > tol or diff >= best_diff:
                    continue
                th_a = theta[valid & (labels == a)]
                th_b = theta[valid & (labels == b)]
                mu_ab = circ_mean(theta[valid & ((labels == a) | (labels == b))])
                if abs(circ_dev(mus[a], mu_ab)) > 0.6 * tol or abs(circ_dev(mus[b], mu_ab)) > 0.6 * tol:
                    continue
                fa_old = float((np.abs(circ_dev(th_a, mus[a])) <= tol).mean())
                fb_old = float((np.abs(circ_dev(th_b, mus[b])) <= tol).mean())
                fa_new = float((np.abs(circ_dev(th_a, mu_ab)) <= tol).mean())
                fb_new = float((np.abs(circ_dev(th_b, mu_ab)) <= tol).mean())
                if fa_new >= min(0.80, fa_old - 0.05) and fb_new >= min(0.80, fb_old - 0.05):
                    best_diff, best_pair = diff, (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        labels = np.where(labels == b, a, labels)
    return fill_and_clean(labels, inside, valid, min_cells, min_radius)

def _smooth_grid_labels(labels, inside, valid, sp_est, min_cells, min_radius, gf=0.125):
    """Lightly smooth coarse region masks to flatten T-junction Voronoi teeth between row tips."""
    ids = [j for j in range(1, int(labels.max()) + 1) if (labels == j).any()]
    if len(ids) <= 1:
        return labels
    sig = max(0.8, 0.45 * sp_est * gf)
    in_b = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), sig) + 1e-6
    stack = np.stack([cv2.GaussianBlur((labels == j).astype(np.float32), (0, 0), sig) / in_b for j in ids])
    sm = np.where(inside, np.array(ids, np.int32)[np.argmax(stack, axis=0)], 0).astype(np.int32)
    return fill_and_clean(sm, inside, valid, min_cells, min_radius)

def _keep_largest_cc_per_label(lab, mask, ids):
    """Retain only the largest 8-connected component of each region ID inside mask."""
    clean = np.zeros_like(lab)
    for j in ids:
        m = ((lab == j) & mask).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            continue
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        clean[cc == best] = j
    return clean

def upsample_labels(labels, shape, vm, qf=0.25):
    """Grid labels -> full-resolution label map with smooth boundaries and guaranteed single-CC per region."""
    H, W = shape
    ids = [j for j in range(1, int(labels.max()) + 1) if (labels == j).any()]
    if len(ids) == 1:
        return np.where(vm > 0, ids[0], 0).astype(np.int32)
    hq, wq = int(np.ceil(H * qf)), int(np.ceil(W * qf))
    vm_q = cv2.resize(vm.astype(np.float32), (wq, hq), interpolation=cv2.INTER_AREA) > 0.5
    stack = np.stack([cv2.resize((labels == j).astype(np.float32), (wq, hq), interpolation=cv2.INTER_LINEAR) for j in ids])
    lab_q = np.array(ids, np.int32)[np.argmax(stack, axis=0)]

    clean_q = _keep_largest_cc_per_label(lab_q, vm_q, ids)
    missing = vm_q & (clean_q == 0)
    if missing.any() and clean_q.max() > 0:
        idx = ndi.distance_transform_edt(clean_q == 0, return_distances=False, return_indices=True)
        clean_q[missing] = clean_q[idx[0][missing], idx[1][missing]]

    lab_full = cv2.resize(clean_q, (W, H), interpolation=cv2.INTER_NEAREST)
    vm_b = vm > 0
    clean_full = _keep_largest_cc_per_label(lab_full, vm_b, ids)
    miss_full = vm_b & (clean_full == 0)
    if miss_full.any() and clean_full.max() > 0:
        # Geodesic 8-connected growth inside vm keeps every region strictly contiguous (no jumping across gaps)
        k3 = np.ones((3, 3), np.uint8)
        for _ in range(max(H, W)):
            if not miss_full.any():
                break
            grown = cv2.dilate(clean_full.astype(np.uint16), k3).astype(np.int32)
            fill = miss_full & (grown > 0)
            if not fill.any():
                break
            clean_full[fill] = grown[fill]
            miss_full[fill] = False
        if miss_full.any():
            idx = ndi.distance_transform_edt(clean_full == 0, return_distances=False, return_indices=True)
            clean_full[miss_full] = clean_full[idx[0][miss_full], idx[1][miss_full]]
    return clean_full


# ------------------------------------------------------------------ row counting (spur-pruned + local chain linking)
def _local_dir(P_sorted, t_sorted, at_high, span, u_row):
    """Unit tangent vector near one endpoint of a row segment, oriented along +u_row."""
    sub = P_sorted[t_sorted >= t_sorted[-1] - span] if at_high else P_sorted[t_sorted <= t_sorted[0] + span]
    if len(sub) < 6:
        return u_row
    q = sub - sub.mean(0)
    w, v = np.linalg.eigh(q.T @ q)
    if w[1] < 4 * w[0] + 1e-9:
        return u_row
    d = v[:, 1]
    return d if float(d @ u_row) >= 0 else -d

def count_rows(rows, spacing_px, mean_angle_deg, s, min_len_px, tol_deg=5.0):
    """Count rows inside a vineyard region:
    1. Smooth row mask slightly before skeletonising so 1-px raster bumps do not spawn skeleton spurs.
    2. Prune short dead-end skeleton spurs, then break any remaining real junctions so touching rows split.
    3. Discard stray fragments oriented far from the vineyard's mean direction.
    4. Greedily chain-link broken row segments 1-to-1 using local endpoint tangents (handles gentle curves
       and dashed rows without ever merging parallel neighbouring rows)."""
    f = min(1.0, max(0.5, 0.4 / s))
    sp_s = spacing_px * f
    min_len_s = min_len_px * f

    sk = _extract_clean_skeleton(rows, sp_s, f)
    if sk.sum() < 4:
        return 0

    n, cc, st, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
    rad = np.radians(mean_angle_deg)
    u_row = np.array([np.cos(rad), np.sin(rad)], float)
    n_row = np.array([-np.sin(rad), np.cos(rad)], float)
    max_ang_dev = max(35.0, 2.5 * tol_deg)
    min_px = max(4, int(round(0.20 * sp_s)))

    segs = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_px:
            continue
        ys, xs = np.where(cc == i)
        P = np.column_stack([xs, ys]).astype(float)
        t = P @ u_row
        order = np.argsort(t)
        P, t = P[order], t[order]
        ext = float(t[-1] - t[0])
        lat_span = float((P @ n_row).max() - (P @ n_row).min())

        if ext < 0.20 * sp_s:
            continue
        if len(P) >= 6:
            q = P - P.mean(0)
            w, v = np.linalg.eigh(q.T @ q)
            if w[1] >= 3 * w[0] + 1e-9:
                ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
                if abs(circ_dev(ang, mean_angle_deg)) > max_ang_dev:
                    continue
        elif lat_span > ext:
            continue

        span = max(6.0, 2.0 * sp_s)
        dir_lo = _local_dir(P, t, at_high=False, span=span, u_row=u_row)
        dir_hi = _local_dir(P, t, at_high=True, span=span, u_row=u_row)
        segs.append(dict(p_lo=P[0], p_hi=P[-1], t_lo=float(t[0]), t_hi=float(t[-1]),
                         dir_lo=dir_lo, dir_hi=dir_hi, ext=ext))

    if not segs:
        return 0

    max_gap = max(12.0 * sp_s, 200.0 * f)
    links = []
    for a, A in enumerate(segs):
        for b, B in enumerate(segs):
            if a == b:
                continue
            dv = B["p_lo"] - A["p_hi"]
            gap_t = float(dv @ u_row)
            if gap_t < -0.5 * sp_s or gap_t > max_gap:
                continue
            ang_a = np.degrees(np.arctan2(A["dir_hi"][1], A["dir_hi"][0]))
            ang_b = np.degrees(np.arctan2(B["dir_lo"][1], B["dir_lo"][0]))
            if abs(circ_dev(ang_a, ang_b)) > 22.0:
                continue
            t_mid = A["dir_hi"] + B["dir_lo"]
            norm = np.hypot(t_mid[0], t_mid[1])
            t_mid = t_mid / norm if norm > 1e-9 else u_row
            lat = abs(dv[0] * (-t_mid[1]) + dv[1] * t_mid[0])
            if lat > 0.42 * sp_s:
                continue
            lat_a = abs(dv[0] * (-A["dir_hi"][1]) + dv[1] * A["dir_hi"][0])
            lat_b = abs(dv[0] * (-B["dir_lo"][1]) + dv[1] * B["dir_lo"][0])
            if max(lat_a, lat_b) > 0.70 * sp_s:
                continue
            score = max(0.0, gap_t) + 4.0 * lat
            links.append((score, a, b))

    _, find, _ = _link_1to1(links, len(segs))

    length = {}
    for i, seg in enumerate(segs):
        r = find(i)
        length[r] = length.get(r, 0.0) + seg["ext"]
    return sum(1 for L in length.values() if L >= min_len_s)


# ------------------------------------------------------------------ analysis of one mask
MIN_ANALYSIS_WIDTH = 2000

def analyse(mask_path, out_dir, metres_per_px=None, tol=5.0, min_region=12.0, min_width=1.5, min_row_len=0.25, quality=100):
    """Finds vineyards in one mask, saves per-vineyard masks and a labelled overview, returns result dicts."""
    mask_path, out_dir = Path(mask_path), Path(out_dir)
    img_orig = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    H_orig, W_orig = img_orig.shape

    if W_orig < MIN_ANALYSIS_WIDTH:
        up = MIN_ANALYSIS_WIDTH / W_orig
        img = cv2.resize(img_orig, (MIN_ANALYSIS_WIDTH, int(round(H_orig * up))), interpolation=cv2.INTER_NEAREST)
    else:
        up = 1.0
        img = img_orig

    H, W = img.shape
    s = W / 8000.0
    margin_cnt = max(5, odd(15 * s))
    _, bw = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    regions = []
    for x0, y0, vm in find_vineyards(bw, s):
        crop = bw[y0:y0 + vm.shape[0], x0:x0 + vm.shape[1]]
        white, pts, tang = row_geometry(crop, vm, s)
        if len(pts) < 50:
            continue
        idx, vals = row_spacing_samples(white, pts, tang, s)
        if len(vals) < 50:
            continue
        sp_est = float(np.median(vals))
        min_cells = min_region * sp_est ** 2 * 0.125 ** 2
        min_radius = min_width * sp_est * 0.125
        units = row_centerlines(white, vm, sp_est, s, tol=tol)
        theta, valid, inside, row_id, row_mu = orientation_grid(units, vm.shape, vm)
        labels, _ = segment_orientation(theta, valid, tol, min_cells, min_radius)
        labels = fill_and_clean(labels, inside, valid, min_cells, min_radius, row_id=row_id)
        labels = local_boundary_refine(theta, valid, inside, labels, row_id, row_mu, sp_est, min_cells, min_radius)
        labels = _merge_compatible_neighbors(labels, theta, valid, inside, tol, min_cells, min_radius)
        labels = _smooth_grid_labels(labels, inside, valid, sp_est, min_cells, min_radius)
        lab_full = upsample_labels(labels, vm.shape, vm)
        seed_lab = lab_full[np.clip(pts[:, 1].astype(int), 0, vm.shape[0] - 1),
                            np.clip(pts[:, 0].astype(int), 0, vm.shape[1] - 1)]
        inner_cnt = cv2.erode(vm, np.ones((margin_cnt, margin_cnt), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
        for j in np.unique(lab_full[vm > 0]):
            if j == 0:
                continue
            sel = seed_lab == j
            if sel.sum() < 30:
                continue
            reg = (lab_full == j) & (vm > 0)
            v = vals[sel[idx]]
            if len(v) < 30:
                continue
            sp_mean, sp_std, n_sp = trimmed_stats(v)
            ang = np.degrees(np.arctan2(tang[sel, 1], tang[sel, 0]))
            mu = circ_mean(ang); dev = circ_dev(ang, mu)
            rows = ((white > 0) & reg & (inner_cnt > 0)).astype(np.uint8)
            ys, xs = np.where(reg)
            regions.append(dict(x0=x0, y0=y0, reg=reg, cx=float(xs.mean() + x0), cy=float(ys.mean() + y0),
                                mean_spacing_px=sp_mean, std_spacing_px=sp_std,
                                mean_orientation_deg=mu, std_orientation_deg=float(np.sqrt((dev ** 2).mean())),
                                pct_within_tol=float(100 * (np.abs(dev) <= tol).mean()),
                                num_rows=count_rows(rows, sp_mean, mu, s, min_row_len * sp_mean, tol),
                                spacing_samples=n_sp))
    regions.sort(key=lambda r: (r["cx"], r["cy"]))

    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    vis = cv2.cvtColor(img_orig, cv2.COLOR_GRAY2BGR)
    results = []
    for k, r in enumerate(regions, 1):
        name = f"{mask_path.stem}_{k}.jpg"
        canvas = np.zeros((H, W), np.uint8)
        h, w = r["reg"].shape
        canvas[r["y0"]:r["y0"] + h, r["x0"]:r["x0"] + w][r["reg"]] = 255
        if up != 1.0:
            canvas = cv2.resize(canvas, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_dir / "masks" / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])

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
    ap.add_argument("--tol", type=float, default=5.0,
                    help="a vineyard's rows stay within this many degrees of its mean orientation (default 5)")
    ap.add_argument("--min-region-area", type=float, default=12.0,
                    help="smallest vineyard, in square row spacings (default 12); smaller pieces are merged into a neighbour")
    ap.add_argument("--min-region-width", type=float, default=1.5,
                    help="a vineyard must be at least this wide, in row spacings (radius of largest inscribed circle; default 1.5)")
    ap.add_argument("--min-row-len", type=float, default=0.25,
                    help="shortest row that counts, in row spacings (default 0.25)")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("masks", nargs="*", default=["targets"], help="mask file(s) or folder(s) of masks (default: targets)")
    add_region_args(ap)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    masks = [m for p in args.masks for m in list_masks(p)]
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