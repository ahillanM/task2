"""
Vineyard analysis (pixel version, no Google Earth image or scale bar needed): finds the vineyards in a mask,
saves one mask per vineyard and measures row spacing (in PIXELS of the mask), row orientation and number of
rows for each of them.

    python vineyard_analysis_px.py                    # every .png / .jpg in the folder  targets/
    python vineyard_analysis_px.py path/to/folder     # every image in that folder
    python vineyard_analysis_px.py mask1.png mask2.png
    python vineyard_analysis_px.py --tol 5 --min-region-width 1.5

Masks: black = vineyard, white = rows / background.  To get metres: metres = pixels x (metres per pixel).

Method: rows are the objects everything is built from.
  1. Shapes.  Solid black areas separated by a gap (road, path, ...) are handled separately.
  2. Rows.    The white row lines of a shape are skeletonised (junctions broken so touching rows separate).
              A row that bends by more than +-tol along its length is cut into pieces ("row units").
              Pieces of one row that are broken in the mask are linked end to end (a broken row is one row).
              A line that turns by more than 45 deg within one row spacing is two rows meeting at a corner.
  3. Graph.   Row units are linked to the row units directly beside them (first row hit along the normal,
              up to 2.6 spacings away so one missing row does not break the link, over black vineyard ground
              only, so a white path stops it) and to the next piece of the same row.  Each link records the
              angle between the two rows where they face each other.
  4. Vineyards.  A vineyard boundary is a seam: a border along which the rows on the two sides differ in
              direction by more than +-tol.  Neighbouring groups of rows are joined in order of increasing
              direction jump (median over their whole common border) while that jump is within +-tol.  So rows
              that turn gradually (a fan, a curved field) stay one vineyard, and cuts always run BETWEEN rows.
  5. Masks.   Every vineyard pixel belongs to the vineyard of its nearest row.  Vineyards smaller than
              --min-region-area square row spacings, or narrower than --min-region-width row spacings
              (radius of the largest circle that fits), are merged into the touching neighbour whose rows run
              most nearly the same way, which can push a few rows outside the +-tol window (see pct_within_tol).
  6. A row is never split: every (linked) row belongs to exactly one vineyard, and the vineyard boundaries are
     drawn between rows.  Rows are counted from the same row objects: number of distinct rows in the vineyard that
     are at least --min-row-len row spacings long.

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
        num_rows               number of rows in the vineyard (every row belongs to exactly one vineyard)
        pct_within_tol         % of the measured row points within +-tol of the mean orientation (quality check;
                               low for a fan or curved field, whose rows turn gradually across the vineyard)
        spacing_samples        number of spacing measurements behind the mean/std

Needs: opencv-python (or opencv-python-headless), numpy, scipy, scikit-image
"""
import argparse, csv, heapq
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


# ------------------------------------------------------------------ shapes
def odd(v):
    v = max(3, int(round(v)))
    return v if v % 2 else v + 1


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def morph_close_padded(mask, k):
    """Morphological closing with zero padding so shapes never bleed across the image border."""
    pad = k // 2 + 1
    p = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return cv2.morphologyEx(p, cv2.MORPH_CLOSE, ellipse(k))[pad:-pad, pad:-pad]


def find_vineyards(bw, s):
    """Solid black shapes separated by gaps.  Parameters scale with s = width / 8000.
    A SMALL closing (just above row-line thickness, 4-connectivity) labels the shapes, then each shape's own row
    lines are filled with a larger closing.  Returns a list of (x0, y0, filled_mask_crop)."""
    black = (bw == 0).astype(np.uint8)
    m = morph_close_padded(black, max(11, odd(9 * s)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    ids = sorted((i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 50000 * s * s),
                 key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    k_fill, H, W = max(31, odd(31 * s)), *bw.shape
    out = []
    for i in ids:
        x, y, w, h = stats[i, :4]
        y0, y1 = max(0, y - k_fill), min(H, y + h + k_fill)
        x0, x1 = max(0, x - k_fill), min(W, x + w + k_fill)
        comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        out.append((x0, y0, morph_close_padded(comp, k_fill)))
    return out


# ------------------------------------------------------------------ angles (rows have a direction only modulo 180 deg)
def circ_dev(a_deg, mu_deg):
    """Signed difference a - mu wrapped into (-90, 90] degrees."""
    return ((np.asarray(a_deg, float) - mu_deg + 90.0) % 180.0) - 90.0


def circ_mean(a_deg, w=None):
    """(Weighted) mean direction in degrees, (-90, 90].  Angles are doubled so 179 and -1 deg average to 0."""
    a = np.radians(2 * np.asarray(a_deg, float))
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    return float(0.5 * np.degrees(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())))


# ------------------------------------------------------------------ spacing (local normal profiles)
def row_geometry(crop_bw, vm, s, f, max_seeds=30000):
    """Skeleton points of the row lines inside the shape (edge margin removed) and their local unit tangents.
    Returns white (full-res row mask), pts (N,2 full-res x/y), tang (N,2)."""
    margin = odd(31 * s)
    white = ((crop_bw > 127) & (vm > 0)).astype(np.uint8)
    w_s = cv2.resize(white, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0.5
    vm_s = cv2.resize(vm, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    m_s = max(1, int(round(margin * f)))
    inner_s = cv2.erode(vm_s, ellipse(2 * m_s + 1),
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
    if not ok.any():
        return empty
    return white, pts[ok] / f, tang[ok]


def row_spacing_samples(white, pts, tang, s):
    """Centre-to-centre distance between neighbouring rows, measured along the local normal of each row on a
    smoothed image (sub-pixel peaks).  Every seed point gives one sample per neighbouring row.
    Returns (seed_index, distance_px)."""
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
    """Mean and standard deviation after dropping values further than 30 % from the median (gaps at row ends,
    junctions).  Returns (mean, std, n_used)."""
    v = np.asarray(v, float)
    med = np.median(v)
    k = v[(v > 0.7 * med) & (v < 1.3 * med)]
    return float(k.mean()), float(k.std()), len(k)


def spacing_lookup(pts, idx, vals, f, sp_default):
    """Local row spacing (scale-f px) at given points.  Spacing can differ a lot between the blocks of one shape, so
    every geometric scale ("half a row spacing", "min-region-area", ...) uses the spacing where it applies.
    Every seed point keeps the smaller of its two neighbour distances (a missing row doubles the other one); a place
    takes the median over its 5 nearest seeds."""
    per = np.full(len(pts), np.inf)
    np.minimum.at(per, idx, vals)
    ok = np.isfinite(per)
    if ok.sum() < 5:
        return lambda Q: sp_default * f
    tree, spv = cKDTree(pts[ok] * f), per[ok] * f

    def sp_of(Q):
        Q = np.asarray(Q, float).reshape(-1, 2)
        if len(Q) > 25:
            Q = Q[np.linspace(0, len(Q) - 1, 25).astype(int)]
        _, nn = tree.query(Q, k=min(5, len(spv)))
        return float(np.median(spv[nn]))
    return sp_of


# ------------------------------------------------------------------ rows as objects
_NBR = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)


def _break_junctions(sk):
    """Remove skeleton pixels with >= 3 neighbours (and their 3x3 surroundings) so touching rows separate."""
    nbrs = cv2.filter2D(sk, cv2.CV_16S, _NBR, borderType=cv2.BORDER_CONSTANT)
    junc = ((sk > 0) & (nbrs >= 3)).astype(np.uint8)
    out = sk.copy()
    if junc.any():
        out[cv2.dilate(junc, np.ones((3, 3), np.uint8)) > 0] = 0
    return out


def clean_skeleton(white, sp_s, f):
    """Row skeleton at scale f: light smoothing (no raster spurs), short dead-end spurs pruned, junctions broken."""
    rows_f = cv2.resize(white.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sk = skeletonize(cv2.GaussianBlur(rows_f, (0, 0), sigmaX=max(0.8, 0.06 * sp_s)) > 0.35).astype(np.uint8)
    if sk.sum() < 4:
        return sk
    nbrs = cv2.filter2D(sk, cv2.CV_16S, _NBR, borderType=cv2.BORDER_CONSTANT)
    junc = (sk > 0) & (nbrs >= 3)
    if junc.any():
        nb, bcc, bst, _ = cv2.connectedComponentsWithStats(((sk > 0) & ~junc).astype(np.uint8), connectivity=8)
        spur_max = max(6, int(round(0.6 * sp_s)))
        junc_dil = cv2.dilate(junc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for i in range(1, nb):
            if bst[i, cv2.CC_STAT_AREA] < spur_max:
                bm = bcc == i
                if (bm & junc_dil).any() and (bm & (nbrs <= 1)).any():
                    sk[bm] = 0
        sk = _break_junctions(skeletonize(sk > 0).astype(np.uint8))
    return sk


def _order_path(P):
    """Order the pixels of a junction-free skeleton component along the path (8-connected walk from an end)."""
    n = len(P)
    if n <= 2:
        return np.arange(n)
    pi = P.astype(int)
    where = {(int(x), int(y)): i for i, (x, y) in enumerate(pi)}
    adj = [[where[(x + dx, y + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if (dx or dy) and (x + dx, y + dy) in where] for x, y in pi]
    ends = [i for i in range(n) if len(adj[i]) <= 1]
    start = min(ends or range(n), key=lambda i: (pi[i, 0], pi[i, 1]))
    seen = np.zeros(n, bool); order, stack = [], [start]
    while stack:
        u = stack.pop()
        if seen[u]:
            continue
        seen[u] = True; order.append(u)
        # visit 4-neighbours last so they are popped first: the walk follows the path without skipping pixels
        stack.extend(sorted((v for v in adj[u] if not seen[v]),
                            key=lambda v: abs(pi[v, 0] - pi[u, 0]) + abs(pi[v, 1] - pi[u, 1]), reverse=True))
    return np.array(order, int)


def _path_angles(P, k):
    """Local direction (deg) at every point of an ordered path, from the chord over +-k points."""
    n = len(P); i = np.arange(n)
    d = P[np.minimum(i + k, n - 1)] - P[np.maximum(i - k, 0)]
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def _bend_pieces(a_unw, tol, min_piece):
    """Cut an ordered path wherever its direction has turned by more than 2*tol (i.e. it no longer fits +-tol)."""
    cuts, start, lo, hi = [0], 0, a_unw[0], a_unw[0]
    for k in range(1, len(a_unw)):
        v = a_unw[k]; lo = min(lo, v); hi = max(hi, v)
        if hi - lo > 2 * tol and k - start >= min_piece:
            cuts.append(k); start, lo, hi = k, v, v
    # A bend must last: a piece shorter than 2*min_piece is a jog (the row steps sideways and carries on in the same
    # direction), not a turn, so it is folded into the piece before it (a short first piece into the next one).
    bounds = cuts + [len(a_unw)]
    keep = [0] + [bounds[k] for k in range(1, len(cuts)) if bounds[k + 1] - bounds[k] >= 2 * min_piece]
    if len(keep) > 1 and keep[1] < 2 * min_piece:
        keep.pop(1)
    return list(zip(keep, keep[1:] + [len(a_unw)]))


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
        return ra != rb


def extract_rows(white, vm, sp, s, f, tol, min_row_len, sp_of):
    """Row units at scale f.  Returns (units, cont_links, vm_s).
    1. Every skeleton component is a piece of row line, ordered along its path.
    2. Pieces of one physical row broken in the mask (dashes) are joined end to end: the ends must face each other,
       point the same way (within +-tol), lie on one line (lateral offset < half a spacing, i.e. closer to this row
       than to the next one) and the gap must be vineyard that no other line crosses.
    3. Every physical row is cut into units only where it bends by more than +-tol.  Directions are measured along
       the joined row, so short dashes do not add noise.
    Every unit is a dict with pts (ordered path, scale-f x/y), ang (local direction per point), mu (mean direction),
    length (drawn length in px at scale f) and sp (local row spacing, scale-f px).  cont_links are (unit_a, unit_b) pairs of consecutive units of the
    same physical row."""
    sp_s = sp * f
    sk = clean_skeleton(white, sp_s, f)
    vm_s = cv2.resize(vm, (sk.shape[1], sk.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    m_s = max(1, int(round(odd(31 * s) * f)))
    inner_s = cv2.erode(vm_s.astype(np.uint8), ellipse(2 * m_s + 1),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    sk_in = ((sk > 0) & inner_s).astype(np.uint8)

    # 1. ordered pieces of row line
    n_cc, cc = cv2.connectedComponents(sk_in, connectivity=8)
    ys_all, xs_all = np.nonzero(cc)
    order = np.argsort(cc[ys_all, xs_all], kind="stable")
    bounds = np.searchsorted(cc[ys_all, xs_all][order], np.arange(1, n_cc + 1))
    comps = []
    for c in range(1, n_cc):
        sel = order[bounds[c - 1]:bounds[c]]
        if len(sel) >= 3:
            P = np.column_stack([xs_all[sel], ys_all[sel]]).astype(float)
            comps.append(P[_order_path(P)])
    if not comps:
        return [], [], vm_s

    # 2. join the dashes of one row
    c_sp = np.array([sp_of(P) for P in comps])                   # local spacing of every piece
    E_pt, E_out = [], []
    for ci, P in enumerate(comps):
        n = len(P)
        kd = max(2, int(round(2 * c_sp[ci])))                    # end direction over up to 2 spacings of path
        for end, inner in ((P[0], P[min(kd, n - 1)]), (P[-1], P[max(n - 1 - kd, 0)])):
            d = end - inner
            E_pt.append(end); E_out.append(d / max(np.hypot(*d), 1e-9))
    E_pt, E_out = np.array(E_pt), np.array(E_out)
    E_c = np.repeat(np.arange(len(comps)), 2)

    # Lines a bridge may not cross: every piece, its ends extended over the few pixels junction breaking removed
    # where a row meets another line (otherwise a T-junction leaves a hole that rows "continue" through).
    hole = 4.0
    blk = np.zeros(vm_s.shape, np.float32)
    for ci, P in enumerate(comps):
        path = np.vstack([P[:1] + hole * E_out[2 * ci], P, P[-1:] + hole * E_out[2 * ci + 1]])
        cv2.polylines(blk, [np.round(path).astype(np.int32)], False, float(ci + 1), 1)
    blk = ndi.grey_dilation(blk, size=(3, 3)).astype(np.int32)

    cands = []
    for i, j in cKDTree(E_pt).query_pairs(12.0 * c_sp.max()):
        if E_c[i] == E_c[j]:
            continue
        spl = min(c_sp[E_c[i]], c_sp[E_c[j]])
        ai = np.degrees(np.arctan2(E_out[i][1], E_out[i][0]))
        aj = np.degrees(np.arctan2(-E_out[j][1], -E_out[j][0]))
        if abs(circ_dev(ai, aj)) > tol:                          # the two ends point the same way
            continue
        dv = E_pt[j] - E_pt[i]
        if dv @ E_out[i] < -0.25 * spl or -dv @ E_out[j] < -0.25 * spl:       # ends must face each other
            continue
        lat = max(abs(E_out[i][0] * dv[1] - E_out[i][1] * dv[0]), abs(E_out[j][0] * dv[1] - E_out[j][1] * dv[0]))
        if lat > 0.5 * spl:                                      # closer to another row's line than to this one
            continue
        gap = float(np.hypot(*dv))
        if gap > 12.0 * max(c_sp[E_c[i]], c_sp[E_c[j]]):
            continue
        if gap > 2.0:                                            # the gap must be vineyard, not crossed by a line
            ts = np.linspace(0.15, 0.85, max(5, int(np.ceil(gap / 2.0))))
            xs_ = np.clip(np.round(E_pt[i][0] + ts * dv[0]).astype(int), 0, vm_s.shape[1] - 1)
            ys_ = np.clip(np.round(E_pt[i][1] + ts * dv[1]).astype(int), 0, vm_s.shape[0] - 1)
            hit = blk[ys_, xs_]
            if not vm_s[ys_, xs_].all() or ((hit != 0) & (hit != E_c[i] + 1) & (hit != E_c[j] + 1)).any():
                continue
        cands.append((gap + 4.0 * lat, i, j))
    partner = np.full(len(E_pt), -1)
    uf = _UF(len(comps))
    for _, i, j in sorted(cands):                                # best bridges first, each end used once
        if partner[i] >= 0 or partner[j] >= 0 or not uf.union(E_c[i], E_c[j]):
            continue
        partner[i], partner[j] = j, i

    # chain the joined pieces into ordered physical rows
    rows, row_sp, seen = [], [], np.zeros(len(comps), bool)
    starts = [c for c in range(len(comps)) if partner[2 * c] < 0 or partner[2 * c + 1] < 0] + list(range(len(comps)))
    for c0 in starts:
        if seen[c0]:
            continue
        e_in = 2 * c0 if partner[2 * c0] < 0 else 2 * c0 + 1
        parts, sps, c = [], [], c0
        while c >= 0 and not seen[c]:
            seen[c] = True
            sps.append(c_sp[c])
            P = comps[c] if e_in == 2 * c else comps[c][::-1]
            parts.append(P)
            e_out = 2 * c + 1 if e_in == 2 * c else 2 * c
            nxt = partner[e_out]
            c, e_in = (nxt // 2, nxt) if nxt >= 0 else (-1, -1)
        rows.append(np.vstack(parts)); row_sp.append(float(np.median(sps)))

    # 3a. two rows touching at a corner are two rows: a planted row can bend gradually (a curved terrace) but cannot
    #     turn by more than 45 deg within one row spacing of its length (even a tight curve of radius 3 spacings turns
    #     only ~19 deg over that distance; an L where a row ends against another one turns ~90 deg).  Cut there.
    split_rows, split_sp = [], []
    for P, rsp in zip(rows, row_sp):
        k = max(2, int(round(0.5 * rsp)))                        # +-half a spacing = one spacing of path
        if len(P) > 2 * k:
            a = _path_angles(P, max(2, int(round(0.5 * rsp))))
            a_unw = a[0] + np.concatenate([[0.0], np.cumsum(circ_dev(a[1:], a[:-1]))])
            i = np.arange(len(P))
            turn = np.abs(a_unw[np.minimum(i + k, len(P) - 1)] - a_unw[np.maximum(i - k, 0)])
            sharp = turn > 45.0
            cuts = []
            if sharp.any():
                lab_, n_runs = ndi.label(sharp)
                cuts = sorted(int(np.argmax(np.where(lab_ == r, turn, -1))) for r in range(1, n_runs + 1))
            for s0, s1 in zip([0] + cuts, cuts + [len(P)]):
                if s1 - s0 >= 3:
                    split_rows.append(P[s0:s1]); split_sp.append(rsp)
        else:
            split_rows.append(P); split_sp.append(rsp)

    # 3b. cut each row into units where it bends beyond +-tol (the units of one row stay one row)
    units, cont = [], []
    for P, rsp in zip(split_rows, split_sp):
        k_dir = max(2, int(round(0.5 * rsp)))                    # local direction over ~1 row spacing of path
        min_len = max(3.0, min_row_len * rsp)
        a = _path_angles(P, k_dir)
        a_unw = a[0] + np.concatenate([[0.0], np.cumsum(circ_dev(a[1:], a[:-1]))])
        prev = None
        for s0, s1 in _bend_pieces(a_unw, tol, max(3, int(round(rsp)))):
            Q = P[s0:s1]
            if len(Q) < 2:
                continue
            step = np.hypot(*np.diff(Q, axis=0).T)
            length = float(step[step <= 1.5].sum())              # drawn length, gaps between dashes excluded
            if length < min_len:
                continue
            units.append(dict(pts=Q, ang=a[s0:s1], mu=circ_mean(a[s0:s1]), length=length, sp=rsp))
            if prev is not None:
                cont.append((prev, len(units) - 1))
            prev = len(units) - 1
    return units, cont, vm_s


def side_neighbours(units, vm_s, white_s=None):
    """For every row unit, the row unit first hit along its normal on each side.  The ray may run up to 2.6 local
    row spacings, so the next row is still found across one missing row (dead or removed vines), and only over
    vineyard ground: black pixels, or the white line of a row itself.  Any other white (a path, a track wider than
    a row line) stops it, so blocks separated by a path are not neighbours.  Returns {(a, b): array of distances}
    with a < b: for every ray that links a and b, the angle between the two rows AT the point where they face each
    other (local directions, so curved rows that run alongside each other differ by ~0).  Rays are cast every ~1/3
    spacing along each row."""
    H, W = vm_s.shape
    # every row is drawn as a continuous line, the bridged gaps between its dashes included: a ray must not slip
    # through a gap in one row and find a row further away as "the row beside it"
    lab = np.zeros((H, W), np.float32)
    for ui, u in enumerate(units):
        cv2.polylines(lab, [np.round(u["pts"]).astype(np.int32)], False, float(ui + 1), 1)
    lab = ndi.grey_dilation(lab, size=(3, 3)).astype(np.int32)    # no slipping through diagonal pixel steps
    ground = vm_s.copy()
    if white_s is not None and white_s.any():
        d_row = ndi.distance_transform_edt(lab == 0)                 # distance to the nearest row centre line
        half_w = ndi.distance_transform_edt(white_s)[lab > 0]        # half width of the row lines
        half_w = float(np.median(half_w)) if half_w.size else 1.0
        ground &= ~white_s | (d_row <= 1.5 * half_w + 1.0)
    P, N, own, lim, A = [], [], [], [], []
    for ui, u in enumerate(units):
        idx = np.arange(0, len(u["pts"]), max(1, int(round(u["sp"] / 3))))
        lim.append(np.full(len(idx), 2.6 * u["sp"]))
        a = np.radians(u["ang"][idx])
        A.append(u["ang"][idx])
        P.append(u["pts"][idx]); N.append(np.column_stack([-np.sin(a), np.cos(a)])); own.append(np.full(len(idx), ui + 1))
    P, N, own, lim, A = np.vstack(P), np.vstack(N), np.concatenate(own), np.concatenate(lim), np.concatenate(A)
    trees = {}                                                       # per unit: points -> local direction at the hit
    R = np.arange(1.0, lim.max(), 0.75)
    hits = {}
    for sgn in (1.0, -1.0):
        X = np.round(P[:, 0, None] + sgn * N[:, 0, None] * R[None, :]).astype(int)
        Y = np.round(P[:, 1, None] + sgn * N[:, 1, None] * R[None, :]).astype(int)
        inb = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        Xc, Yc = np.clip(X, 0, W - 1), np.clip(Y, 0, H - 1)
        L = np.where(inb, lab[Yc, Xc], 0)
        V = inb & ground[Yc, Xc]
        other = (L != 0) & (L != own[:, None]) & (R[None, :] <= lim[:, None])
        has = other.any(1)
        first = np.argmax(other, axis=1)
        outside = np.cumsum(~V, axis=1)[np.arange(len(P)), first] > 0
        ok = has & ~outside
        for i in np.where(ok)[0]:
            a, b = own[i] - 1, L[i, first[i]] - 1
            if b not in trees:
                trees[b] = cKDTree(units[b]["pts"])
            j = trees[b].query([X[i, first[i]], Y[i, first[i]]])[1]
            hits.setdefault((min(a, b), max(a, b)), []).append(abs(float(circ_dev(A[i], units[b]["ang"][j]))))
    return {k: np.array(v) for k, v in hits.items()}


def _wmedian(contacts):
    """Weighted median of [(value, weight), ...]."""
    c = sorted(contacts)
    w = np.cumsum([x[1] for x in c])
    return c[int(np.searchsorted(w, 0.5 * w[-1]))][0]


def group_rows(units, cont, side, tol):
    """Vineyards = groups of whole rows, cut where the orientation JUMPS between neighbouring rows (a seam).
    A row is never split: all pieces of one physical row (cont links) start in the same group.  Two groups lying
    side by side are compared along their whole common border: the local angle difference measured at every point
    where a row of one faces a row of the other; the median of that is the jump between the groups.  Groups are
    joined in order of increasing jump, as long as the jump is within +-tol.  So the rows of a vineyard are parallel
    to their neighbours within +-tol; a vineyard whose rows turn gradually (a fan, a curved field) stays one
    vineyard, and a cut runs along the border where the direction changes abruptly, between rows.  Because
    the closest groups are joined first and the jump is a median over the whole border, a single row piece of
    intermediate direction at a seam cannot join the blocks on either side of it.  Returns a group id per unit."""
    n = len(units)
    uf = _UF(n)
    for a, b in cont:
        uf.union(a, b)
    contacts, adj = {}, {}                                         # (root, root) -> [(angle difference, weight)]
    for (a, b), hits in side.items():
        if len(hits) < 2:
            continue
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            continue
        key = (min(ra, rb), max(ra, rb))
        contacts.setdefault(key, []).extend((float(d), 1) for d in hits)
        adj.setdefault(ra, set()).add(rb); adj.setdefault(rb, set()).add(ra)
    jump = {k: _wmedian(c) for k, c in contacts.items()}
    heap = [(j, k) for k, j in jump.items()]
    heapq.heapify(heap)
    while heap:
        j, key = heapq.heappop(heap)
        if j > tol:
            break
        if jump.get(key) != j:                                     # stale: one of the groups has changed since
            continue
        ra, rb = key
        uf.union(ra, rb)
        r, o = (ra, rb) if uf.find(ra) == ra else (rb, ra)          # r = surviving root, o = absorbed one
        del jump[key], contacts[key]
        adj[r].discard(o); adj[o].discard(r)
        for q in adj.pop(o):                                        # the absorbed group's borders become r's
            ko = (min(o, q), max(o, q)); kr = (min(r, q), max(r, q))
            contacts.setdefault(kr, []).extend(contacts.pop(ko)); jump.pop(ko, None)
            adj[q].discard(o); adj[q].add(r); adj[r].add(q)
        for q in adj[r]:
            kr = (min(r, q), max(r, q))
            jump[kr] = _wmedian(contacts[kr])
            heapq.heappush(heap, (jump[kr], kr))
    return np.array([uf.find(i) for i in range(n)])


def vine_rows(units, cont, side, tol):
    """Vine rows come in families: a line counts as a vine row only if some line directly beside it is parallel
    to it (within +-tol), or it is a piece of such a row.  A white line with no parallel neighbour - a path or the
    edge of a headland that rows end against - is not a row: it is not counted and does not own vineyard pixels."""
    uf = _UF(len(units))
    for a, b in cont:
        uf.union(a, b)
    ok_root = set()
    for (a, b), d in side.items():
        if len(d) >= 2 and np.median(d) <= tol:
            ok_root.update((uf.find(a), uf.find(b)))
    return np.array([uf.find(i) in ok_root for i in range(len(units))])


def region_map(units, cont, group, is_row, vm_s, min_region, min_width):
    """Every vineyard pixel joins the vineyard of its nearest vine row.  Disconnected crumbs of a vineyard and
    vineyards that are too small (area < min_region spacings^2) or too thin (inscribed radius < min_width spacings,
    using each vineyard's own row spacing) are merged into a neighbouring vineyard: the one whose rows run most nearly
    the same way, among those it shares at least one row spacing of border with (the one it touches most if it has
    no rows of its own).  Returns a label map at scale f (0 = outside)."""
    H, W = vm_s.shape
    if not is_row.any():
        is_row = np.ones(len(units), bool)
    _, gid = np.unique(group, return_inverse=True)
    seed = np.zeros((H, W), np.int32)
    for ui, u in enumerate(units):
        if is_row[ui]:
            seed[u["pts"][:, 1].astype(int), u["pts"][:, 0].astype(int)] = gid[ui] + 1
    idx = ndi.distance_transform_edt(seed == 0, return_distances=False, return_indices=True)
    L = np.where(vm_s, seed[idx[0], idx[1]], 0).astype(np.int32)

    # a vineyard is one connected area: separate pieces of a group become separate vineyards (they are then only
    # merged into a neighbour if they are too small, like any other vineyard)
    L2, nxt = np.zeros_like(L), 1
    for j, sl in enumerate(ndi.find_objects(L), 1):
        if sl is None:
            continue
        n, cc = cv2.connectedComponents((L[sl] == j).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            L2[sl][cc == k] = nxt; nxt += 1
    L = L2

    # spacing and orientation of every vineyard: length-weighted means over its rows (kept up to date when vineyards
    # merge; orientation as doubled-angle vector sums)
    wsp, wl, wc, ws = np.zeros(nxt + 1), np.zeros(nxt + 1), np.zeros(nxt + 1), np.zeros(nxt + 1)
    for ui, u in enumerate(units):
        if is_row[ui]:
            v = L[u["pts"][:, 1].astype(int), u["pts"][:, 0].astype(int)]
            v = v[v > 0]
            if len(v):
                j = int(np.bincount(v).argmax())
                wsp[j] += u["length"] * u["sp"]; wl[j] += u["length"]
                wc[j] += u["length"] * np.cos(np.radians(2 * u["mu"])); ws[j] += u["length"] * np.sin(np.radians(2 * u["mu"]))
    k3 = np.ones((3, 3), np.uint8)
    orient = lambda j: 0.5 * np.degrees(np.arctan2(ws[j], wc[j]))

    def too_small(j, sl):
        if wl[j] <= 0:                                           # no vine row of its own: not a vineyard
            return True
        sp_j = wsp[j] / wl[j]
        m = L[sl] == j
        if m.sum() < min_region * sp_j ** 2:
            return True
        return ndi.distance_transform_edt(np.pad(m, 1)).max() < min_width * sp_j

    while True:
        objs = ndi.find_objects(L)
        area = np.bincount(L.ravel(), minlength=len(objs) + 1)
        live = [j for j in range(1, len(objs) + 1) if objs[j - 1] is not None]
        if len(live) <= 1:
            break
        merged = False
        for j in sorted(live, key=lambda j: area[j]):
            sl = objs[j - 1]
            if not too_small(j, sl):
                continue
            y0, y1 = max(0, sl[0].start - 2), min(H, sl[0].stop + 2)
            x0, x1 = max(0, sl[1].start - 2), min(W, sl[1].stop + 2)
            sub = L[y0:y1, x0:x1]
            ring = (cv2.dilate((sub == j).astype(np.uint8), k3) > 0) & (sub != j) & (sub > 0)
            if not ring.any():
                continue
            nb, cnt = np.unique(sub[ring], return_counts=True)
            h = nb[np.argmax(cnt)]
            if wl[j] > 0:
                cand = [(abs(float(circ_dev(orient(q), orient(j)))) if wl[q] > 0 else 90.0, -c, q)
                        for q, c in zip(nb, cnt) if c >= wsp[j] / wl[j]]
                if cand:
                    h = min(cand)[2]
            L[L == j] = h
            wsp[h] += wsp[j]; wl[h] += wl[j]; wc[h] += wc[j]; ws[h] += ws[j]
            merged = True
            break
        if not merged:
            break

    # a row belongs to ONE vineyard: every row takes the vineyard most of its length lies in, and the pixels are
    # assigned again from the rows, so no boundary cuts through a row
    root = _UF(len(units))
    for a, b in cont:
        root.union(a, b)
    votes = {}
    for ui, u in enumerate(units):
        if is_row[ui]:
            v = L[u["pts"][:, 1].astype(int), u["pts"][:, 0].astype(int)]
            for lab_, cnt_ in zip(*np.unique(v[v > 0], return_counts=True)):
                key = (root.find(ui), int(lab_))
                votes[key] = votes.get(key, 0) + int(cnt_)
    row_lab = {}
    for (r, lab_), cnt_ in votes.items():
        if cnt_ > row_lab.get(r, (0, -1))[1]:
            row_lab[r] = (lab_, cnt_)
    seed = np.zeros((H, W), np.int32)
    for ui, u in enumerate(units):
        r = root.find(ui)
        if is_row[ui] and r in row_lab:
            seed[u["pts"][:, 1].astype(int), u["pts"][:, 0].astype(int)] = row_lab[r][0]
    if seed.any():
        idx = ndi.distance_transform_edt(seed == 0, return_distances=False, return_indices=True)
        L = np.where(vm_s, seed[idx[0], idx[1]], 0).astype(np.int32)
    return L


# ------------------------------------------------------------------ analysis of one mask
MIN_ANALYSIS_WIDTH = 2000     # masks narrower than this are upscaled so scaled parameters stay in their tuned regime


def analyse(mask_path, out_dir, metres_per_px=None, tol=5.0, min_region=12.0, min_width=1.5, min_row_len=0.25, quality=100):
    """Finds the vineyards of one mask, saves one mask image per vineyard (<stem>_<n>.jpg in out_dir/masks) and a
    labelled overview (<stem>_labeled.png in out_dir).  Returns one record (dict) per vineyard."""
    mask_path, out_dir = Path(mask_path), Path(out_dir)
    img_orig = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    H_orig, W_orig = img_orig.shape
    if W_orig < MIN_ANALYSIS_WIDTH:
        up = MIN_ANALYSIS_WIDTH / W_orig
        img = cv2.resize(img_orig, (MIN_ANALYSIS_WIDTH, int(round(H_orig * up))), interpolation=cv2.INTER_NEAREST)
    else:
        up, img = 1.0, img_orig
    H, W = img.shape
    s = W / 8000.0
    f = min(1.0, max(0.5, 0.4 / s))                               # rows are traced at reduced size for speed
    margin_cnt = max(5, odd(15 * s))
    _, bw = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)       # white = rows/background, black = vineyard
    regions = []
    for x0, y0, vm in find_vineyards(bw, s):
        crop = bw[y0:y0 + vm.shape[0], x0:x0 + vm.shape[1]]
        white, pts, tang = row_geometry(crop, vm, s, f)
        if len(pts) < 50:
            continue
        idx, vals = row_spacing_samples(white, pts, tang, s)
        if len(vals) < 50:
            continue
        sp_est = float(np.median(vals))
        sp_of = spacing_lookup(pts, idx, vals, f, sp_est)
        units, cont, vm_s = extract_rows(white, vm, sp_est, s, f, tol, min_row_len, sp_of)
        if not units:
            continue
        white_s = cv2.resize(white, (vm_s.shape[1], vm_s.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
        side = side_neighbours(units, vm_s, white_s)
        group = group_rows(units, cont, side, tol)
        is_row = vine_rows(units, cont, side, tol)
        L_s = region_map(units, cont, group, is_row, vm_s, min_region, min_width)
        lab_full = np.where(vm > 0, cv2.resize(L_s, (vm.shape[1], vm.shape[0]), interpolation=cv2.INTER_NEAREST), 0)

        # rows per vineyard: a unit belongs to the vineyard most of its points lie in; linked units are one row
        uf = _UF(len(units))
        for a, b in cont:
            uf.union(a, b)
        row_len = {}
        for ui, u in enumerate(units):
            if not is_row[ui]:
                continue
            v = L_s[u["pts"][:, 1].astype(int), u["pts"][:, 0].astype(int)]
            v = v[v > 0]
            if len(v):
                j = int(np.bincount(v).argmax())
                key = (j, uf.find(ui))
                row_len[key] = row_len.get(key, 0.0) + u["length"] / u["sp"]       # in row spacings

        seed_lab = lab_full[np.clip(pts[:, 1].astype(int), 0, vm.shape[0] - 1),
                            np.clip(pts[:, 0].astype(int), 0, vm.shape[1] - 1)]
        if is_row.any():                  # spacing / orientation are measured on vine rows only (not on paths)
            row_px = np.zeros(vm_s.shape, np.uint8)
            for ui, u in enumerate(units):
                if is_row[ui]:
                    row_px[u["pts"][:, 1].astype(int), u["pts"][:, 0].astype(int)] = 1
            row_px = cv2.dilate(row_px, np.ones((5, 5), np.uint8)) > 0
            on_row = row_px[np.clip((pts[:, 1] * f).astype(int), 0, row_px.shape[0] - 1),
                            np.clip((pts[:, 0] * f).astype(int), 0, row_px.shape[1] - 1)]
            seed_lab = np.where(on_row, seed_lab, 0)
        for j in np.unique(lab_full[vm > 0]):
            if j == 0:
                continue
            sel = seed_lab == j
            if sel.sum() < 30:
                continue
            v = vals[sel[idx]]
            if len(v) < 30:
                continue
            reg = (lab_full == j) & (vm > 0)
            sp_mean, sp_std, n_sp = trimmed_stats(v)
            ang = np.degrees(np.arctan2(tang[sel, 1], tang[sel, 0]))
            mu = circ_mean(ang); dev = circ_dev(ang, mu)
            ys, xs = np.where(reg)
            regions.append(dict(x0=x0, y0=y0, reg=reg, cx=float(xs.mean() + x0), cy=float(ys.mean() + y0),
                                mean_spacing_px=sp_mean, std_spacing_px=sp_std,
                                mean_orientation_deg=mu, std_orientation_deg=float(np.sqrt((dev ** 2).mean())),
                                pct_within_tol=float(100 * (np.abs(dev) <= tol).mean()),
                                num_rows=sum(1 for (jj, _), Lr in row_len.items() if jj == j and Lr >= min_row_len),
                                spacing_samples=n_sp))
    regions.sort(key=lambda r: (r["cx"], r["cy"]))                     # number the vineyards left to right

    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    vis = cv2.cvtColor(img_orig, cv2.COLOR_GRAY2BGR)
    s_orig = W_orig / 8000.0
    results = []
    for k, r in enumerate(regions, 1):
        name = f"{mask_path.stem}_{k}.jpg"
        canvas = np.zeros((H, W), np.uint8)
        h, w = r["reg"].shape
        canvas[r["y0"]:r["y0"] + h, r["x0"]:r["x0"] + w][r["reg"]] = 255
        if up != 1.0:
            canvas = cv2.resize(canvas, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_dir / "masks" / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])

        reg_orig = canvas > 0
        colour = cv2.cvtColor(np.uint8([[[int(k * 37) % 180, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        dark = reg_orig & (img_orig < 128)
        vis[dark] = (0.6 * vis[dark] + 0.4 * np.array(colour)).astype(np.uint8)
        cnts, _ = cv2.findContours(reg_orig.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), max(2, int(8 * s_orig)))
        ocx, ocy = int(round(r["cx"] / up)), int(round(r["cy"] / up))
        cv2.putText(vis, str(k), (ocx, ocy), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 8 * s_orig), (0, 160, 0),
                    max(2, int(18 * s_orig)))

        sp_mean_orig, sp_std_orig = r["mean_spacing_px"] / up, r["std_spacing_px"] / up
        rec = dict(mask=name, mean_spacing_px=round(sp_mean_orig, 2), std_spacing_px=round(sp_std_orig, 2))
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
                    help="a vineyard must be at least this wide, in row spacings (radius of the largest circle that "
                         "fits; default 1.5)")
    ap.add_argument("--min-row-len", type=float, default=0.25,
                    help="shortest row that counts, in row spacings (default 0.25)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("masks", nargs="*", default=["targets"], help="mask file(s) or folder(s) (default: targets)")
    add_region_args(ap)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    masks = [m for p in args.masks for m in list_masks(p)]
    print(f"{len(masks)} mask(s) found\n")
    csv_rows = []
    for mask_path in masks:
        print(f"=== {mask_path.name}", flush=True)
        res = analyse(mask_path, out, None, args.tol, args.min_region_area, args.min_region_width, args.min_row_len)
        print(f"Vineyards found: {len(res)}")
        for r in res:
            print_result(r)
            csv_rows.append(dict(image=mask_path.stem, **r))
        print(flush=True)
    if csv_rows:
        with open(out / "results.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            wr.writeheader(); wr.writerows(csv_rows)
        print(f"Saved {out / 'results.csv'}, one mask per vineyard in {out / 'masks'}/ and overview images in {out}/")


if __name__ == "__main__":
    main()
