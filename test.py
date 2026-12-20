"""
Verification of the vineyard analysis on SYNTHETIC masks (masks I draw myself, so the correct answer is known).

Every test builds a mask (black vineyard, white row lines, white background), runs the same code as for the real
masks (vineyard_analysis_px.analyse) and compares the result with the truth.

    1  parallel rows, several spacings and angles   -> 1 vineyard; spacing, orientation, row count exact
    2  wobbly rows with 40 % of the rows broken      -> same checks (a broken row must count once)
    3  rows with alternating spacing 60 / 72 px      -> mean spacing 66, std spacing 6
    4  fan of rows with angles uniform in +-4 deg    -> 1 vineyard; mean 0, std orientation 8/sqrt(12) = 2.31
   4b  fan of +-12 deg, turning smoothly (0.4 deg from row to row, no seam)
                                                     -> 1 vineyard, every row counted once
    5  ONE connected block, left half rows at 0 deg, right half at 35 deg
                                                     -> split into 2 vineyards, masks do not overlap, each correct
   5b  one block, rows 0 deg | 9 deg (image 55 case) -> 2 vineyards split at the seam
   5c  one block, rows 0 deg | 6 deg (image 107 case) -> 2 vineyards (jump just above tol 5)
   5d  one block, rows 0 deg | 3 deg                  -> 1 vineyard (jump within tol)
    7  parallel rows with one row missing           -> 1 vineyard, every remaining row counted
    6  concentric arcs (rows turn through 330 deg)   -> every arc stays one row, counted once; spacing correct

Run (vineyard_analysis_px.py must be in the same folder):    python verify_method.py
"""
import contextlib, io, tempfile
from pathlib import Path
import cv2
import numpy as np
import vineyard_analysis_px as va

W, H = 8000, 5000            # same width the analysis parameters were tuned for; tall enough that tilted blocks fit
THICK = 9                    # row line thickness in px (as in the real masks)
LEN, HEI = 4200, 2200        # block size (px)


def block_mask(angle_deg):
    """White canvas with a rotated black rectangle. Returns (img, centre, along-row unit vector, across-row unit vector)."""
    a = np.radians(angle_deg)
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([W / 2, H / 2])
    corners = [c + sx * d * LEN / 2 + sy * n * HEI / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    img = np.full((H, W), 255, np.uint8)
    cv2.fillPoly(img, [np.round(corners).astype(np.int32)], 0)
    return img, c, d, n


def parallel_mask(spacing, angle_deg, wobble=0.0, break_frac=0.0, seed=0, gaps=None, fan_deg=0.0):
    """Rotated black block with white rows. Returns (mask, true_row_count).
    gaps=(g1, g2): alternate the distance between rows; fan_deg: row angles spread uniformly over +-fan_deg/2."""
    rng = np.random.RandomState(seed)
    img, c, d0, n0 = block_mask(angle_deg)
    if gaps:
        offsets, o = [], -HEI / 2 + 40
        for i in range(10000):
            if o > HEI / 2 - 40: break
            offsets.append(o); o += gaps[i % 2]
    else:
        k = int((HEI - 80) // spacing) + 1
        offsets = [(i - (k - 1) / 2) * spacing for i in range(k)]
    angs = np.linspace(-fan_deg / 2, fan_deg / 2, len(offsets)) if fan_deg else np.zeros(len(offsets))
    for o, da in zip(offsets, angs):
        a = np.radians(angle_deg + da)
        d = np.array([np.cos(a), np.sin(a)])
        t = np.arange(-LEN / 2 + 40, LEN / 2 - 40 + 1, 100.0)
        wob = rng.normal(0, wobble, len(t)) if wobble else np.zeros(len(t))
        pts = np.array([c + tt * d + (o + w) * n0 for tt, w in zip(t, wob)])
        pieces = [(0, len(pts))]
        if break_frac and rng.rand() < break_frac:                   # cut a gap of ~130 px into this row
            g = rng.randint(5, len(pts) - 7)
            pieces = [(0, g), (g + 2, len(pts))]
        for s0, s1 in pieces:
            cv2.polylines(img, [np.round(pts[s0:s1]).astype(np.int32)], False, 255, THICK)
    return img, len(offsets)


def two_zone_mask(spacing=66.0, ang_left=0.0, ang_right=35.0):
    """One connected black block; rows run at ang_left in its left half and at ang_right in its right half."""
    img, c, _, _ = block_mask(0)
    inside = (img == 0)
    inner = cv2.erode(inside.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0       # keep rows 40 px away from the edge
    xs = np.arange(W)[None, :]
    for ang, half in ((ang_left, xs < c[0] - 40), (ang_right, xs > c[0] + 40)):
        layer = np.zeros((H, W), np.uint8)
        a = np.radians(ang)
        d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        for o in np.arange(-4000, 4000, spacing):
            p0, p1 = c + o * n - 6000 * d, c + o * n + 6000 * d
            cv2.line(layer, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), 255, THICK)
        img[(layer > 0) & inner & half] = 255
    return img


def arcs_mask(spacing):
    """Black square with concentric white ARCS (330 deg each); a 30 deg gap keeps the black area connected."""
    img = np.full((H, W), 255, np.uint8)
    cx, cy, half = W // 2, H // 2, 1700
    cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), 0, -1)
    for r in [spacing * k for k in range(3, 1000) if spacing * k + THICK <= half - 150]:
        cv2.ellipse(img, (cx, cy), (int(round(r)),) * 2, 0, 0, 330, 255, THICK)
    return img


def analyse_quiet(img, name, tmp):
    p = tmp / f"{name}.png"
    cv2.imwrite(str(p), img)
    with contextlib.redirect_stdout(io.StringIO()):
        res = va.analyse(p, tmp / "out")
    return res


def load_mask(tmp, rec):
    return cv2.imread(str(tmp / "out" / "masks" / rec["mask"]), 0) > 127


def ang_err(a, b):
    return ((a - b + 90) % 180) - 90


results = []
def report(name, ok, detail):
    results.append((name, ok))
    print(f"{name:40s} {detail}   {'PASS' if ok else 'FAIL'}")


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)

        # 1 + 2: parallel / wobbly+broken rows: one vineyard, spacing / orientation / row count
        cases = [(f"parallel sp={sp} ang={ang}", *parallel_mask(sp, ang), sp, ang) for sp in (40, 66, 90.5) for ang in (0, -35, 80)]
        cases += [("wobbly + 40% broken rows, sp=66", *parallel_mask(66, 12, wobble=1.0, break_frac=0.4, seed=3), 66, 12),
                  ("wobbly + 40% broken rows, sp=50", *parallel_mask(50, -25, wobble=1.0, break_frac=0.4, seed=5), 50, -25)]
        for name, img, n_true, sp, ang in cases:
            res = analyse_quiet(img, name.replace(" ", "_").replace("%", "pc"), tmp)
            if len(res) != 1:
                report(name, False, f"expected 1 vineyard, found {len(res)}"); continue
            r = res[0]
            e_sp = 100 * (r["mean_spacing_px"] - sp) / sp
            e_an = ang_err(r["mean_orientation_deg"], ang)
            ok = abs(e_sp) <= 1.5 and abs(e_an) <= 0.5 and r["num_rows"] == n_true
            report(name, ok, f"spacing {sp:5.1f} -> {r['mean_spacing_px']:6.2f} ({e_sp:+.2f}%)  orient {ang:6.1f} -> {r['mean_orientation_deg']:6.1f} ({e_an:+.2f})  rows {n_true} -> {r['num_rows']}")

        # 3: standard deviation of spacing
        img, _ = parallel_mask(66, 15, gaps=(60, 72))
        res = analyse_quiet(img, "std_spacing", tmp)
        r = res[0] if len(res) == 1 else None
        ok = r is not None and abs(r["mean_spacing_px"] - 66) <= 1.0 and abs(r["std_spacing_px"] - 6.0) <= 0.7
        report("alternating spacing 60/72 (std 6)", ok, f"mean 66 -> {r['mean_spacing_px']}, std 6.0 -> {r['std_spacing_px']}" if r else f"{len(res)} vineyards")

        # 4: standard deviation of orientation (fan, angles uniform in +-4 deg, inside tol 5: std = 8/sqrt(12))
        img, _ = parallel_mask(66, 0, fan_deg=8.0)
        res = analyse_quiet(img, "fan", tmp)
        r = res[0] if len(res) == 1 else None
        truth = 8 / np.sqrt(12)
        ok = r is not None and abs(r["mean_orientation_deg"]) <= 0.7 and abs(r["std_orientation_deg"] - truth) <= 0.7
        report("fan +-4 deg (std 2.31)", ok, f"mean 0 -> {r['mean_orientation_deg']}, std {truth:.2f} -> {r['std_orientation_deg']}" if r else f"{len(res)} vineyards")

        # 4b: a fan wider than the tolerance (+-12 deg) that turns SMOOTHLY: neighbouring rows differ by 0.7 deg, there
        #     is no seam, so it is one vineyard (vineyards are cut where the direction jumps, not where it drifts)
        img, n_true = parallel_mask(66, 0, fan_deg=24.0)
        res = analyse_quiet(img, "wide_fan", tmp)
        n_rows = sum(r["num_rows"] for r in res)
        ok = len(res) == 1 and n_rows == n_true and abs(ang_err(res[0]["mean_orientation_deg"], 0)) <= 1.0
        report("smooth fan +-12 deg (no seam)", ok, f"{len(res)} vineyards, rows {n_true} -> {n_rows} (summed), "
               f"orient {[r['mean_orientation_deg'] for r in res]}")

        # 5: one connected block with two orientation zones -> two vineyards
        img = two_zone_mask()
        res = analyse_quiet(img, "two_zones", tmp)
        ok, detail = False, f"{len(res)} vineyards"
        if len(res) == 2:
            L, R = sorted(res, key=lambda r: r["mean_orientation_deg"])
            mL, mR = load_mask(tmp, L), load_mask(tmp, R)
            xL, xR = np.where(mL.any(0))[0], np.where(mR.any(0))[0]
            overlap = int((mL & mR).sum())
            ok = (abs(ang_err(L["mean_orientation_deg"], 0)) <= 1.0 and abs(ang_err(R["mean_orientation_deg"], 35)) <= 1.0
                  and abs(L["mean_spacing_px"] - 66) <= 1.5 and abs(R["mean_spacing_px"] - 66) <= 1.5
                  and overlap == 0 and xL.max() <= W / 2 + 250 and xR.min() >= W / 2 - 250)
            detail = (f"orient 0 -> {L['mean_orientation_deg']}, 35 -> {R['mean_orientation_deg']} | spacing 66 -> "
                      f"{L['mean_spacing_px']}, {R['mean_spacing_px']} | mask overlap {overlap} px | boundary x: left ends {xL.max()}, right starts {xR.min()} (block centre {W // 2})")
        report("two orientation zones in one block", ok, detail)

        # 5b: like image 55: two blocks meet at a seam where the orientation jumps by only 9 deg, so ALL rows together
        #     would still fit +-tol.  The rows of one block end at the seam and do not continue into the other block.
        img = two_zone_mask(ang_left=0.0, ang_right=9.0)
        res = analyse_quiet(img, "seam_9deg", tmp)
        ok, detail = False, f"{len(res)} vineyards"
        if len(res) == 2:
            L, R = sorted(res, key=lambda r: r["mean_orientation_deg"])
            mL, mR = load_mask(tmp, L), load_mask(tmp, R)
            xL, xR = np.where(mL.any(0))[0], np.where(mR.any(0))[0]
            ok = (abs(ang_err(L["mean_orientation_deg"], 0)) <= 1.0 and abs(ang_err(R["mean_orientation_deg"], 9)) <= 1.0
                  and xL.max() <= W / 2 + 250 and xR.min() >= W / 2 - 250)
            detail = f"orient 0 -> {L['mean_orientation_deg']}, 9 -> {R['mean_orientation_deg']} | boundary x: left ends {xL.max()}, right starts {xR.min()}"
        report("9 deg seam in one block (image 55 case)", ok, detail)

        # 5c / 5d: a seam just above the tolerance splits, one within it does not
        for ang, want in ((6.0, 2), (3.0, 1)):
            res = analyse_quiet(two_zone_mask(ang_left=0.0, ang_right=ang), f"seam_{ang:g}deg", tmp)
            ok = len(res) == want
            if ok and want == 2:
                L, R = sorted(res, key=lambda r: r["mean_orientation_deg"])
                ok = abs(ang_err(L["mean_orientation_deg"], 0)) <= 1.0 and abs(ang_err(R["mean_orientation_deg"], ang)) <= 1.0
            report(f"{ang:g} deg seam -> {want} vineyard(s)", ok,
                   f"{len(res)} vineyards, orient {[r['mean_orientation_deg'] for r in res]}")

        # 7: one row missing (dead vines): still one vineyard, the rows on both sides of the gap are neighbours
        img, n_true = parallel_mask(66, 0)
        col = img[:, W // 2] > 127
        runs = np.flatnonzero(np.diff(col.astype(np.int8)) == 1)          # top edge of every white run in the column
        y_mid = runs[len(runs) // 2]
        img[y_mid - 20:y_mid + THICK + 20, W // 2 - LEN // 2 + 30:W // 2 + LEN // 2 - 30] = 0
        res = analyse_quiet(img, "missing_row", tmp)
        n_rows = sum(r["num_rows"] for r in res)
        report("one row missing", len(res) == 1 and n_rows == n_true - 1, f"{len(res)} vineyards, rows {n_true - 1} -> {n_rows}")

        # 6: concentric arcs: every arc is ONE row (a row is never cut between vineyards), so every arc is counted
        #    exactly once over all vineyards; spacing still right
        for sp in (60, 80):
            res = analyse_quiet(arcs_mask(sp), f"arcs{sp}", tmp)
            n_arcs = len([k for k in range(3, 1000) if sp * k + THICK <= 1700 - 150])
            n_rows = sum(r["num_rows"] for r in res)
            w = np.array([r["spacing_samples"] for r in res], float)
            m = np.average([r["mean_spacing_px"] for r in res], weights=w) if len(res) else float("nan")
            ok = len(res) >= 1 and n_rows == n_arcs and abs(m - sp) / sp <= 0.015
            report(f"concentric arcs sp={sp}", ok, f"{len(res)} vineyards, rows {n_arcs} -> {n_rows} (summed), "
                   f"spacing {sp} -> {m:.2f} (sample-weighted)")

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} tests passed")
    for nm, ok in results:
        if not ok:
            print("  check:", nm)


if __name__ == "__main__":
    main()