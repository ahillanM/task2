"""
Vineyard analysis: number of vineyards, rows per vineyard and mean row spacing (metres).

Folder layout (names of the folders can be changed with --targets / --earth):

    targets/ binary masks         (black = vineyard, white = rows / background)   .png / .jpg
    earth/   Google Earth images  (the originals the masks were made from)        .png / .jpg

A mask and its Google Earth image are paired by file name WITHOUT the extension
(315.png <-> 315.jpg).  If no names match but both folders hold the same number of
files, they are paired in sorted order.

For every pair a window opens showing the bottom-right corner of the Google Earth
image; click the two ends of the scale bar.  Results are printed, saved to
results/results.csv and labelled images go to results/.

    python vineyard_analysis.py
    python vineyard_analysis.py --bar-m 10 --targets targets --earth earth --out results
"""
import argparse, csv, sys
from pathlib import Path
import cv2
import numpy as np

EXTS = {".png", ".jpg", ".jpeg"}


# ------------------------------------------------------------------ scale-bar picker
class BarPicker:
    """Large, zoomable view of the bottom-right corner of the Google Earth image.
    The image is padded below/right so a bar touching the border is fully visible."""

    def __init__(self, path, view_w=800, view_h=320, zoom=3, pad=40):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        self.h, self.w = img.shape[:2]
        self.padded = cv2.copyMakeBorder(img, 0, pad, 0, pad, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        self.view_w, self.view_h, self.zoom = min(view_w, self.w), min(view_h, self.h), zoom
        self.points = []                       # clicked points in ORIGINAL image pixels
        self.name = Path(path).name
        self._render_base()

    def _render_base(self):
        ph, pw = self.padded.shape[:2]
        self.x0, self.y0 = pw - self.view_w, ph - self.view_h
        crop = self.padded[self.y0:ph, self.x0:pw]
        self.base = cv2.resize(crop, None, fx=self.zoom, fy=self.zoom, interpolation=cv2.INTER_NEAREST)

    def _to_screen(self, p):
        return int((p[0] - self.x0) * self.zoom), int((p[1] - self.y0) * self.zoom)

    def on_mouse(self, event, cx, cy, flags=0, param=None):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 2:
            self.points.append((self.x0 + cx / self.zoom, self.y0 + cy / self.zoom))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()

    def length_px(self):
        (x1, y1), (x2, y2) = self.points
        return float(np.hypot(x2 - x1, y2 - y1))

    def run(self):
        win = f"{self.name}: click LEFT end then RIGHT end of scale bar"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        fh, fw = self.base.shape[:2]
        sc = min(1.0, 1500 / fw)                       # open at a size that fits most screens; window is resizable
        cv2.resizeWindow(win, int(fw * sc), int(fh * sc))
        cv2.setMouseCallback(win, self.on_mouse)
        help1 = "left-click: set point | right-click: undo | +/- : zoom | Enter: accept | Esc: quit"
        while True:
            frame = self.base.copy()
            cv2.putText(frame, help1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            for p in self.points:
                cv2.drawMarker(frame, self._to_screen(p), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
            if len(self.points) == 2:
                cv2.line(frame, self._to_screen(self.points[0]), self._to_screen(self.points[1]), (0, 0, 255), 1)
                cv2.putText(frame, f"{self.length_px():.1f} px  -> press Enter", (8, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win, frame)
            k = cv2.waitKey(30) & 0xFF
            if k == 27:
                cv2.destroyAllWindows(); sys.exit("Cancelled.")
            if k in (ord('+'), ord('=')) and self.zoom < 10:
                self.zoom += 1; self._render_base()
            if k in (ord('-'), ord('_')) and self.zoom > 2:
                self.zoom -= 1; self._render_base()
            if k in (13, 10, 32) and len(self.points) == 2:
                cv2.destroyAllWindows()
                return self.length_px()


# ------------------------------------------------------------------ pairing
def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)

def pair_files(mask_dir, earth_dir):
    masks, earths = list_images(mask_dir), list_images(earth_dir)
    by_stem = {p.stem.lower(): p for p in earths}
    pairs = [(m, by_stem[m.stem.lower()]) for m in masks if m.stem.lower() in by_stem]
    if pairs:
        for m in masks:
            if m.stem.lower() not in by_stem:
                print(f"! No Google Earth image named '{m.stem}.*' in {earth_dir} -> skipped {m.name}")
        return pairs
    if masks and len(masks) == len(earths):
        print("! File names do not match; pairing the two folders in sorted order:")
        for m, e in zip(masks, earths):
            print(f"    {m.name}  <->  {e.name}")
        return list(zip(masks, earths))
    sys.exit(f"Could not pair files: {len(masks)} masks in '{mask_dir}', {len(earths)} images in '{earth_dir}'.")


# ------------------------------------------------------------------ analysis of one mask
def odd(v):
    v = max(3, int(round(v)))
    return v if v % 2 else v + 1

def analyse(mask_path, metres_per_px, out_png):
    img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    s = img.shape[1] / 8000.0                     # parameters below were tuned on an 8000 px wide mask
    k_close = odd(31 * s)
    min_area = 50000 * s * s
    min_row_len = 150 * s

    _, bw = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)       # white = rows/background, black = vineyard
    black = (bw == 0).astype(np.uint8)
    mask = cv2.morphologyEx(black, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > min_area]
    ids.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])            # left -> right

    rows_white = (bw == 255).astype(np.uint8)
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    results = []
    for k, i in enumerate(ids, 1):
        vm = (labels == i).astype(np.uint8)
        # erode with a 0 border so the image-border strip (white pixels along the image edge) is removed;
        # otherwise rows that run off the image get joined into one blob
        inner = cv2.erode(vm, np.ones((k_close, k_close), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rows = rows_white * inner

        # row orientation from the individual row segments.
        # A line's direction is only defined modulo 180 deg, so average the DOUBLED angle (circular mean);
        # a plain median breaks for steep rows (e.g. -57 deg and +123 deg are the same direction).
        nr, rl, rs, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)
        vecs = []
        for j in range(1, nr):
            if max(rs[j, cv2.CC_STAT_WIDTH], rs[j, cv2.CC_STAT_HEIGHT]) > min_row_len:
                ys, xs = np.where(rl == j)
                vx, vy, _, _ = cv2.fitLine(np.column_stack([xs, ys]).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                a2 = 2 * np.arctan2(vy, vx)
                vecs.append((np.cos(a2), np.sin(a2)))
        if not vecs:
            print(f"   vineyard {k}: no usable rows found, skipped"); continue
        mc, ms = np.median(vecs, axis=0)
        theta = 0.5 * np.arctan2(ms, mc)                     # in (-90, 90] degrees
        # rotate so rows are horizontal, count white runs along vertical scan lines
        x0, y0, w, h = stats[i, :4]
        pad = 50
        sub_rows = np.pad(rows[y0:y0 + h, x0:x0 + w], pad)
        sub_vm = np.pad(vm[y0:y0 + h, x0:x0 + w], pad)
        H, W = sub_rows.shape
        M = cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(theta), 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nW, nH = int(H * sin + W * cos), int(H * cos + W * sin)
        M[0, 2] += nW / 2 - W / 2; M[1, 2] += nH / 2 - H / 2
        rr = cv2.warpAffine(sub_rows, M, (nW, nH), flags=cv2.INTER_NEAREST)
        rv = cv2.warpAffine(sub_vm, M, (nW, nH), flags=cv2.INTER_NEAREST)
        counts, spacings = [], []
        for x in range(0, nW, max(1, int(10 * s))):
            if rv[:, x].sum() < 200 * s: continue
            col = rr[:, x].astype(int)
            d = np.diff(np.concatenate([[0], col, [0]]))
            centres = (np.where(d == 1)[0] + np.where(d == -1)[0] - 1) / 2
            if len(centres) > 3:
                counts.append(len(centres)); spacings.append(np.diff(centres).mean())
        if not counts:
            print(f"   vineyard {k}: could not measure rows, skipped"); continue
        spacing_px = float(np.median(spacings))
        rows_scanline = int(np.percentile(counts, 95))      # cross-check only: undercounts short / staggered rows

        # Main row count: after rotation every row is a (roughly) horizontal segment. Take the segments, then merge
        # pieces that sit at the same height (one row broken in two) by clustering their y-centres.
        nc, _, cs, cc = cv2.connectedComponentsWithStats(rr, connectivity=8)
        ys = np.sort([cc[j][1] for j in range(1, nc) if cs[j, cv2.CC_STAT_AREA] > 150 * s * s])
        n_rows = int(1 + (np.diff(ys) > 0.5 * spacing_px).sum()) if len(ys) else 0
        results.append(dict(vineyard=k, rows=n_rows, rows_scanline=rows_scanline,
                            angle_deg=round(float(np.degrees(theta)), 1),
                            spacing_px=round(spacing_px, 2), spacing_m=round(spacing_px * metres_per_px, 3)))

        cnts, _ = cv2.findContours(vm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), max(2, int(15 * s)))
        cv2.putText(vis, str(k), (x0 + w // 2, y0 + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    12 * s, (0, 255, 0), max(2, int(25 * s)))
    cv2.imwrite(str(out_png), vis)
    return results


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", "--masks", dest="targets", default="targets", help="folder with the masks (default: targets)")
    ap.add_argument("--earth", default="earth", help="folder with the Google Earth images (default: earth)")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--bar-m", type=float, default=10.0, help="scale-bar label in metres (default 10)")
    ap.add_argument("--bar-px", type=float, help="bar length in Google Earth image px; skips the click window (single pair only)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pairs = pair_files(args.targets, args.earth)
    print(f"{len(pairs)} mask/image pair(s) found\n")

    csv_rows = []
    for mask_path, earth_path in pairs:
        print(f"=== {mask_path.name}  +  {earth_path.name}")
        bar_px = args.bar_px if args.bar_px else BarPicker(earth_path).run()
        earth_w = cv2.imread(str(earth_path)).shape[1]
        mask_w = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE).shape[1]
        mpp = args.bar_m / (bar_px * mask_w / earth_w)              # metres per MASK pixel
        print(f"Scale bar: {bar_px:.1f} px = {args.bar_m:g} m  ->  {mpp:.4f} m per mask pixel")

        res = analyse(mask_path, mpp, out / f"{mask_path.stem}_labeled.png")
        print(f"Vineyards found: {len(res)}")
        for r in res:
            note = f"   (scan-line check: {r['rows_scanline']})" if abs(r['rows'] - r['rows_scanline']) > 2 else ""
            print(f"  Vineyard {r['vineyard']}: rows ≈ {r['rows']}, row angle {r['angle_deg']}°, "
                  f"spacing {r['spacing_px']} px = {r['spacing_m']} m{note}")
            csv_rows.append(dict(image=mask_path.stem, bar_px=round(bar_px, 1), bar_m=args.bar_m, **r))
        print(f"  Total rows ≈ {sum(r['rows'] for r in res)}\n")

    if csv_rows:
        with open(out / "results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            wr.writeheader(); wr.writerows(csv_rows)
        print(f"Saved {out / 'results.csv'} and labelled images in {out}/")

if __name__ == "__main__":
    main()