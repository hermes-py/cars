"""Pist modeli.

Eski surum tek bir kapali halkaydi. Bu surumde pist, birden cok "cizgi"den
(stroke) olusur:

  - Ilk kapali cizgi ANA devredir (baslangic/bitis cizgisi onun uzerindedir).
  - Sonraki cizgiler ana devreye ya da birbirine KAVSAK ile baglanir
    (ayrilan/birlesen yollar), ya da hicbir yere baglanmaz (CIKMAZ SOKAK).
  - Iki yol birbirini keserse ve orada kavsak yoksa, SONRA gelen yol
    USTTEN gecer (koprulu kavsak). Ust ve alt yolun duvarlari farkli
    katmandadir; arac sadece kendi katmanindaki duvarlari gorur, boylece
    alttan gecerken ustteki yol onu sasirtmaz.

Yapay zekanin ilerlemesi artik "kacinci checkpoint" ile degil, ROTA GRAFIGI
uzerinden "bitise kalan mesafe" ile olculur. Boylece:
  - Cikmaz sokaga giren arac odul kazanmaz (kalan mesafesi artar),
  - Ayrilan yollarda kisa olan yol daha hizli odul kazandirir.
"""

import heapq
import math
import random
import pygame

SAMPLE_SPACING = 24.0      # merkez cizgi ornekleme araligi (px)
SNAP_RADIUS = 48.0         # bu mesafedeki uc noktalar kavsak olur
LOOKAHEAD_SAMPLES = 4      # YSA'ya verilen "ileri bak" mesafesi (~100px)


# ----------------------------------------------------------------------
# Temel geometri
# ----------------------------------------------------------------------
def _cross_params(p1, p2, p3, p4):
    """Iki dogru parcasinin kesisim parametreleri (ua, ub) ya da None."""
    x1, y1 = p1[0], p1[1]
    x2, y2 = p2[0], p2[1]
    x3, y3 = p3[0], p3[1]
    x4, y4 = p4[0], p4[1]
    dx, dy = x2 - x1, y2 - y1
    den = (y4 - y3) * dx - (x4 - x3) * dy
    if den == 0:
        return None
    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / den
    ub = (dx * (y1 - y3) - dy * (x1 - x3)) / den
    return ua, ub


def line_intersection(p1, p2, p3, p4):
    """Kesisim varsa p1'den kesisim noktasina mesafe, yoksa None."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return None
    ua, ub = r
    if 0 <= ua <= 1 and 0 <= ub <= 1:
        return ua * math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return None


def segments_intersect(p1, p2, p3, p4):
    """Sadece kesisip kesismedigi (mesafe hesabi yok, daha hizli)."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return False
    ua, ub = r
    return 0 <= ua <= 1 and 0 <= ub <= 1


def _seg_cross_strict(p1, p2, p3, p4):
    """Uc noktalari haric kesisim (komsu segmentler yanlis pozitif vermesin)."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return False
    ua, ub = r
    return 0.0 < ua < 1.0 and 0.0 < ub < 1.0


def _seg_cross_half_open(p1, p2, p3, p4):
    """Kopru tespiti icin kesisim: [0, 1) yari-acik aralik.
    Kesisim tam bir ORNEK NOKTASINDA olursa (ua=1 ve bir sonraki segmentte ua=0)
    sikı aralik ikisini de kacirir; yari-acik aralik onu TAM BIR kez yakalar."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return False
    ua, ub = r
    return 0.0 <= ua < 1.0 and 0.0 <= ub < 1.0


def _point_seg_dist(px, py, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - a[0], py - a[1])
    f = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / l2))
    return math.hypot(px - (a[0] + f * dx), py - (a[1] + f * dy))


def closed_or_next(st, i, n):
    """Bu ornekten sonraki segment var mi (kapali yolda hep, acik yolda son ornek haric)?"""
    return st["closed"] or i < n - 1


# ----------------------------------------------------------------------
# Uzamsal izgara
# ----------------------------------------------------------------------
class WallGrid:
    """Duvar segmentlerini hucrelere boler; sorgu sadece ilgili hucrelere bakar.
    Duvarlar (p1, p2, layer) uclusudur."""

    def __init__(self, walls, cell=50):
        self.cell = cell
        self.grid = {}
        for w in walls:
            for c in self._cells(w[0], w[1]):
                self.grid.setdefault(c, []).append(w)

    def _cells(self, p1, p2):
        c = self.cell
        x0, y0 = p1[0], p1[1]
        x1, y1 = p2[0], p2[1]
        cx, cy = int(x0 // c), int(y0 // c)
        ex, ey = int(x1 // c), int(y1 // c)
        cells = [(cx, cy)]
        if (cx, cy) == (ex, ey):
            return cells

        dx, dy = x1 - x0, y1 - y0
        step_x = 1 if dx > 0 else -1
        step_y = 1 if dy > 0 else -1
        if dx != 0:
            t_max_x = ((cx + (1 if dx > 0 else 0)) * c - x0) / dx
            t_delta_x = c / abs(dx)
        else:
            t_max_x = t_delta_x = float("inf")
        if dy != 0:
            t_max_y = ((cy + (1 if dy > 0 else 0)) * c - y0) / dy
            t_delta_y = c / abs(dy)
        else:
            t_max_y = t_delta_y = float("inf")

        for _ in range(abs(ex - cx) + abs(ey - cy) + 2):
            if t_max_x < t_max_y:
                cx += step_x
                t_max_x += t_delta_x
            else:
                cy += step_y
                t_max_y += t_delta_y
            cells.append((cx, cy))
            if (cx, cy) == (ex, ey):
                break
        return cells

    def near(self, x, y, r):
        """(x, y) noktasinin r yaricapli cevresindeki hucrelerde bulunan duvarlar."""
        c = self.cell
        seen = {}
        for gx in range(int((x - r) // c), int((x + r) // c) + 1):
            for gy in range(int((y - r) // c), int((y + r) // c) + 1):
                for w in self.grid.get((gx, gy), ()):
                    seen[id(w)] = w
        return seen.values()

    def query(self, p1, p2):
        cells = self._cells(p1, p2)
        if len(cells) == 1:
            return self.grid.get(cells[0], ())
        seen = {}
        for c in cells:
            for w in self.grid.get(c, ()):
                seen[id(w)] = w
        return seen.values()


# ----------------------------------------------------------------------
# Rota alani: konumdan "bitise kalan mesafe" ve yol yonu sorgusu
# ----------------------------------------------------------------------
class RouteField:
    """Merkez cizgi orneklerini izgaraya koyar; bir konum icin en yakin
    ornegi bulur. Ornekler: (x, y, tangent_x, tangent_y, dist_to_goal,
    layer, stroke_id, idx)."""

    JUMP_PENALTY = 200.0  # baska bir yola/noktaya atlamanin maliyeti (px^2, ~14px)
    STICK_GAP = 10        # 'yakin' sayilan indeks farki
    # Baska KATMANDAKI (kopru ustu/alti) ornege gecmenin maliyeti (px^2 = 100 px).
    # Yolun icindeki hicbir konum (yari genislik <= ~46 px) bu esigi gecemez, yani arac
    # katmani sadece KENDI yolu boyunca (rampada) degistirebilir; alt yoldayken kesisimdeki
    # ust yolun merkez cizgisine 'isinlanamaz'. Yolun 100 px'ten uzagina cikarsa (kazayla
    # baska yola gecmis) yine de bulunabilir.
    LAYER_PENALTY = 10000.0

    def __init__(self, samples, stroke_info=None, cell=70):
        self.samples = samples
        self.cell = cell
        self.info = stroke_info or {}      # sid -> (uzunluk, kapali_mi)
        self.grid = {}
        self.by_key = {}                   # (yol id, idx) -> ornek (katman sorgusu icin)
        for s in samples:
            key = (int(s[0] // cell), int(s[1] // cell))
            self.grid.setdefault(key, []).append(s)
            self.by_key[(s[6], s[7])] = s

    def nearest(self, x, y, heading_rad=None, prev=None, radius=2):
        """En yakin ornek.

        prev=(stroke_id, idx): arac onceki adimda hangi yolun hangi noktasindaysa
        o yolun yakin orneklerine YAPISIR. Boylece kopru kesisiminde alttaki yolda
        giden arac ustteki yola atlayip karismaz.
        heading: prev yoksa (ilk adim), aracin yonune uyan yol tercih edilir."""
        c = self.cell
        cx, cy = int(x // c), int(y // c)
        best = None
        best_score = 1e18
        hx = hy = None
        if heading_rad is not None:
            hx, hy = math.cos(heading_rad), math.sin(heading_rad)
        prev_layer = None
        if prev is not None:
            ps = self.by_key.get((prev[0], prev[1]))
            if ps is not None:
                prev_layer = ps[5]
        for gx in range(cx - radius, cx + radius + 1):
            for gy in range(cy - radius, cy + radius + 1):
                for s in self.grid.get((gx, gy), ()):
                    score = (s[0] - x) ** 2 + (s[1] - y) ** 2
                    if prev is not None:
                        sticky = False
                        if s[6] == prev[0]:
                            gap = abs(s[7] - prev[1])
                            n, closed = self.info.get(s[6], (0, False))
                            if closed and n:
                                gap = min(gap, n - gap)
                            sticky = gap <= self.STICK_GAP
                        if not sticky:
                            score += self.JUMP_PENALTY
                            if prev_layer is not None and s[5] != prev_layer:
                                score += self.LAYER_PENALTY
                    elif hx is not None:
                        align = abs(s[2] * hx + s[3] * hy)
                        score *= (1.0 + 2.5 * (1.0 - align))
                    if score < best_score:
                        best_score = score
                        best = s
        return best


# ----------------------------------------------------------------------
class Track:
    MAX_WIDTH_STEP = 8.0        # ardisik ornekler arasi max yari genislik farki
    # Kavsakta bir duvarin 'baska yolun icinde' sayilma esigi: yari genislik*MUL + ADD.
    # Cok cömert olursa iki yolun medyan duvarlari arasinda dar bir yarik kalir.
    CORRIDOR_MUL = 1.15
    CORRIDOR_ADD = 3.0
    # Mühürleme: bu orandan uzaktaki (sürülebilir alanin disindaki) parcalar geri kapatilir.
    # Denetimin 0.98'lik esiginden biraz kucuk: sinirdaki yuvarlama delikleri kalmasin.
    SEAL_MUL = 0.9
    CROSS_RAMP = 4              # kopru rampasinin ornek cinsinden uzunlugu

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.skidmarks = []
        self.walls = []
        self.wall_grid = WallGrid([])
        self.strokes = []           # her biri dict: pts, half, layer, closed
        self.edges = []             # cizim icin: (inner, outer, layer)
        self.junctions = []         # (x, y) kavsak noktalari
        self.crossings = []         # (x, y) kopru noktalari
        self.route = RouteField([])
        self.lap_length = 1.0
        self.finish_line = None
        self.start_pos = (width // 2, height // 2)
        self.start_angle = 0.0
        self.level = 0
        self.max_layer = 0
        self.folds = 0
        self.min_half = 0.0
        self.dropped_strokes = 0
        self.junction_mismatch = 0
        self.drive_issues = 0
        self.sealed_pieces = 0
        self.layer_method = "kesisim"
        self.look_target = {}
        self._deck_polys = []
        self._wall_lines = []
        self._layer_cache = None
        self.generate_track(level=0)

    # ------------------------------------------------------------------
    # Merkez cizgi yardimcilari
    # ------------------------------------------------------------------
    @staticmethod
    def smooth_points(points, iterations=2, closed=True):
        """Chaikin kose kesme. Noktalar (x, y) ya da (x, y, genislik) olabilir;
        tum bilesenler birlikte yumusar, boylece genislik noktayla tasinir."""
        if len(points) < 3:
            return list(points)
        pts = list(points)
        for _ in range(iterations):
            new_pts = []
            n = len(pts)
            last = n if closed else n - 1
            if not closed:
                new_pts.append(pts[0])
            for i in range(last):
                p0 = pts[i]
                p1 = pts[(i + 1) % n]
                new_pts.append(tuple(0.75 * a + 0.25 * b for a, b in zip(p0, p1)))
                new_pts.append(tuple(0.25 * a + 0.75 * b for a, b in zip(p0, p1)))
            if not closed:
                new_pts.append(pts[-1])
            pts = new_pts
        return pts

    @staticmethod
    def resample(points, spacing=SAMPLE_SPACING, closed=True):
        """Egriyi (yaklasik) esit aralikli noktalara yeniden ornekler."""
        n = len(points)
        if n < 2:
            return list(points)
        last = n if closed else n - 1
        seg = [math.hypot(points[(i + 1) % n][0] - points[i][0],
                          points[(i + 1) % n][1] - points[i][1]) for i in range(last)]
        total = sum(seg)
        if total < 1e-6:
            return list(points)
        count = max(4 if not closed else 8, int(round(total / spacing)))
        step = total / (count if closed else max(1, count - 1))
        out = []
        idx, acc, target = 0, 0.0, 0.0
        for _ in range(count):
            while idx < last - 1 and acc + seg[idx] < target:
                acc += seg[idx]
                idx += 1
            t = 0.0 if seg[idx] < 1e-9 else min(1.0, (target - acc) / seg[idx])
            a, b = points[idx], points[(idx + 1) % n]
            out.append(tuple(ai + (bi - ai) * t for ai, bi in zip(a, b)))
            target += step
        return out

    @staticmethod
    def curvature_radius(pts, closed=True):
        """Her nokta icin yerel egrilik yaricapi (duzse cok buyuk deger)."""
        n = len(pts)
        radii = []
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                radii.append(1e9)
                continue
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            ab = math.hypot(b[0] - a[0], b[1] - a[1])
            bc = math.hypot(c[0] - b[0], c[1] - b[1])
            ca = math.hypot(a[0] - c[0], a[1] - c[1])
            area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
            radii.append((ab * bc * ca) / (2 * area2) if area2 > 1e-9 else 1e9)
        return radii

    @staticmethod
    def relax_tight_curves(pts, floor=28.0, factor=1.15, max_iter=60, closed=True):
        """Yaricapi gereken degerin altinda kalan noktalari komsulariyla
        yumusatir. Duz kisimlar oldugu gibi kalir."""
        pts = list(pts)
        n = len(pts)
        for _ in range(max_iter):
            radii = Track.curvature_radius(pts, closed)
            req = [max(floor, p[2] * factor) if len(p) > 2 else floor for p in pts]
            bad = [i for i in range(n) if radii[i] < req[i]]
            if not bad:
                break
            new_pts = list(pts)
            marked = set()
            for i in bad:
                for k in (-2, -1, 0, 1, 2):
                    j = i + k
                    if closed:
                        marked.add(j % n)
                    elif 0 < j < n - 1:
                        marked.add(j)
            for i in marked:
                a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
                new_pts[i] = tuple(0.25 * x + 0.5 * y + 0.25 * z
                                   for x, y, z in zip(a, b, c))
            pts = new_pts
        return pts

    @staticmethod
    def find_crossings(inner, outer, closed=True, layers=None):
        """Ic/dis kenarlarda kesisen segmentlerin indekslerini dondurur.
        Bos kume = katlanma yok. Izgara ile hizlandirilmistir."""
        n = len(inner)
        last = n if closed else n - 1
        segs = []
        for ring, loop in ((0, inner), (1, outer)):
            for i in range(last):
                segs.append((loop[i], loop[(i + 1) % n], ring, i))

        helper = WallGrid([], cell=80)
        buckets = {}
        for k, (a, b, _, _) in enumerate(segs):
            for c in helper._cells(a, b):
                buckets.setdefault(c, []).append(k)

        bad = set()
        checked = set()
        for members in buckets.values():
            m = len(members)
            for x in range(m):
                k1 = members[x]
                a1, b1, r1, i1 = segs[k1]
                for y in range(x + 1, m):
                    k2 = members[y]
                    if (k1, k2) in checked:
                        continue
                    checked.add((k1, k2))
                    a2, b2, r2, i2 = segs[k2]
                    if r1 == r2:
                        d = abs(i1 - i2)
                        if closed:
                            d = min(d, n - d)
                        if d <= 1:
                            continue
                    if layers is not None and layers[i1] != layers[i2]:
                        continue          # farkli katman = ust gecit, kesismesi normal
                    if _seg_cross_strict(a1, b1, a2, b2):
                        bad.add(i1)
                        bad.add(i2)
        return bad

    # ------------------------------------------------------------------
    # Pist kurulumu
    # ------------------------------------------------------------------
    def build_from_points(self, center_points, track_width=40, widths=None):
        """Geriye uyumluluk: tek kapali cizgiden pist kurar."""
        stroke = {"points": list(center_points), "widths": widths,
                  "width": track_width, "closed": True}
        return self.build_from_strokes([stroke])

    def _build_impl(self, raw_strokes, curve_floor=28.0, layer_mode=None):
        """Cizgilerden pist kurar. Her cizgi dict: points, widths|width, closed.
        Ilk KAPALI cizgi ana devredir."""
        prepared = []
        for st in raw_strokes:
            pts = st.get("points", [])
            closed = bool(st.get("closed", False))
            if len(pts) < (3 if closed else 2):
                continue
            w = st.get("widths")
            default_w = float(st.get("width", 40))
            if w is not None and len(w) == len(pts):
                raw = [(p[0], p[1], float(ww)) for p, ww in zip(pts, w)]
            else:
                raw = [(p[0], p[1], default_w) for p in pts]

            raw = self.smooth_points(raw, 2, closed)
            raw = self.resample(raw, SAMPLE_SPACING, closed)
            raw = self.relax_tight_curves(raw, floor=curve_floor, closed=closed)
            raw = self.resample(raw, SAMPLE_SPACING, closed)
            if len(raw) < (6 if closed else 3):
                continue
            prepared.append({
                "pts": [(p[0], p[1]) for p in raw],
                "want": [p[2] for p in raw],
                "closed": closed,
                "layer": [0] * len(raw),
            })

        if not prepared:
            return False
        main_id = next((i for i, s in enumerate(prepared) if s["closed"]), None)
        if main_id is None:
            return False
        if main_id != 0:
            prepared.insert(0, prepared.pop(main_id))

        self.strokes = prepared
        junctions = self._link_junctions(prepared)
        prepared, junctions, dropped = self._drop_unreachable(prepared, junctions)
        self.strokes = prepared
        self.dropped_strokes = dropped
        self._assign_layers(prepared, junctions)
        if layer_mode == "overlap":
            self._resolve_overlaps(prepared, junctions)
        # Kavsagin iki ucu ayni katmanda olmali (bir yol koprude, digeri zeminde olamaz)
        self.junction_mismatch = sum(
            1 for j in junctions
            if prepared[j["a"][0]]["layer"][j["a"][1]] != prepared[j["b"][0]]["layer"][j["b"][1]])
        self._build_walls(prepared, junctions)
        ok = self._build_route(prepared, junctions)
        self.junctions = [j["pos"] for j in junctions]
        self.folds = self.count_folds()
        self.drive_issues = self.count_drive_issues() if ok else 0
        self.min_half = min((min(s["half"]) for s in prepared if s.get("half")), default=0.0)
        self.skidmarks.clear()
        self._build_road_mask()
        self._build_wall_visuals()
        self._layer_cache = None          # cizim onbellegi yeniden uretilecek
        return ok

    def export_strokes(self):
        """Kurulmus pisti editorde yeniden duzenlenebilir CIZGI listesine cevirir.
        Noktalar kurulmus (yumusatilmis, kavsaga yapistirilmis) merkez cizgiden,
        genislikler ISTENEN yari genislikten (want) alinir: yol daraltmalari
        kalici olmasin, yeniden kurulunca tekrar hesaplansin."""
        out = []
        for st in self.strokes:
            out.append({
                "points": [(float(p[0]), float(p[1])) for p in st["pts"]],
                "widths": [float(w) for w in st["want"]],
                "closed": bool(st["closed"]),
            })
        return out

    def _quality(self):
        """Kurulmus pistin kusur puani: (katlanma+surus+kavsak uyumsuzlugu, daralan ornek).
        (0, 0) = temiz. Kucuk = iyi."""
        thin = 0
        for st in self.strokes:
            for h, w in zip(st.get("half", ()), st["want"]):
                if h < 0.7 * w:
                    thin += 1
        return (self.folds + self.drive_issues + self.junction_mismatch, thin)

    def build_from_strokes(self, raw_strokes, curve_floor=28.0, overlap_layers=False):
        """Cizgilerden pist kurur. overlap_layers=True (editor): once mevcut yontemle kurar;
        sonuc BOZUKSA (katlanma/duvara yakin surus/daralan yol) katmanlari ornek bazli
        yeniden atayan yontemi dener ve DAHA IYI olani tutar. Temiz pist hic degismez."""
        ok = self._build_impl(raw_strokes, curve_floor, None)
        self.layer_method = "kesisim"
        if not (overlap_layers and ok):
            return ok
        q0 = self._quality()
        if q0 == (0, 0):
            return ok
        ok2 = self._build_impl(raw_strokes, curve_floor, "overlap")
        if ok2 and self._quality() < q0:
            self.layer_method = "ust-uste-binme"
            return True
        return self._build_impl(raw_strokes, curve_floor, None)       # daha iyi degil: geri don

    def count_drive_issues(self, step=6.0, clearance=8.0):
        """Hizli surus denetimi: her yolun merkez cizgisi boyunca (kendi katmaninda)
        ilerleyen sanal aracin duvara `clearance` px'ten yaklastigi nokta sayisi.
        Sifir olmali. Cikmaz sokagin serbest ucu (kapak duvari) haric tutulur.
        Bu, kavsak agizlarinda duvar kiyintilari gibi nadir kusurlari yakalar."""
        tips = []
        for st in self.strokes:
            if st["closed"]:
                continue
            for e in (0, len(st["pts"]) - 1):
                p = st["pts"][e]
                if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6 for q in self.junctions):
                    tips.append(p)
        issues = 0
        for sid, st in enumerate(self.strokes):
            pts = st["pts"]
            n = len(pts)
            last = n if st["closed"] else n - 1
            prev = None
            for i in range(last):
                a, b = pts[i], pts[(i + 1) % n]
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                k = max(1, int(L / step))
                heading = math.atan2(b[1] - a[1], b[0] - a[0])
                for q in range(k):
                    f = q / k
                    x = a[0] + (b[0] - a[0]) * f
                    y = a[1] + (b[1] - a[1]) * f
                    if any(math.hypot(x - tp[0], y - tp[1]) < 12.0 for tp in tips):
                        prev = None
                        continue
                    smp = self.route.nearest(x, y, heading, prev)
                    prev = (smp[6], smp[7])
                    layer = smp[5]
                    for w in self.wall_grid.near(x, y, clearance + 2.0):
                        if w[2] == layer and _point_seg_dist(x, y, w[0], w[1]) < clearance:
                            issues += 1
                            break
        return issues

    def count_folds(self):
        """Ayni katmandaki duvarlarin birbirini kesme sayisi. 0 olmali.
        (Farkli katmanlar kopruyu ifade eder, kesismeleri normaldir.)"""
        grid = WallGrid(self.walls, cell=60)
        seen = set()
        bad = 0
        for ws in grid.grid.values():
            for i in range(len(ws)):
                for j in range(i + 1, len(ws)):
                    a, b = ws[i], ws[j]
                    if a[2] != b[2]:
                        continue
                    key = (id(a), id(b))
                    if key in seen:
                        continue
                    seen.add(key)
                    r = _cross_params(a[0], a[1], b[0], b[1])
                    if r is None:
                        continue
                    ua, ub = r
                    if not (0.0 < ua < 1.0 and 0.0 < ub < 1.0):
                        continue
                    if self._is_tiny_poke(a, b, ua, ub):
                        continue
                    bad += 1
        return bad

    @staticmethod
    def _is_tiny_poke(a, b, ua, ub, short=14.0, depth=3.5):
        """Mühürlenen kucuk duvar parcasi, komsu duvarin uzerine <=3.5 px tasiyorsa
        gercek bir katlanma degildir (kavsak agzi kosesi)."""
        for seg, u in ((a, ua), (b, ub)):
            L = math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
            if L < short and min(u, 1.0 - u) * L < depth:
                return True
        return False

    # -- kavsaklar ------------------------------------------------------
    def _link_junctions(self, strokes):
        """Acik cizgilerin uclarini yakinindaki yola baglar (kavsak)."""
        junctions = []
        for sid, st in enumerate(strokes):
            if st["closed"]:
                continue
            for end in (0, -1):
                p = st["pts"][end]
                best = None
                best_d = SNAP_RADIUS
                for tid, other in enumerate(strokes):
                    for idx, q in enumerate(other["pts"]):
                        if tid == sid and abs(idx - (0 if end == 0 else len(st["pts"]) - 1)) < 4:
                            continue
                        d = math.hypot(p[0] - q[0], p[1] - q[1])
                        if d < best_d:
                            best_d = d
                            best = (tid, idx, q)
                if best is None:
                    continue                        # cikmaz sokak ucu
                tid, idx, q = best
                st["pts"][end] = q                  # uc noktayi yola yapistir
                junctions.append({"pos": q, "a": (sid, 0 if end == 0 else len(st["pts"]) - 1),
                                  "b": (tid, idx)})
        return junctions

    @staticmethod
    def _drop_unreachable(strokes, junctions):
        """Ana devreye (kavsaklar uzerinden) hic baglanmayan yollari atar:
        oraya ulasmak mumkun degil, sadece kafa karistirirlar."""
        parent = list(range(len(strokes)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for j in junctions:
            ra, rb = find(j["a"][0]), find(j["b"][0])
            if ra != rb:
                parent[ra] = rb
        root = find(0)
        keep = [i for i in range(len(strokes)) if find(i) == root]
        if len(keep) == len(strokes):
            return strokes, junctions, 0
        remap = {old: new for new, old in enumerate(keep)}
        new_strokes = [strokes[i] for i in keep]
        new_j = []
        for j in junctions:
            if j["a"][0] in remap and j["b"][0] in remap:
                new_j.append({"pos": j["pos"],
                              "a": (remap[j["a"][0]], j["a"][1]),
                              "b": (remap[j["b"][0]], j["b"][1])})
        return new_strokes, new_j, len(strokes) - len(keep)

    # -- katmanlar (kopru) ---------------------------------------------
    def _assign_layers(self, strokes, junctions):
        """Kavsak olmayan her kesisimde SONRAKI yolu ustten gecirir."""
        jpts = [j["pos"] for j in junctions]
        self.crossings = []
        for _ in range(6):                          # cok katli kesisimler icin tekrar
            changed = False
            for i, a in enumerate(strokes):
                for j, b in enumerate(strokes):
                    if j < i:
                        continue
                    na, nb = len(a["pts"]), len(b["pts"])
                    la = na if a["closed"] else na - 1
                    lb = nb if b["closed"] else nb - 1
                    for ia in range(la):
                        p1, p2 = a["pts"][ia], a["pts"][(ia + 1) % na]
                        start_jb = ia + 2 if i == j else 0
                        for ib in range(start_jb, lb):
                            if i == j and (abs(ia - ib) <= 1 or
                                           (a["closed"] and abs(ia - ib) >= la - 1)):
                                continue
                            p3, p4 = b["pts"][ib], b["pts"][(ib + 1) % nb]
                            if not _seg_cross_half_open(p1, p2, p3, p4):
                                continue
                            r = _cross_params(p1, p2, p3, p4)
                            cx = p1[0] + r[0] * (p2[0] - p1[0])
                            cy = p1[1] + r[0] * (p2[1] - p1[1])
                            if any(math.hypot(cx - q[0], cy - q[1]) < SNAP_RADIUS * 1.4
                                   for q in jpts):
                                continue            # kavsak, kopru degil
                            # sonra gelen ustten gecer: ayni cizgide daha buyuk indeks
                            if i == j:
                                upper, u_idx, lower, l_idx = a, max(ia, ib), a, min(ia, ib)
                            else:
                                upper, u_idx, lower, l_idx = b, ib, a, ia
                            need = lower["layer"][l_idx] + 1
                            if upper["layer"][u_idx] >= need:
                                continue
                            # Ust gecit bolgesi, iki yolun BIRBIRINE YAKIN kaldigi
                            # tum bolgeyi kapsamali. Aksi halde rampa bitiminde
                            # iki yol ayni katmanda ust uste biner ve yol daralir.
                            for k in self._overlap_run(upper, u_idx, lower, l_idx):
                                upper["layer"][k] = max(upper["layer"][k], need)
                            changed = True
                            self.crossings.append((cx, cy))
            if not changed:
                break
        # Katman degerleri BOSLUKLU olabilir (0, 16, 17, 18). Sirayi koruyarak
        # ardisik hale getir (0, 1, 2, 3): davranis ayni, cizim/sorgu daha ucuz.
        used = sorted({l for s in strokes for l in s["layer"]})
        remap = {old_l: new_l for new_l, old_l in enumerate(used)}
        for s in strokes:
            s["layer"] = [remap[l] for l in s["layer"]]
        self.max_layer = max((max(s["layer"]) for s in strokes), default=0)

    OVERLAP_PAD = 4.0            # yollar 'ust uste' sayilmadan once ek bosluk (px)
    OVERLAP_MUL = 1.12           # esik carpani: ayni katmanda yol inceltmesin (arm*0.45 kuralina uyumlu)
    OVERLAP_MAX_LAYER = 8        # bundan fazla katman gerekirse yontem birakilir

    def _resolve_overlaps(self, strokes, junctions):
        """Katmanlari SIFIRDAN, ORNEK BAZLI atar (editor pistleri icin).

        Kural: iki ornek arasi mesafe < (yari_a + yari_b) * MUL + PAD ise yollar fiilen
        ust uste biniyordur; sonra gelen ((cizgi, indeks) sirasiyla) USTTE olmalidir.
        Tek gecisli kisit cozumu: ayni katmandaki her ust uste binen cifte icin sonraki
        ornegin katmani bir artirilir; denge bulunana dek yinelenir. Kesisen (kopru) ve
        paralel ust uste binen (sarmal) yollari AYNI kuralla ele alir. Kavsak yakinlari ve
        yolun kendi komsu ornekleri sayilmaz.

        Eski yontem yalnizca merkez cizgi KESISIMLERINE bakiyor, kesisim bolgesini
        'bolge yuruyusu' ile genisletip yinelemeli yukseltiyordu; 3+ halkada bu, komsu
        orneklerde 4-3-0 gibi karisik katmanlar uretiyordu.
        Donus: True = uygulandi; False = katman siniri asildi (mevcut katmanlar korunur)."""
        PAD, MUL = self.OVERLAP_PAD, self.OVERLAP_MUL
        jpts = [j["pos"] for j in junctions]
        before = [list(st["layer"]) for st in strokes]
        max_want = max((max(st["want"]) for st in strokes), default=40.0)
        reach = 2.0 * max_want * MUL + PAD
        cell = max(120.0, reach + 10.0)
        grid = {}
        for sid, st in enumerate(strokes):
            for i, p in enumerate(st["pts"]):
                grid.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append((sid, i))

        def near_junction(p, w):
            r = w * 1.6 + 24.0
            return any(math.hypot(p[0] - q[0], p[1] - q[1]) < r for q in jpts)

        skip = int(reach / SAMPLE_SPACING) + 3
        pairs = []
        for sid, st in enumerate(strokes):
            pts, n = st["pts"], len(st["pts"])
            for i, p in enumerate(pts):
                w = st["want"][i]
                if near_junction(p, w):
                    continue
                cx, cy = int(p[0] // cell), int(p[1] // cell)
                for gx in (cx - 1, cx, cx + 1):
                    for gy in (cy - 1, cy, cy + 1):
                        for (tid, k) in grid.get((gx, gy), ()):
                            if (tid, k) <= (sid, i):
                                continue                    # her cift bir kez
                            other = strokes[tid]
                            q = other["pts"][k]
                            if math.hypot(p[0] - q[0], p[1] - q[1]) >= (w + other["want"][k]) * MUL + PAD:
                                continue
                            if tid == sid:
                                g = abs(k - i)
                                if st["closed"]:
                                    g = min(g, n - g)
                                if g < skip:
                                    continue
                            if near_junction(q, other["want"][k]):
                                continue
                            pairs.append(((sid, i), (tid, k)))

        for st in strokes:
            st["layer"] = [0] * len(st["pts"])
        ok = True
        for _ in range(40):
            changed = False
            for (a, b) in pairs:
                la = strokes[a[0]]["layer"][a[1]]
                if strokes[b[0]]["layer"][b[1]] == la:
                    strokes[b[0]]["layer"][b[1]] = la + 1
                    changed = True
            top = max((max(st["layer"]) for st in strokes), default=0)
            if top > self.OVERLAP_MAX_LAYER:
                ok = False
                break
            if not changed:
                break
        else:
            ok = False                                       # dengeye ulasilamadi

        if not ok:
            for sid, st in enumerate(strokes):
                st["layer"] = list(before[sid])
            return False

        used = sorted({l for st in strokes for l in st["layer"]})
        remap = {o: k for k, o in enumerate(used)}
        for st in strokes:
            st["layer"] = [remap[l] for l in st["layer"]]
        self.max_layer = max((max(st["layer"]) for st in strokes), default=0)
        # HUD icin: yukselen kesintisiz bolgeleri 'kopru' say
        self.crossings = []
        for st in strokes:
            n = len(st["pts"])
            run = []
            for i in range(n + 1):
                if i < n and st["layer"][i] > 0:
                    run.append(st["pts"][i])
                elif run:
                    self.crossings.append((sum(p[0] for p in run) / len(run),
                                           sum(p[1] for p in run) / len(run)))
                    run = []
        return True

    @staticmethod
    def _overlap_run(upper, u_idx, lower, l_idx):
        """Ust yolun, alt yola yakin kaldigi kesintisiz indeks araligi
        (+ guvenlik payi). Kopru rampasi bu aralikta yer alir."""
        nu = len(upper["pts"])
        nl = len(lower["pts"])
        same = upper is lower
        margin = Track.CROSS_RAMP

        def too_close(k):
            px, py = upper["pts"][k]
            need = upper["want"][k]
            for j in range(nl):
                if same:
                    d = abs(j - k)
                    if upper["closed"]:
                        d = min(d, nu - d)
                    # Kendi komsulugu 'baska yol' sayilmaz: yolun genisligi kadar
                    # ileriye/geriye giden ornekler dogal olarak yakindir.
                    own = int((need + lower["want"][j] + 26) / SAMPLE_SPACING) + 3
                    if d < own:
                        continue
                clearance = need + lower["want"][j] + 26
                if (px - lower["pts"][j][0]) ** 2 + (py - lower["pts"][j][1]) ** 2 < clearance ** 2:
                    return True
            return False

        # Yuruyusun ust siniri: kesisimden en fazla, iki yolun birbirinden ayrilmasi
        # icin gereken mesafenin iki kati kadar ornek. Sikismis (sarmal) yollarda
        # her ornek 'yakin' cikip tum yolu ust gecide cevirmesin.
        max_walk = int(2.0 * (upper["want"][u_idx] + lower["want"][l_idx] + 26)
                       / SAMPLE_SPACING) + 2 * margin
        run = {u_idx}
        for direction in (1, -1):
            k = u_idx
            for _ in range(min(nu, max_walk)):
                k += direction
                if upper["closed"]:
                    k %= nu
                elif not (0 <= k < nu):
                    break
                if not too_close(k):
                    break
                run.add(k)
        # rampanin yumusak bitmesi icin birkac ornek daha
        out = set(run)
        for k in run:
            for d in range(-margin, margin + 1):
                j = k + d
                if upper["closed"]:
                    out.add(j % nu)
                elif 0 <= j < nu:
                    out.add(j)
        return out

    # -- duvarlar -------------------------------------------------------
    def _offsets(self, st, strokes, junctions):
        """Bir cizgi icin ic/dis kenar noktalarini uretir (katlanma olmadan)."""
        pts, want, closed = st["pts"], st["want"], st["closed"]
        n = len(pts)
        radii = self.curvature_radius(pts, closed)

        normals = []
        for i in range(n):
            if closed:
                a, c = pts[i - 1], pts[(i + 1) % n]
            else:
                a, c = pts[max(0, i - 1)], pts[min(n - 1, i + 1)]
            tx, ty = c[0] - a[0], c[1] - a[1]
            tl = max(0.001, math.hypot(tx, ty))
            normals.append((-ty / tl, tx / tl))

        jpts = [j["pos"] for j in junctions]
        sid = next(k for k, s in enumerate(strokes) if s is st)

        # Bu cizgiyi baska cizgilere baglayan kavsaklar: (kendi idx, diger cizgi, diger idx)
        links = []
        for j in junctions:
            if j["a"][0] == sid:
                links.append((j["a"][1], j["b"][0], j["b"][1]))
            if j["b"][0] == sid:
                links.append((j["b"][1], j["a"][0], j["a"][1]))
        LINK_ZONE = 8            # kavsaktan ~190px'e kadar iki yol ic ice sayilir

        def idx_gap(stroke, x, y):
            d = abs(x - y)
            if stroke["closed"]:
                d = min(d, len(stroke["pts"]) - d)
            return d

        def linked(i, osid, oidx):
            for (ia, tid, ib) in links:
                if tid == osid and idx_gap(st, i, ia) <= LINK_ZONE \
                        and idx_gap(strokes[osid], oidx, ib) <= LINK_ZONE:
                    return True
            return False

        def near_junction(p, i):
            r = want[i] * 1.6 + 24
            return any(math.hypot(p[0] - q[0], p[1] - q[1]) < r for q in jpts)

        # Ayni katmandaki baska yol parcalarina olan mesafe (kollar cakismasin).
        # Farkli katman (kopru) ve kavsak yakini haric tutulur.
        others = []
        for osid, other in enumerate(strokes):
            for idx, q in enumerate(other["pts"]):
                others.append((q[0], q[1], other["layer"][idx], other is st, idx, osid))

        skip = max(6, int(max(want) * 2.5 / SAMPLE_SPACING) + 3)
        cap = []
        for i in range(n):
            local_r = min(radii[(i + d) % n] for d in (-2, -1, 0, 1, 2)
                          if closed or 0 <= i + d < n)
            limit = local_r * 0.92
            arm = 1e9
            if not near_junction(pts[i], i):
                for (qx, qy, qlayer, same, idx, osid) in others:
                    if qlayer != st["layer"][i]:
                        continue                   # kopru: alt/ust serbestce yakin olabilir
                    if same:
                        d = abs(idx - i)
                        if closed:
                            d = min(d, n - d)
                        if d < skip:
                            continue
                    elif links and linked(i, osid, idx):
                        continue                   # birbirine bagli yollar: kavsak bolgesi
                    dd = math.hypot(pts[i][0] - qx, pts[i][1] - qy)
                    if dd < arm:
                        arm = dd
            cap.append(max(10.0, min(want[i], limit, arm * 0.45)))

        half = list(cap)
        for _ in range(2):
            for i in range(n):
                half[i] = min(half[i], half[i - 1] + self.MAX_WIDTH_STEP)
            for i in range(n - 1, -1, -1):
                half[i] = min(half[i], half[(i + 1) % n] + self.MAX_WIDTH_STEP)
        for _ in range(3):
            half = [(half[i - 1] + 2 * half[i] + half[(i + 1) % n]) / 4 for i in range(n)]
            half = [min(half[i], cap[i]) for i in range(n)]

        def build_edges(hw):
            inner = [(pts[i][0] + normals[i][0] * hw[i],
                      pts[i][1] + normals[i][1] * hw[i]) for i in range(n)]
            outer = [(pts[i][0] - normals[i][0] * hw[i],
                      pts[i][1] - normals[i][1] * hw[i]) for i in range(n)]
            return inner, outer

        inner, outer = build_edges(half)
        for _ in range(80):
            bad = self.find_crossings(inner, outer, closed, st["layer"])
            if not bad:
                break
            affected = set()
            for i in bad:
                for d in range(-4, 5):
                    k = i + d
                    affected.add(k % n if closed else max(0, min(n - 1, k)))
            for j in affected:
                half[j] = max(3.0, half[j] * 0.85)
            half = [(half[i - 1] + 2 * half[i] + half[(i + 1) % n]) / 4
                    if i in affected else half[i] for i in range(n)]
            inner, outer = build_edges(half)

        st["normals"] = normals
        st["cap"] = cap
        st["half"] = half
        return inner, outer

    @staticmethod
    def _edges_from_half(st, half):
        pts, normals = st["pts"], st["normals"]
        n = len(pts)
        inner = [(pts[i][0] + normals[i][0] * half[i],
                  pts[i][1] + normals[i][1] * half[i]) for i in range(n)]
        outer = [(pts[i][0] - normals[i][0] * half[i],
                  pts[i][1] - normals[i][1] * half[i]) for i in range(n)]
        return inner, outer

    def _build_corridor_grid(self, strokes):
        """Her cizginin merkez orneklerini izgaraya koyar (konum, yari genislik,
        katman, cizgi id). Bir duvarin BASKA bir yolun icinde kalip kalmadigini
        bulmak icin kullanilir."""
        cell = 100         # >= en genis yari genislik*1.15+3 (95) -> +-1 komsu hucre yeterli
        grid = {}
        for sid, st in enumerate(strokes):
            pts = st["pts"]
            n = len(pts)
            for i, p in enumerate(pts):
                inward = None
                if not st["closed"] and (i == 0 or i == n - 1):
                    # Acik yolun ucu: koridor sadece yolun IC tarafina dogru uzanir.
                    # Aksi halde uctaki daire, baglandigi yolun karsi duvarini da siler.
                    q = pts[1] if i == 0 else pts[n - 2]
                    dx, dy = q[0] - p[0], q[1] - p[1]
                    dl = max(1e-6, math.hypot(dx, dy))
                    inward = (dx / dl, dy / dl)
                key = (int(p[0] // cell), int(p[1] // cell))
                grid.setdefault(key, []).append((p[0], p[1], st["half"][i],
                                                 st["layer"][i], sid, inward))

                # Uzun segmentlerin (ornek araligi > 1.4x, orn. kavsaga yapistirilan ilk
                # segment ~37 px) arasina sanal noktalar ekle: aksi halde iki ornek arasi
                # 'yolun disi' sayilir ve oradaki duvar parcalari silinmeden kalir.
                if closed_or_next(st, i, n):
                    q = pts[(i + 1) % n]
                    L = math.hypot(q[0] - p[0], q[1] - p[1])
                    if L > 1.4 * SAMPLE_SPACING:
                        k = max(2, int(L / 8.0))
                        h0, h1 = st["half"][i], st["half"][(i + 1) % n]
                        for s in range(1, k):
                            f = s / k
                            x = p[0] + (q[0] - p[0]) * f
                            y = p[1] + (q[1] - p[1]) * f
                            layer = st["layer"][i] if f < 0.5 else st["layer"][(i + 1) % n]
                            grid.setdefault((int(x // cell), int(y // cell)), []).append(
                                (x, y, h0 + (h1 - h0) * f, layer, sid, None))
        return cell, grid

    @staticmethod
    def _inside_other_road(corridor, x, y, layer, own_sid, mul=None, add=None):
        """Nokta, ayni katmandaki BASKA bir yolun surusulebilir alaninda mi?
        Oyleyse oradaki duvar kaldirilir: kavsak agzi acilir, birlesen yollar
        birbirinin icine duvar ormez."""
        cell, grid = corridor
        if mul is None:
            mul = Track.CORRIDOR_MUL
        if add is None:
            add = Track.CORRIDOR_ADD
        cx, cy = int(x // cell), int(y // cell)
        for gx in range(cx - 1, cx + 2):
            for gy in range(cy - 1, cy + 2):
                for (qx, qy, qhalf, qlayer, qsid, inward) in grid.get((gx, gy), ()):
                    if qsid == own_sid or qlayer != layer:
                        continue
                    if inward is not None and \
                            (x - qx) * inward[0] + (y - qy) * inward[1] < 0.0:
                        continue                # yolun ucunun ARKASI koridor degil
                    if (x - qx) ** 2 + (y - qy) ** 2 < (qhalf * mul + add) ** 2:
                        return True
        return False

    def _wall_pieces(self, corridor, st, sid, i, a, b, jpts, dropped_log=None, fine=False):
        """Bir duvar segmentini parcalara bolup her birini ayri degerlendirir;
        baska bir yolun icinde kalan parcalar atilir, kalanlar birlestirilir.
        fine=True: karar sinirlarinda 2 px'lik ince bolme (sizinti mühürleme icin);
        aksi halde ~6 px (hizli, katlanma guvenligi icin)."""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        k = max(1, int(length / 6.0))

        def lerp(f):
            return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)

        # kaba parcalar: (baslangic_f, bitis_f, silinecek_mi)
        cells = []
        for s_ in range(k):
            f0, f1 = s_ / k, (s_ + 1) / k
            cells.append((f0, f1, self._wall_dropped(corridor, st, sid, i, jpts,
                                                     (lerp(f0), lerp(f1)))))

        if fine:
            refined = []
            for idx, (f0, f1, drop) in enumerate(cells):
                # komsulariyla karar farkli ise sinirdadir -> 3'e bol
                prev_d = cells[idx - 1][2] if idx > 0 else drop
                next_d = cells[idx + 1][2] if idx + 1 < len(cells) else drop
                if drop == prev_d == next_d:
                    refined.append((f0, f1, drop))
                    continue
                for q in range(3):
                    g0 = f0 + (f1 - f0) * q / 3.0
                    g1 = f0 + (f1 - f0) * (q + 1) / 3.0
                    refined.append((g0, g1, self._wall_dropped(
                        corridor, st, sid, i, jpts, (lerp(g0), lerp(g1)))))
            cells = refined

        pieces = []
        start = None
        for f0, f1, drop in cells:
            if drop:
                if dropped_log is not None:
                    dropped_log.append((lerp(f0), lerp(f1)))
                if start is not None:
                    pieces.append((lerp(start), lerp(f0)))
                    start = None
            elif start is None:
                start = f0
        if start is not None:
            pieces.append((lerp(start), b))
        return pieces

    def _wall_dropped(self, corridor, st, sid, i, jpts, wall=None):
        """Bu DUVAR silinecek mi (kavsak agzi / baska bir yolun icinde kaliyor)?

        Onemli: test duvarin kendi konumuna yapilir, merkez cizgiye degil.
        Merkezi disarida kalip govdesi baska yolun icine giren duvarlar aksi
        halde ayakta kalir ve o yolun duvarlarini keserdi."""
        if wall is None:
            px, py = st["pts"][i]
        else:
            px = (wall[0][0] + wall[1][0]) / 2.0
            py = (wall[0][1] + wall[1][1]) / 2.0
        # Not: eskiden 'kavsaga yakin her duvar silinir' kurali vardi. Bu, ana yolun
        # kavsagin KARSI yanindaki duvarini da siliyor ve araclarin disari sizmasina
        # yol aciyordu. Artik sadece baska bir yolun icinde kalan parcalar silinir.
        return self._inside_other_road(corridor, px, py, st["layer"][i], sid)

    def _global_safety(self, strokes, junctions):
        """Cizgiler ARASI katlanmayi giderir: ayni katmandaki iki duvar
        kesisiyorsa o bolgede yollar kademeli daraltilir.
        Kavsak agzindaki duvarlar zaten silinecegi icin hesaba katilmaz."""
        jpts = [j["pos"] for j in junctions]
        for _ in range(40):
            corridor = self._build_corridor_grid(strokes)
            tagged = []
            for sid, st in enumerate(strokes):
                n = len(st["pts"])
                last = n if st["closed"] else n - 1
                for i in range(last):
                    j = (i + 1) % n
                    for loop in (st["inner"], st["outer"]):
                        for (pa, pb) in self._wall_pieces(corridor, st, sid, i,
                                                          loop[i], loop[j], jpts):
                            tagged.append((pa, pb, st["layer"][i], sid, i))
                if not st["closed"]:
                    for end in (0, n - 1):
                        p_ = st["pts"][end]
                        if any(math.hypot(p_[0] - q[0], p_[1] - q[1]) < 1e-6 for q in jpts):
                            continue
                        tagged.append((st["inner"][end], st["outer"][end],
                                       st["layer"][end], sid, end))

            grid = WallGrid([], cell=60)
            buckets = {}
            for k, w in enumerate(tagged):
                for c in grid._cells(w[0], w[1]):
                    buckets.setdefault(c, []).append(k)

            bad = {}
            checked = set()
            for members in buckets.values():
                m = len(members)
                for a in range(m):
                    k1 = members[a]
                    w1 = tagged[k1]
                    for b in range(a + 1, m):
                        k2 = members[b]
                        if (k1, k2) in checked:
                            continue
                        checked.add((k1, k2))
                        w2 = tagged[k2]
                        if w1[2] != w2[2]:
                            continue                  # farkli katman: kopru, sorun degil
                        if w1[3] == w2[3]:
                            n = len(strokes[w1[3]]["pts"])
                            d = abs(w1[4] - w2[4])
                            if strokes[w1[3]]["closed"]:
                                d = min(d, n - d)
                            if d <= 1:
                                continue
                        if _seg_cross_strict(w1[0], w1[1], w2[0], w2[1]):
                            bad.setdefault(w1[3], set()).add(w1[4])
                            bad.setdefault(w2[3], set()).add(w2[4])

            if not bad:
                return True

            for sid, idxs in bad.items():
                st = strokes[sid]
                n = len(st["pts"])
                half = st["half"]
                affected = set()
                for i in idxs:
                    for d in range(-3, 4):
                        k = i + d
                        affected.add(k % n if st["closed"] else max(0, min(n - 1, k)))
                for k in affected:
                    half[k] = max(3.0, half[k] * 0.82)
                st["half"] = [(half[i - 1] + 2 * half[i] + half[(i + 1) % n]) / 4
                              if i in affected else half[i] for i in range(n)]
                st["inner"], st["outer"] = self._edges_from_half(st, st["half"])
        return False

    def _build_walls(self, strokes, junctions):
        self.walls = []
        self.edges = []
        self.sealed_pieces = 0
        jpts = [j["pos"] for j in junctions]

        for st in strokes:
            inner, outer = self._offsets(st, strokes, junctions)
            st["inner"], st["outer"] = inner, outer

        # cizgiler arasi katlanmayi gider
        self._global_safety(strokes, junctions)

        corridor = self._build_corridor_grid(strokes)
        for sid, st in enumerate(strokes):
            inner, outer = st["inner"], st["outer"]
            n = len(st["pts"])
            closed = st["closed"]
            last = n if closed else n - 1
            self.edges.append((inner, outer, st["layer"], closed))

            for i in range(last):
                j = (i + 1) % n
                # Katman degisen (rampa) segmentte duvar iki katmanda da bulunur:
                # arac rampanin tam ustunde katman degistirirken duvardan sizamaz.
                layers_here = {st["layer"][i], st["layer"][j]}
                for loop in (inner, outer):
                    dropped = []
                    for (pa, pb) in self._wall_pieces(corridor, st, sid, i,
                                                      loop[i], loop[j], jpts, dropped,
                                                      fine=True):
                        for layer in layers_here:
                            self.walls.append((pa, pb, layer))   # kavsak agzi / diger yol ici kirpildi
                    # Cömert esikle silinen parcalar, gercekte baska bir yolun SURULEBILIR
                    # alaninda degilse (arac oradan cikabilir) geri kapatilir: sizinti onleme.
                    for (pa, pb) in dropped:
                        mx, my = (pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0
                        for layer in layers_here:
                            if not self._inside_other_road(corridor, mx, my, layer, sid,
                                                           mul=self.SEAL_MUL, add=0.0):
                                self.walls.append((pa, pb, layer))
                                self.sealed_pieces += 1

            if not closed:
                # kavsaga baglanmayan uc = cikmaz sokak, duvarla kapat
                for end in (0, n - 1):
                    p = st["pts"][end]
                    if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6 for q in jpts):
                        continue
                    self.walls.append((inner[end], outer[end], st["layer"][end]))

        self.wall_grid = WallGrid(self.walls)

    # -- rota grafigi ---------------------------------------------------
    def _build_route(self, strokes, junctions):
        """Ornek noktalar uzerinde yonlu grafik kurar ve her ornek icin
        'bitise kalan mesafe'yi hesaplar."""
        index = {}
        nodes = []
        for sid, st in enumerate(strokes):
            for i, p in enumerate(st["pts"]):
                index[(sid, i)] = len(nodes)
                nodes.append((sid, i, p))

        goal = len(nodes)                      # sanal bitis dugumu
        adj_rev = [[] for _ in range(goal + 1)]   # ters kenarlar (goal'dan Dijkstra)

        def add(u, v, w):
            adj_rev[v].append((u, w))

        main = strokes[0]
        nmain = len(main["pts"])
        for i in range(nmain):
            a = index[(0, i)]
            if i == nmain - 1:
                w = math.hypot(main["pts"][0][0] - main["pts"][i][0],
                               main["pts"][0][1] - main["pts"][i][1])
                add(a, goal, w)                 # halkayi bitis cizgisinde kes
            else:
                b = index[(0, i + 1)]
                w = math.hypot(main["pts"][i + 1][0] - main["pts"][i][0],
                               main["pts"][i + 1][1] - main["pts"][i][1])
                add(a, b, w)                    # ana devre TEK YON (ileri)

        for sid, st in enumerate(strokes):
            if sid == 0:
                continue
            n = len(st["pts"])
            last = n if st["closed"] else n - 1
            for i in range(last):
                a, b = index[(sid, i)], index[(sid, (i + 1) % n)]
                w = math.hypot(st["pts"][(i + 1) % n][0] - st["pts"][i][0],
                               st["pts"][(i + 1) % n][1] - st["pts"][i][1])
                add(a, b, w)
                add(b, a, w)                    # yan yollar cift yonlu

        for j in junctions:                     # kavsakta sifir maliyetli baglanti
            a, b = index[j["a"]], index[j["b"]]
            add(a, b, 0.0)
            add(b, a, 0.0)

        INF = float("inf")
        dist = [INF] * (goal + 1)
        next_hop = [None] * (goal + 1)     # rotada SIRADAKI dugum: (dugum, kenar agirligi)
        dist[goal] = 0.0
        pq = [(0.0, goal)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in adj_rev[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    next_hop[v] = (u, w)
                    heapq.heappush(pq, (nd, v))

        self.lap_length = dist[index[(0, 0)]]
        if not (self.lap_length < INF and self.lap_length > 1.0):
            return False

        samples = []
        for sid, st in enumerate(strokes):
            n = len(st["pts"])
            for i, p in enumerate(st["pts"]):
                nxt = st["pts"][(i + 1) % n] if (st["closed"] or i < n - 1) else st["pts"][i]
                prv = st["pts"][i - 1] if (st["closed"] or i > 0) else st["pts"][i]
                tx, ty = nxt[0] - prv[0], nxt[1] - prv[1]
                tl = max(0.001, math.hypot(tx, ty))
                d = dist[index[(sid, i)]]
                if d == INF:
                    d = self.lap_length * 3      # ulasilamaz bolge
                samples.append((p[0], p[1], tx / tl, ty / tl, d, st["layer"][i], sid, i))
        self.route = RouteField(samples, {sid: (len(st["pts"]), st["closed"])
                                          for sid, st in enumerate(strokes)})

        # Ileri bakis hedefi: ROTA boyunca LOOKAHEAD_SAMPLES adim ilerideki nokta.
        # Yolun ucuna gelince hedef uca kilitlenmez; kavsaktan devam eden yola gecer,
        # cikmaz sokaktaysa yoldan disari gosterir, bitis cizgisinde basa sarar.
        self.look_target = {}
        for sid, st in enumerate(strokes):
            for i, p in enumerate(st["pts"]):
                node = index[(sid, i)]
                hops = 0
                guard = 0
                while hops < LOOKAHEAD_SAMPLES and guard < 4 * LOOKAHEAD_SAMPLES + 8:
                    guard += 1
                    step = next_hop[node]
                    if step is None:
                        break
                    nn, w = step
                    if nn == goal:
                        nn = index[(0, 0)]          # tur bitti: basa sar
                    node = nn
                    if w > 1e-9:
                        hops += 1                   # sifir maliyetli kavsak gecisi adim sayilmaz
                s2, i2, q = nodes[node]
                self.look_target[(sid, i)] = q

        self.start_pos = main["pts"][0]
        dx = main["pts"][1][0] - main["pts"][0][0]
        dy = main["pts"][1][1] - main["pts"][0][1]
        self.start_angle = math.degrees(math.atan2(dy, dx))
        self.finish_line = (main["inner"][0], main["outer"][0])
        return True

    def lookahead_point(self, sid, idx, forward=True):
        """Rotada ileride (bitise dogru) hedef nokta. `forward` eski imza icin
        birakildi; hedef her zaman ROTAYA gore belirlenir."""
        q = self.look_target.get((sid, idx))
        if q is not None:
            return q
        return self.strokes[sid]["pts"][idx]

    # ------------------------------------------------------------------
    # Pist uretimi
    # ------------------------------------------------------------------
    @staticmethod
    def level_params(level):
        """Seviye arttikca zorluk SUREKLI artar (eskiden seviye 11'de doyuyordu):
        yol incelir, viraj sayisi/siddeti artar, keskin donusler (hairpin) gelir,
        sonra kopru, ayrilan yol ve cikmaz sokaklar eklenir/cogalir."""
        level = max(0, int(level))
        if level <= 11:
            half = 46.0 - 2.0 * level                       # 46 -> 24
        else:
            half = 24.0 - 0.25 * (level - 11)               # 24 -> 20 (seviye 27'de)
        return {
            "half_width": max(20.0, half),
            "harmonics": min(7, 2 + level // 2),
            "amplitude": min(0.46, 0.08 + 0.022 * level),
            "width_var": min(0.38, 0.035 * level),
            # bu seviyeden sonra izin verilen en dar viraj yaricapi (px)
            "curve_floor": max(23.0, 28.0 - 0.4 * max(0, level - 12)),
            "kinks": 0 if level < 12 else min(4, 1 + (level - 12) // 5),
            "crossings": 1 if level >= 5 else 0,
            # 8 sekli (kopru) ile dallanmali oval ayni pistte zorlanmaz; donusumlu gelir.
            "figure8_prob": 1.0 if level in (5, 6) else (0.4 if level >= 7 else 0.0),
            "branches": min(4, (level - 6) // 2 + 1) if level >= 7 else 0,
            "dead_ends": min(3, (level - 8) // 2 + 1) if level >= 8 else 0,
        }

    def generate_track(self, level=0):
        """16:9 ekrana uygun OVAL pist uretir; seviye arttikca zorlasir."""
        p = self.level_params(level)
        min_ok = 18.0            # arac yaricapi 7 + sensor payi: bunun altinda yol surulemez
        best = None

        def score():
            return (self.folds + self.junction_mismatch + self.drive_issues,
                    max(0.0, min_ok - self.min_half))

        def acceptable():
            return (self.folds == 0 and self.junction_mismatch == 0
                    and self.drive_issues == 0 and self.min_half >= min_ok)

        variants = [p,
                    dict(p, dead_ends=max(0, p["dead_ends"] - 1)),
                    dict(p, branches=max(0, p["branches"] - 1), dead_ends=0),
                    dict(p, branches=0, dead_ends=0)]
        for vi, variant in enumerate(variants):
            for attempt in range(6 if vi == 0 else 3):
                fig8 = random.random() < variant.get("figure8_prob", 0.0)
                strokes = self._generate_strokes(variant, figure8=fig8)
                if not self.build_from_strokes(strokes, curve_floor=p.get("curve_floor", 28.0)):
                    continue
                if acceptable():
                    self.level = level
                    return True
                s = score()
                if best is None or s < best[0]:
                    best = (s, strokes)
        if best is not None:
            self.build_from_strokes(best[1], curve_floor=p.get("curve_floor", 28.0))
        self.level = level
        return True

    def _generate_strokes(self, p, figure8=False):
        cx, cy = self.width / 2, self.height / 2
        rx, ry = cx - 170, cy - 140
        if p.get("branches") or p.get("dead_ends"):
            rx, ry = rx * 0.9, ry * 0.88      # yan yollara ic bolgede yer ac
        n = 76
        ts = [2 * math.pi * i / n for i in range(n)]

        if figure8:
            # 8 seklinde: kendi kendini keser -> ust gecit otomatik olusur
            twist = random.uniform(0.75, 1.0)
            # Seviye arttikca 8'in kollari dalgalanir (daha keskin ve duzensiz virajlar).
            wob = min(0.16, max(0.0, 0.012 * (p["harmonics"] - 3) + 0.006 * max(0, p["kinks"] * 2)
                                + 0.05 * min(1.0, p["amplitude"] / 0.46)))
            if p["amplitude"] < 0.2:
                wob = 0.0
            kx, ky = random.choice([3, 4, 5]), random.choice([3, 4, 5])
            fx, fy = random.uniform(0, 2 * math.pi), random.uniform(0, 2 * math.pi)
            pts = [(cx + rx * math.sin(t) * 1.0 + rx * wob * math.sin(kx * t + fx),
                    cy + ry * math.sin(t) * math.cos(t) * 2 * twist
                    + ry * wob * 1.3 * math.sin(ky * t + fy)) for t in ts]
            pts = [(min(self.width - 90, max(90, x)), min(self.height - 90, max(90, y)))
                   for x, y in pts]
            if random.random() < 0.5:
                pts = [(x, cy + (cy - y)) for x, y in pts]
        else:
            # Rastgele harmonikler: her seferinde farkli sekil (sabit 4 varyant degil)
            ks = random.sample(range(2, 9), p["harmonics"])
            weights = [random.uniform(0.55, 1.0) / math.sqrt(k) for k in ks]
            tot = sum(weights)
            comps = [(k, p["amplitude"] * w / tot, random.uniform(0, 2 * math.pi))
                     for k, w in zip(ks, weights)]
            # Keskin donusler: dar acisal genislikte radyal cukur/tumsek (hairpin benzeri)
            kinks = []
            for _ in range(p.get("kinks", 0)):
                kinks.append((random.uniform(0, 2 * math.pi), random.uniform(0.10, 0.17),
                              random.choice([-1.0, 1.0]) * random.uniform(0.14, 0.24)))

            def kink_sum(t):
                tot = 0.0
                for c, w, a in kinks:
                    d = (t - c + math.pi) % (2 * math.pi) - math.pi
                    tot += a * math.exp(-(d / w) ** 2)
                return tot

            rs = [max(0.45, 1.0 + sum(a * math.sin(k * t + ph) for k, a, ph in comps)
                      + kink_sum(t)) for t in ts]
            rmax = max(rs)
            pts = [(cx + rx * (r / rmax) * math.cos(t), cy + ry * (r / rmax) * math.sin(t))
                   for r, t in zip(rs, ts)]

        ph1, ph2 = random.uniform(0, 2 * math.pi), random.uniform(0, 2 * math.pi)
        widths = [max(20.0, p["half_width"] * (1.0 + p["width_var"] *
                  (0.6 * math.sin(2 * t + ph1) + 0.4 * math.sin(3 * t + ph2))))
                  for t in ts]

        radii = self.curvature_radius(pts)
        cands = range(n)
        if figure8:
            # kesisim (kopru) merkezde: baslangic/bitis cizgisi kopru ustunde olmasin
            far = [i for i in range(n)
                   if math.hypot(pts[i][0] - cx, pts[i][1] - cy) > 0.45 * rx]
            cands = far or range(n)
        start = max(cands, key=lambda i: min(radii[(i + d) % n] for d in range(-4, 5)))
        pts = pts[start:] + pts[:start]
        widths = widths[start:] + widths[:start]

        strokes = [{"points": pts, "widths": widths, "closed": True}]
        if figure8:
            p = dict(p, branches=0)        # 8 sekli: kesisim zaten kopru, sadece cikmaz eklenir

        def normal_at(i):
            a, b = pts[(i - 1) % n], pts[(i + 1) % n]
            tx, ty = b[0] - a[0], b[1] - a[1]
            tl = max(1e-6, math.hypot(tx, ty))
            return (-ty / tl, tx / tl)

        def inward_sign(i):
            """Pistin ic tarafina bakan normal isareti."""
            nx, ny = normal_at(i)
            return 1.0 if (cx - pts[i][0]) * nx + (cy - pts[i][1]) * ny > 0 else -1.0

        used = []           # kullanilan indeks araliklari (cakismasin)

        def clear_of_all(new_pts, clearance, skip_head=1):
            """Yeni kol, mevcut yollara (baglandigi uc haric) yeterince uzak mi?"""
            for si, s in enumerate(strokes):
                for q in s["points"]:
                    for k, pnt in enumerate(new_pts):
                        if k < skip_head and si == 0:
                            continue      # ana yola degdigi uc noktasi normal
                        if math.hypot(pnt[0] - q[0], pnt[1] - q[1]) < clearance:
                            # baglanti ucunun yakin cevresi serbest
                            if k < skip_head + 2 and si == 0:
                                continue
                            return False
            return True

        def free_range(span):
            """Dal/cikmaz sokak icin bos bir aralik sec. Baslangic-bitis cizgisinin
            (indeks 0) cevresi YASAK: oraya dal konursa arac cizgiyi kesen kucuk bir
            U-donusuyle turu bitirebilir (turun neredeyse tamami atlanir)."""
            margin = 8
            hi = n - span - margin
            if hi <= margin:
                return None
            for _ in range(60):
                i = random.randrange(margin, hi)
                if figure8:
                    # kopru merkezde: kavsak koprunun rampasina denk gelmesin
                    if any(math.hypot(pts[(i + k) % n][0] - cx, pts[(i + k) % n][1] - cy) < 0.6 * rx
                           for k in range(0, span + 1)):
                        continue
                if all(not (i - 4 <= u < i + span + 4 or
                            u - 4 <= i < u + span + 4) for u in used):
                    used.extend(range(i, i + span))
                    return i
            return None

        # Ayrilan/birlesen yol: ana yolun bir bolumunu ice dogru oteleyerek
        # ikinci bir guzergah olustur. Uclar ana yola degdigi icin kavsak olur.
        for _ in range(p["branches"]):
            span = random.randint(max(6, n // 10), max(8, n // 6))
            i = free_range(span)
            if i is None:
                break
            bw = max(20.0, p["half_width"] * random.uniform(0.7, 0.95))
            push = (widths[i % n] + bw) * random.uniform(1.7, 2.3)
            # Ayrilma profili: uclarda SABIT ACIYLA ayrilir (kisa rampa), ortada
            # tam otelenmis gider. Sig acili uzun paralel bolge olusmaz.
            ramp = max(2, int(110.0 / SAMPLE_SPACING))

            def make_side(flip):
                out = []
                for k in range(span):
                    idx = (i + k) % n
                    edge = min(k, span - 1 - k)
                    s_ = min(1.0, edge / ramp)
                    nx, ny = normal_at(idx)
                    sg = inward_sign(idx) * flip
                    off = push * s_
                    out.append((pts[idx][0] + nx * sg * off, pts[idx][1] + ny * sg * off))
                return out

            placed = False
            for flip in (1.0, -1.0):        # ic taraf olmazsa dis tarafi dene
                sub = make_side(flip)
                if not all(60 < q[0] < self.width - 60 and 60 < q[1] < self.height - 60
                           for q in sub):
                    continue                # ekran disina tasmasin
                # Sadece ana yola paralel giden ORTA bolum kontrol edilir;
                # ayrilma rampasinin ana yola yakin olmasi dogaldir.
                body = sub[ramp + 1:len(sub) - ramp - 1]
                if body and not clear_of_all(body, clearance=bw + p["half_width"] + 14,
                                             skip_head=0):
                    continue
                strokes.append({"points": sub, "width": bw, "closed": False})
                placed = True
                break
            if not placed:
                continue

        # Cikmaz sokak: ana yoldan ice dogru cikan, hicbir yere varmayan kisa kol
        for _ in range(p["dead_ends"]):
            span = 5
            i = free_range(span)
            if i is None:
                break
            dw = max(20.0, p["half_width"] * random.uniform(0.6, 0.85))
            nx, ny = normal_at(i)
            sg = inward_sign(i)
            L = random.uniform(130, 210)
            placed = False
            for attempt in range(8):
                LL = L * (1.0 - 0.1 * attempt)
                bend_dir = random.choice([-1, 1])
                sgn = sg * (1.0 if attempt % 2 == 0 else -1.0)   # iki tarafi da dene
                spur = [pts[i]]
                for k in (0.35, 0.7, 1.0):
                    bend = math.sin(k * 2.2) * 40 * bend_dir
                    tx, ty = -ny * sgn, nx * sgn
                    spur.append((pts[i][0] + nx * sgn * LL * k + tx * bend,
                                 pts[i][1] + ny * sgn * LL * k + ty * bend))
                if not all(60 < q[0] < self.width - 60 and 60 < q[1] < self.height - 60
                           for q in spur):
                    continue
                # kolun govdesi baska bir yola girmemeli
                if clear_of_all(spur, clearance=dw + p["half_width"] + 22, skip_head=1):
                    strokes.append({"points": spur, "width": dw, "closed": False})
                    placed = True
                    break
            if not placed:
                continue

        return strokes

    # ------------------------------------------------------------------
    def add_skidmark(self, p1, p2, layer=0):
        """Tekerlek izi efekti kaldirildi; eski cagrilar bozulmasin diye bos birakildi."""
        return

    def _build_wall_visuals(self):
        """Duvarlari uc uca zincirleyip Chaikin ile yumusatir. SADECE CIZIM icindir:
        carpisma/sensor/rota ayni (kaba) duvarlari kullanmaya devam eder, boylece
        fizik ve sizinti denetimleri degismez. Kavsak agizlarindaki sivri disler ve
        kose kirikliklari gorsel olarak yuvarlanir."""
        key = lambda p: (round(p[0], 1), round(p[1], 1))
        by_layer = {}
        for w in self.walls:
            by_layer.setdefault(w[2], []).append(w)
        self._wall_lines = []          # (katman, noktalar, kapali_mi)
        for layer, ws in by_layer.items():
            adj = {}
            for i, (a, b, _) in enumerate(ws):
                adj.setdefault(key(a), []).append(i)
                adj.setdefault(key(b), []).append(i)
            used = set()
            for i0 in range(len(ws)):
                if i0 in used:
                    continue
                used.add(i0)
                a0, b0, _ = ws[i0]
                chain = [a0, b0]
                # ileri uzat
                for direction in (1, 0):
                    while True:
                        end = chain[-1] if direction == 1 else chain[0]
                        cand = [j for j in adj.get(key(end), []) if j not in used]
                        # sadece 2 duvarin bulustugu (dallanmasiz) noktalarda ilerle
                        if len(adj.get(key(end), [])) != 2 or not cand:
                            break
                        j = cand[0]
                        used.add(j)
                        pa, pb, _ = ws[j]
                        nxt = pb if key(pa) == key(end) else pa
                        if direction == 1:
                            chain.append(nxt)
                        else:
                            chain.insert(0, nxt)
                closed = len(chain) > 3 and key(chain[0]) == key(chain[-1])
                if closed:
                    chain = chain[:-1]
                if not closed:
                    clen = sum(math.hypot(chain[k + 1][0] - chain[k][0],
                                          chain[k + 1][1] - chain[k][1])
                               for k in range(len(chain) - 1))
                    if clen < 26.0:
                        continue          # kavsak agzindaki kucuk duvar artigi: sadece CIZIMDEN cikar
                self._wall_lines.append([layer, chain, closed])

        # Kavsak agzinda yakin duran serbest zincir uclarini tek noktada bulustur:
        # iki yolun duvari birbirini gecip disler/centikler birakiyordu.
        JOIN = 26.0
        ends = []                       # (zincir idx, bas(0)/son(-1), nokta)
        for ci, (lay, chain, closed) in enumerate(self._wall_lines):
            if closed or len(chain) < 2:
                continue
            ends.append((ci, 0, chain[0]))
            ends.append((ci, -1, chain[-1]))
        taken = set()
        corners = []                    # birlestirilen kose: (zincir, uc, zincir, uc, nokta)
        for x in range(len(ends)):
            if x in taken:
                continue
            ci, ei, p = ends[x]
            best, bd = None, JOIN
            for y in range(x + 1, len(ends)):
                if y in taken:
                    continue
                cj, ej, q = ends[y]
                if cj == ci or self._wall_lines[cj][0] != self._wall_lines[ci][0]:
                    continue
                d = math.hypot(p[0] - q[0], p[1] - q[1])
                if 0.5 < d < bd:            # ayni nokta zaten bagli demektir
                    bd, best = d, y
            if best is None:
                continue
            taken.add(x)
            taken.add(best)
            cj, ej, q = ends[best]
            mid = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)
            self._wall_lines[ci][1][ei] = mid
            self._wall_lines[cj][1][ej] = mid
            corners.append((ci, ei, cj, ej, mid))

        # KOSE YUVARLAMA: birlesen iki zincirin uclarindan R px geri gel, bu iki
        # nokta arasini kontrol noktasi kose olan bir egriyle (kuadratik Bezier) bagla.
        # Boylece iki yolun duvari sivri bir 'V' yerine yuvarlak bir kavisle birlesir.
        ROUND_R = 15.0

        def point_back(chain, end_i, dist):
            """Zincirin ucundan `dist` px iceriye giden nokta ve ona kadar olan indeks."""
            if end_i == 0:
                seq = list(range(0, len(chain)))
            else:
                seq = list(range(len(chain) - 1, -1, -1))
            acc = 0.0
            for a, b in zip(seq, seq[1:]):
                seg = math.hypot(chain[b][0] - chain[a][0], chain[b][1] - chain[a][1])
                if acc + seg >= dist and seg > 1e-9:
                    f = (dist - acc) / seg
                    pt = (chain[a][0] + (chain[b][0] - chain[a][0]) * f,
                          chain[a][1] + (chain[b][1] - chain[a][1]) * f)
                    return pt, a, b
                acc += seg
            return None, None, None

        for (ci, ei, cj, ej, mid) in corners:
            A, B = self._wall_lines[ci][1], self._wall_lines[cj][1]
            pa, a0, a1 = point_back(A, 0 if ei == 0 else -1, ROUND_R)
            pb, b0, b1 = point_back(B, 0 if ej == 0 else -1, ROUND_R)
            if pa is None or pb is None:
                continue
            # kirpma: uctaki noktalari at, yerine yuvarlama baslangic noktasini koy
            if ei == 0:
                del A[0:a1]
                A.insert(0, pa)
            else:
                del A[a1 + 1:]
                A.append(pa)
            if ej == 0:
                del B[0:b1]
                B.insert(0, pb)
            else:
                del B[b1 + 1:]
                B.append(pb)
            arc = []
            for k in range(1, 6):
                t_ = k / 6.0
                arc.append(((1 - t_) ** 2 * pa[0] + 2 * (1 - t_) * t_ * mid[0] + t_ ** 2 * pb[0],
                            (1 - t_) ** 2 * pa[1] + 2 * (1 - t_) * t_ * mid[1] + t_ ** 2 * pb[1]))
            self._wall_lines.append([self._wall_lines[ci][0], [pa] + arc + [pb], False])

        # Sonra yumusat (uc noktalar sabit kalir: Chaikin acik zincirde uclari korur)
        for item in self._wall_lines:
            lay, chain, closed = item
            item[1] = self.smooth_points(chain, 2, closed) if len(chain) >= 3 else chain
        self._wall_lines = [tuple(it) for it in self._wall_lines]

    def _build_road_mask(self):
        """Koprunun (ust katman) kapladigi alani bir kez cizip maske olarak saklar.
        Alt katmandaki araclarin kopru altinda gorunmemesi icin kullanilir."""
        self._deck_polys = []
        for inner, outer, layers, closed in self.edges:
            n = len(inner)
            last = n if closed else n - 1
            for i in range(last):
                if layers[i] < 1:
                    continue
                j = (i + 1) % n
                self._deck_polys.append(([inner[i], outer[i], outer[j], inner[j]], layers[i]))

    def on_deck(self, x, y, layer):
        """(x, y) noktasi, verilen katmandan DAHA UST bir kopru katmaninin altinda mi?"""
        for poly, lay in self._deck_polys:
            if lay <= layer:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            if x < min(xs) or x > max(xs) or y < min(ys) or y > max(ys):
                continue
            # nokta-poligon (dortgen) testi
            inside = False
            k = len(poly) - 1
            for m in range(len(poly)):
                xi, yi = poly[m]
                xj, yj = poly[k]
                if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                    inside = not inside
                k = m
            if inside:
                return True
        return False

    ROAD_COL = (32, 35, 42)
    BG_COL = (20, 22, 28)
    SUPER = 2                  # onbellek 2 kat buyuk cizilip kucultulur (kenar yumusatma)

    def _render_layer_cache(self):
        """Her katmani BIR KEZ 2x cozunurlukte cizip smoothscale ile kucultur.
        Katman 0 opak (arka plan dahil); ust katmanlar seffaf ve sadece kapladiklari
        dikdortgenle saklanir. Boylece duvarlar yumusak (kenar yumusatmali) gorunur ve
        kare basina sadece hazir yuzeyler blit edilir."""
        S = self.SUPER
        W, H = self.width, self.height
        self._layer_cache = []
        for layer in range(self.max_layer + 1):
            if layer == 0:
                big = pygame.Surface((W * S, H * S))
                big.fill(self.BG_COL)
            else:
                big = pygame.Surface((W * S, H * S), pygame.SRCALPHA)
                big.fill(self.ROAD_COL + (0,))    # seffaf ama yol rengi: kenarda siyah halka olusmaz
            for inner, outer, layers, closed in self.edges:
                n = len(inner)
                last = n if closed else n - 1
                for i in range(last):
                    if layers[i] != layer:
                        continue
                    j = (i + 1) % n
                    poly = [(inner[i][0] * S, inner[i][1] * S), (outer[i][0] * S, outer[i][1] * S),
                            (outer[j][0] * S, outer[j][1] * S), (inner[j][0] * S, inner[j][1] * S)]
                    pygame.draw.polygon(big, self.ROAD_COL, poly)
                    pygame.draw.line(big, self.ROAD_COL, poly[3], poly[2], 2 * S)
            col = (180, 185, 200) if layer == 0 else (215, 220, 235)
            for lay, pts, closed in self._wall_lines:
                if lay != layer or len(pts) < 2:
                    continue
                sp = [(x * S, y * S) for x, y in pts]
                pygame.draw.lines(big, col, closed, sp, 3 * S)
                for p in sp:                               # yuvarlak eklemler
                    pygame.draw.circle(big, col, (int(p[0]), int(p[1])), int(1.5 * S))
            small = pygame.transform.smoothscale(big, (W, H))
            if layer == 0:
                self._layer_cache.append((small, (0, 0)))
            else:
                rect = small.get_bounding_rect()
                if rect.w == 0 or rect.h == 0:
                    self._layer_cache.append((None, (0, 0)))
                else:
                    self._layer_cache.append((small.subsurface(rect).copy(), rect.topleft))
            del big

    def draw(self, surface, cars=None):
        """Katmanlar onbellekten cizilir; `cars` verilirse her katmanin araclari O
        KATMANIN yuzeyinden hemen sonra cizilir: ustteki kopru alttaki araci dogal
        olarak orter (kismi ortme dahil), nokta-icinde testi gerekmez."""
        if self._layer_cache is None:
            self._render_layer_cache()
        for layer, (img, pos) in enumerate(self._layer_cache):
            if img is not None:
                surface.blit(img, pos)
            if cars:
                for car in cars:
                    if car.alive and min(car.layer, self.max_layer) == layer:
                        car.draw(surface)
        if self.finish_line:
            pygame.draw.line(surface, (255, 255, 255),
                             self.finish_line[0], self.finish_line[1], 4)
