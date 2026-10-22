import math
import random
import time
import pygame
from ai import NeuralNetwork
from track import Track
from car import Car, DEFAULT_SENSORS, MIN_SENSORS, MAX_SENSORS
from ui import HUD

WIDTH, HEIGHT = 1920, 1080
FPS = 60
POPULATION_SIZE = 30
SAVE_FILENAME = "best_brain.json"
TURBO_FRAME_BUDGET = 0.030      # turbo modda kare basina simulasyon suresi (sn)

# Seviye atlama olcutu: bir nesilde en iyi arac bu kadar tur atarsa
# ve yeterli sayida arac turu bitirirse pist zorlasir.
MASTERY_LAPS = 2
MASTERY_FINISHERS = 3
MAX_GEN_STEPS = 4000            # bir nesil en fazla bu kadar adim surer
STUCK_GENERATIONS = 60          # rekor bu kadar nesildir kirilmiyorsa pist degisir
STUCK_SWAPS_BEFORE_DROP = 3     # ust uste bu kadar pist degisimi yetmezse seviye duser
FRESH_AFTER = 8                 # rekor bu kadar nesildir kirilmiyorsa rastgele beyin eklenir
SPEED_EXPLORE_AFTER = 3         # rekor bu kadar nesildir kirilmiyorsa hiz siniri geni kesfedilir
SPEED_EXPLORE_PROB = 0.5        # takilinca cocuklarin bu orani gen mutasyonu alir
SPEED_EXPLORE_SIGMA = 0.6       # takilinca gen mutasyonu buyuklugu (log olcek)
SPEED_RECOVER_PROB = 0.3        # gen 1.0'in altindaysa (takilmasa da) kucuk ayar orani
SPEED_RECOVER_SIGMA = 0.12


def mastery_requirement(level):
    """Pisti 'gectim' saymak icin gereken (tur, arac sayisi). Seviye arttikca katilasir:
    daha fazla aracin daha fazla tur atmasi istenir (rekabetci populasyon)."""
    laps = MASTERY_LAPS + (1 if level >= 15 else 0) + (1 if level >= 30 else 0)
    finishers = min(POPULATION_SIZE // 2, MASTERY_FINISHERS + level // 2)
    return laps, finishers


def create_population(track, brains=None, sensor_count=DEFAULT_SENSORS):
    cars = []
    for i in range(POPULATION_SIZE):
        brain = brains[i] if brains else None
        cars.append(Car(track.start_pos, track.start_angle, brain=brain, grid_index=i,
                        sensor_count=sensor_count))
    return cars


def fresh_count(stagnation):
    """Her nesle eklenen TAMAMEN RASTGELE beyin sayisi.

    Olcum (22 nesil): rastgele beyinler ortalama 73 adim yasiyor ve 74 px ilerliyor
    (cocuklar 349 px, elitler 718 px); %75'i 80 adimdan once oluyor. Yani her nesil
    geri gidip ya da bir anda saga/sola sapip olen 'saçma' araclar bunlar.
    Cesitlilik sadece POPULASYON TAKILINCA gerekir: o zamana kadar hic eklenmez."""
    if stagnation < FRESH_AFTER:
        return 0
    return 2 if stagnation < 2 * FRESH_AFTER else 3


def create_next_gen(sorted_cars, stagnation=0, input_size=10):
    """Elit + turnuva secimi + gercek caprazlama + durgunlukta artan mutasyon."""
    pop = POPULATION_SIZE
    n_elite = 2
    n_fresh = fresh_count(stagnation)
    pool = [c.brain for c in sorted_cars[:max(6, pop // 3)]]

    boost = min(3.0, 1.0 + stagnation * 0.25)
    rate = min(0.30, 0.08 * boost)
    mag = min(0.60, 0.20 * boost)

    def pick():
        cand = random.sample(range(len(pool)), min(3, len(pool)))
        return pool[min(cand)]

    new_brains = [sorted_cars[i].brain for i in range(n_elite)]
    # Hiz siniri geni: takilinca BUYUK adimlarla kesfedilir (gaz cikti doymus oldugunda
    # agirlik mutasyonu hizi degistiremez: olcum, %71 orneklerde gaz > 0.95). Takilmamis
    # ama gen zaten dusurulmusse kucuk ayarlarla geri toparlanabilir. Diger durumlarda
    # gen hic mutasyona ugramaz: normal egitim davranisi aynen korunur.
    stuck = stagnation >= SPEED_EXPLORE_AFTER
    lowered = any(getattr(c.brain, "speed_cap", 1.0) < 0.999 for c in sorted_cars[:n_elite + 4])
    while len(new_brains) < pop - n_fresh:
        child = NeuralNetwork.crossover(pick(), pick())
        child.mutate(rate=rate, magnitude=mag)
        if stuck and random.random() < SPEED_EXPLORE_PROB:
            child.mutate_speed_cap(SPEED_EXPLORE_SIGMA)
        elif lowered and random.random() < SPEED_RECOVER_PROB:
            child.mutate_speed_cap(SPEED_RECOVER_SIGMA)
        new_brains.append(child)
    while len(new_brains) < pop:
        new_brains.append(NeuralNetwork(input_size=input_size))
    return new_brains


class Simulation:
    """Jenerasyon durumu, tek adimlik simulasyon ve otomatik zorluk artisi."""

    def __init__(self, track, auto_level=True):
        self.track = track
        self.sensor_count = DEFAULT_SENSORS
        self.cars = create_population(track, sensor_count=self.sensor_count)
        self.generation = 1
        self.level = track.level
        self.auto_level = auto_level
        self.custom_track = False        # editorde cizilen pistte seviye atlanmaz
        self.best_all_time_score = 0
        self.best_all_time_drift = 0
        self.best_level_progress = 0.0   # bu pistteki en iyi ilerleme
        self.last_gen_progress = 0.0
        self.last_gen_laps = 0
        self.stagnation = 0
        self.level_up_message = 0        # HUD'da kac kare gosterilecek
        self.gen_steps = 0
        self.note = ""
        self.note_timer = 0
        self.stuck_swaps = 0
        self.total_swaps = 0
        self.gen_culls = 0             # bu nesilde tur geride kaldigi icin elenenler
        self.total_culls = 0

    def reset_population(self, brains=None):
        self.cars = create_population(self.track, brains, self.sensor_count)
        self.gen_steps = 0

    def set_sensor_count(self, count):
        """Sensor sayisini ANLIK degistirir: nufus mevcut beyinleriyle yeniden baslar
        (beyinler yeni girdi boyutuna uyarlanir, ogrenilenler korunur)."""
        count = max(MIN_SENSORS, min(MAX_SENSORS, int(count)))
        if count == self.sensor_count:
            return
        self.sensor_count = count
        self.reset_population([c.brain for c in self.cars])
        self.stagnation = 0
        self.note = f"Sensor sayisi: {count}"
        self.note_timer = 180

    def new_track(self, level=None, keep_brains=True):
        brains = [c.brain for c in self.cars] if keep_brains else None
        if level is not None:
            self.level = max(0, level)
        self.track.generate_track(self.level)
        self.custom_track = False
        self.best_level_progress = 0.0
        self.stagnation = 0
        self.reset_population(brains)

    def cull_stragglers(self):
        """TUR ELEMESI: hayattaki araclar arasinda EN AZ tur atan TEK arac varsa ve
        diger herkes ondan en az bir tur onundeyse o arac elenir.
        (Herkes 3 tur atmis, biri 2'de kalmissa 2'deki elenir: 'sondan ikinci' arac
        tur atinca sonuncu elenir.) Elenince yeni en dusuk de tek ve gerideyse
        zincirleme devam eder. Dondurulen: bu cagride elenen arac sayisi."""
        culled = 0
        while True:
            alive = [c for c in self.cars if c.alive]
            if len(alive) < 2:
                break
            low = min(c.laps_completed for c in alive)
            lows = [c for c in alive if c.laps_completed == low]
            if len(lows) != 1:
                break
            lows[0].alive = False
            lows[0].culled = True
            culled += 1
        self.gen_culls += culled
        self.total_culls += culled
        return culled

    def step(self):
        """Simulasyonu bir adim ilerletir. Nesil bittiyse True doner."""
        track = self.track
        cars = self.cars

        self.gen_steps += 1
        for car in cars:
            if car.alive:
                car.update(track)
        if any(c.lap_event for c in cars):
            self.cull_stragglers()

        living = [c for c in cars if c.alive]
        if len(living) > 1 and self.gen_steps < MAX_GEN_STEPS:
            return False

        # --- nesil bitti ---
        if len(living) == 1:
            living[0].fitness += 20000.0

        lap_len = max(1.0, track.lap_length)
        for c in cars:
            avg_speed = c.total_progress / max(1, c.time_alive)
            c.fitness = ((c.total_progress / lap_len) * 20000.0
                         + avg_speed * 150.0
                         + c.drift_score
                         - c.time_alive * 0.5
                         + c.laps_completed * 5000.0)

        cars.sort(key=lambda c: c.fitness, reverse=True)

        if cars[0].fitness > self.best_all_time_score:
            self.best_all_time_score = cars[0].fitness
        max_drift = max(c.drift_score for c in cars)
        if max_drift > self.best_all_time_drift:
            self.best_all_time_drift = max_drift

        best_progress = max(c.total_progress for c in cars)
        self.last_gen_progress = best_progress
        self.last_gen_laps = max(c.laps_completed for c in cars)
        if best_progress > self.best_level_progress:
            self.best_level_progress = best_progress
            self.stagnation = 0
        else:
            self.stagnation += 1

        self.generation += 1
        self.gen_steps = 0
        self.gen_culls = 0
        new_brains = create_next_gen(cars, self.stagnation, self.sensor_count + 3)

        # --- pisti hakettiyse zorlastir ---
        need_laps, need_finishers = mastery_requirement(self.level)
        finishers = sum(1 for c in cars if c.laps_completed >= need_laps)
        mastered = (self.last_gen_laps >= need_laps and finishers >= need_finishers)
        if mastered and self.auto_level:
            self.level += 1
            self.track.generate_track(self.level)
            self.custom_track = False
            self.best_level_progress = 0.0
            self.stagnation = 0
            self.stuck_swaps = 0
            self.level_up_message = 180
        elif (self.auto_level and not self.custom_track
              and self.stagnation >= STUCK_GENERATIONS):
            # Takildi: bu pist bu nufus icin fazla zor ya da talihsiz bir geometri.
            # Once ayni seviyede yeni bir pist dene; olmazsa seviyeyi bir dusur.
            self.stuck_swaps += 1
            self.total_swaps += 1
            if self.stuck_swaps >= STUCK_SWAPS_BEFORE_DROP and self.level > 0:
                self.level -= 1
                self.stuck_swaps = 0
                self.note = f"Takildi: seviye {self.level} e dusuruldu"
            else:
                self.note = f"Takildi: seviye {self.level} icin yeni pist"
            self.note_timer = 300
            self.track.generate_track(self.level)
            self.best_level_progress = 0.0
            self.stagnation = 0
        self.reset_population(new_brains)
        return True


# ----------------------------------------------------------------------
class Editor:
    """Cok cizgili pist editoru.

    - Sol tik basili tut + surukle: bir yol cizgisi ciz. FAREYI BIRAKINCA cizgi biter.
    - Tekrar basip baska yerden ciz: AYRI bir yol (ayrilan yol / cikmaz sokak).
    - Ilk cizgiyi baslangic noktasinin (yesil halka) YAKININDA birakirsan kapali
      devre (ana devre) olur. Yolu 2-3 kez dolandirip sonra basa baglayabilirsin:
      yol baslangictan gecerken kapanmaz, sadece BIRAKTIGIN yerde kapanir.
    - Yeni yolun ucu mevcut bir yola yakinsa (sari halka) oraya KAVSAK olur.
    - Iki yol kesisirse sonraki USTTEN gecer (kopru) - 8 sekli, sarmal yapilabilir.
    - Hicbir yola baglanmayan yollar pist kurulurken atilir (ulasilamazlar).
    """
    SNAP_SHOW = 48.0
    CLOSE_DIST = 50.0

    def __init__(self):
        self.strokes = []          # tamamlanmis: {"points", "widths", "closed"}
        self.cur_pts = []
        self.cur_w = []
        self.drawing = False
        self.pending_end = None
        self.width = 40
        self.status = "Ana devreyi ciz; baslangic halkasinin yakininda BIRAK = kapali devre"

    def clear(self):
        self.strokes.clear()
        self.cur_pts.clear()
        self.cur_w.clear()
        self.drawing = False
        self.pending_end = None
        self.status = "Temizlendi - ana devreyi ciz"

    def undo(self):
        if self.pending_end is not None:
            self.pending_end = None
            self.status = "Uc secimi iptal edildi"
        elif self.drawing:
            self.drawing = False
            self.cur_pts.clear()
            self.cur_w.clear()
            self.status = "Cizim iptal edildi"
        elif self.strokes:
            self.strokes.pop()
            self.status = "Son yol silindi"

    def has_loop(self):
        return any(s["closed"] for s in self.strokes)

    def load_strokes(self, strokes):
        """Mevcut pisti duzenlemek icin cizgileri editore yukler (kopya alir)."""
        self.strokes = [{"points": [tuple(p) for p in s["points"]],
                         "widths": list(s["widths"]),
                         "closed": bool(s["closed"])} for s in strokes]
        self.cur_pts, self.cur_w, self.drawing = [], [], False
        self.pending_end = None
        self.status = (f"Mevcut pist yuklendi ({len(self.strokes)} parca) - duzenle, "
                       f"[ENTER] uygula")

    def free_ends(self):
        """Acik yollarin uc noktalari: (cizgi idx, 0 ya da -1, nokta).
        Baska bir yola yapismis (kavsak) uclar dahil edilmez."""
        ends = []
        for si, s in enumerate(self.strokes):
            if s["closed"] or len(s["points"]) < 2:
                continue
            for e in (0, -1):
                p = s["points"][e]
                joined = False
                for ti, t in enumerate(self.strokes):
                    for qi, q in enumerate(t["points"]):
                        if ti == si and qi in (0, len(s["points"]) - 1):
                            continue
                        if math.hypot(p[0] - q[0], p[1] - q[1]) < 1.5:
                            joined = True
                            break
                    if joined:
                        break
                if not joined:
                    ends.append((si, e, p))
        return ends

    def end_at(self, pos, radius=22.0):
        """Fare konumuna en yakin serbest (turuncu) uc, yoksa None."""
        best, bd = None, radius
        for si, e, p in self.free_ends():
            d = math.hypot(pos[0] - p[0], pos[1] - p[1])
            if d < bd:
                bd, best = d, (si, e)
        return best

    def connect_end(self, pos):
        """Turuncu uclari sirayla secip birlestirir. Iki farkli yolun ucu
        secilirse tek yol olur; ayni yolun iki ucu secilirse yol KAPANIR."""
        hit = self.end_at(pos)
        if hit is None:
            return False
        if self.pending_end is None:
            self.pending_end = hit
            self.status = "Ilk uc secildi - baglanacak ikinci turuncu ucu tikla (sag tik: iptal)"
            return True
        if self.pending_end == hit:
            self.pending_end = None
            self.status = "Uc secimi iptal edildi"
            return True
        (sa, ea), (sb, eb) = self.pending_end, hit
        self.pending_end = None
        A, B = self.strokes[sa], self.strokes[sb]
        if sa == sb:
            # ayni yolun iki ucu: kapali halka
            if len(A["points"]) < 4:
                self.status = "Yol cok kisa, kapatilamadi"
                return True
            A["closed"] = True
            self.status = "Yol KAPATILDI (halka) - [ENTER] uygula"
            return True
        # iki farkli yol: A'nin ucu ile B'nin ucunu ucuca ekle
        pa = list(A["points"]); wa = list(A["widths"])
        pb = list(B["points"]); wb = list(B["widths"])
        if ea == 0:                     # A'yi ters cevir: bagli uc sona gelsin
            pa.reverse(); wa.reverse()
        if eb == -1:                    # B'yi ters cevir: bagli uc basa gelsin
            pb.reverse(); wb.reverse()
        # ara nokta koymadan dogrudan birlestir; iki uc arasindaki bosluk
        # yeniden ornekleme sirasinda dogrusal doldurulur.
        merged = {"points": pa + pb, "widths": wa + wb, "closed": False}
        keep = [s for i, s in enumerate(self.strokes) if i not in (sa, sb)]
        keep.append(merged)
        self.strokes = keep
        self.status = "Iki yol birlestirildi - [ENTER] uygula"
        return True

    def begin(self, pos):
        self.drawing = True
        self.cur_pts = [pos]
        self.cur_w = [self.width]

    def motion(self, pos):
        """Fare surukleniyor; yeterince uzaklastiysa nokta ekler."""
        if not self.drawing or not self.cur_pts:
            return
        last = self.cur_pts[-1]
        if math.hypot(pos[0] - last[0], pos[1] - last[1]) >= 26:
            self.cur_pts.append(pos)
            self.cur_w.append(self.width)

    def near_start(self, pos):
        return (self.drawing and bool(self.cur_pts) and not self.has_loop()
                and len(self.cur_pts) >= 6
                and math.hypot(pos[0] - self.cur_pts[0][0],
                               pos[1] - self.cur_pts[0][1]) < self.CLOSE_DIST)

    def release(self, pos):
        """Fare birakildi: cizgiyi bitir. Baslangica yakinsa kapali devre olur."""
        if not self.drawing:
            return
        closed = self.near_start(pos)
        if not closed and self.cur_pts:
            last = self.cur_pts[-1]
            if math.hypot(pos[0] - last[0], pos[1] - last[1]) > 6:
                self.cur_pts.append(pos)          # yolun ucu tam birakilan yere gelsin
                self.cur_w.append(self.width)
        self.finish(closed)

    def finish(self, closed=False):
        self.drawing = False
        pts, ws = self.cur_pts, self.cur_w
        self.cur_pts, self.cur_w = [], []
        if len(pts) < (4 if closed else 2):
            self.status = "Cizgi cok kisa, sayilmadi"
            return
        self.strokes.append({"points": pts, "widths": ws, "closed": closed})
        if closed:
            self.status = f"Ana devre eklendi ({len(self.strokes)} parca) - [ENTER] uygula"
        elif not self.has_loop():
            self.status = "Acik yol eklendi - ama once KAPALI ana devre lazim"
        else:
            self.status = f"Yol eklendi ({len(self.strokes)} parca) - [ENTER] uygula"

    def snap_target(self, pos):
        """Fare mevcut bir yola yakinsa o noktayi dondurur (kavsak onizlemesi)."""
        best, bd = None, self.SNAP_SHOW
        for s in self.strokes:
            for p in s["points"]:
                d = math.hypot(pos[0] - p[0], pos[1] - p[1])
                if d < bd:
                    bd, best = d, p
        return best

    def draw(self, surface, mouse_pos):
        for s in self.strokes:
            pts = s["points"]
            col = (0, 200, 255) if s["closed"] else (255, 170, 60)
            if len(pts) > 1:
                pygame.draw.lines(surface, col, s["closed"], pts, 3)
            for p, w in zip(pts, s.get("widths", [])):
                pygame.draw.circle(surface, (60, 70, 90), p, int(w), 1)

        if len(self.cur_pts) > 1:
            pygame.draw.lines(surface, (0, 255, 160), False, self.cur_pts, 3)
        for p, w in zip(self.cur_pts, self.cur_w):
            pygame.draw.circle(surface, (70, 90, 80), p, int(w), 1)

        if self.cur_pts and not self.has_loop():
            hot = self.near_start(mouse_pos)
            pygame.draw.circle(surface, (120, 255, 120) if hot else (0, 255, 100),
                               self.cur_pts[0], int(self.CLOSE_DIST), 4 if hot else 2)

        # Serbest (turuncu) uclar: sadece baska yola BAGLI OLMAYANLAR
        hover = self.end_at(mouse_pos)
        for si, e, p in self.free_ends():
            picked = (self.pending_end == (si, e))
            hot = (hover == (si, e))
            col = (255, 255, 120) if picked else ((255, 200, 120) if hot else (255, 120, 60))
            pygame.draw.circle(surface, col, (int(p[0]), int(p[1])),
                               13 if (picked or hot) else 9, 3 if picked else 2)

        snap = self.snap_target(mouse_pos)
        if snap:
            pygame.draw.circle(surface, (255, 255, 0), snap, 14, 2)
        pygame.draw.circle(surface, (0, 255, 200), mouse_pos, self.width, 1)


# ----------------------------------------------------------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("AI Drift Racer - 1080p")
    clock = pygame.time.Clock()
    hud = HUD()

    track = Track(WIDTH, HEIGHT)
    sim = Simulation(track)
    editor = Editor()

    turbo_mode = False
    render_graphics = True
    editor_mode = False

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEWHEEL and editor_mode:
                editor.width = max(20, min(80, editor.width + event.y * 3))

            elif event.type == pygame.MOUSEBUTTONDOWN and editor_mode:
                if event.button == 1:
                    shift = pygame.key.get_mods() & pygame.KMOD_SHIFT
                    if shift or editor.pending_end is not None:
                        if not editor.connect_end(event.pos):
                            editor.status = "Yakinda turuncu (serbest) uc yok"
                    else:
                        editor.begin(event.pos)
                elif event.button == 3:
                    editor.undo()

            elif event.type == pygame.MOUSEBUTTONUP and editor_mode:
                if event.button == 1:
                    editor.release(event.pos)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_e:
                    editor_mode = not editor_mode
                    if editor_mode:
                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            editor.clear()                  # Shift+E: bos tuval
                        else:
                            editor.load_strokes(track.export_strokes())

                elif editor_mode:
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if not editor.has_loop():
                            editor.status = "Once KAPALI bir ana devre ciz!"
                        elif track.build_from_strokes(editor.strokes, overlap_layers=True):
                            sim.custom_track = True
                            sim.auto_level = False       # ozel pist otomatik degistirilmesin
                            sim.best_level_progress = 0.0
                            sim.stagnation = 0
                            sim.reset_population([c.brain for c in sim.cars])
                            note = (f"Ozel pist: {len(track.strokes)} yol, "
                                    f"{len(track.junctions)} kavsak, {len(track.crossings)} kopru")
                            if track.layer_method != "kesisim":
                                note += " | ust uste binen yollar katmanlandi (sarmal/kopru)"
                            if track.dropped_strokes:
                                note += f" | {track.dropped_strokes} bagsiz yol atildi"
                            if track.folds:
                                note += f" | UYARI: {track.folds} kesisen duvar"
                            if track.drive_issues:
                                note += (f" | UYARI: {track.drive_issues} noktada duvar yola cok yakin "
                                         f"(kavsak agzini genislet / ucu uzaklastir)")
                            if track.junction_mismatch:
                                note += (f" | UYARI: {track.junction_mismatch} kavsak kopru "
                                         f"uzerinde/altinda - baglantiyi koprunun disina al")
                            sim.note = note
                            sim.note_timer = 420
                            editor_mode = False
                        else:
                            editor.status = "Pist kurulamadi - devreyi kapat / yollari bagla"
                    elif event.key == pygame.K_BACKSPACE:
                        editor.undo()
                    elif event.key == pygame.K_c:
                        editor.clear()

                else:
                    if event.key == pygame.K_s:
                        best_car = max(sim.cars, key=lambda c: c.fitness)
                        best_car.brain.save_to_file(SAVE_FILENAME)

                    elif event.key == pygame.K_l:
                        loaded_brain = NeuralNetwork.load_from_file(SAVE_FILENAME)
                        if loaded_brain:
                            sim.sensor_count = max(MIN_SENSORS, min(MAX_SENSORS,
                                                                    loaded_brain.input_size - 3))
                            sim.cars = [Car(track.start_pos, track.start_angle,
                                            brain=loaded_brain,
                                            sensor_count=sim.sensor_count)
                                        for _ in range(POPULATION_SIZE)]

                    elif event.key == pygame.K_t:
                        turbo_mode = not turbo_mode

                    elif event.key == pygame.K_h:
                        render_graphics = not render_graphics

                    elif event.key == pygame.K_r:
                        sim.new_track()

                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        sim.new_track(level=sim.level + 1)

                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        sim.new_track(level=max(0, sim.level - 1))

                    elif event.key == pygame.K_a:
                        sim.auto_level = not sim.auto_level

                    elif event.key == pygame.K_RIGHT:
                        sim.set_sensor_count(sim.sensor_count + 2)

                    elif event.key == pygame.K_LEFT:
                        sim.set_sensor_count(sim.sensor_count - 2)

        if editor_mode and editor.drawing:
            editor.motion(pygame.mouse.get_pos())

        if not editor_mode:
            if turbo_mode:
                deadline = time.perf_counter() + TURBO_FRAME_BUDGET
                while time.perf_counter() < deadline:
                    sim.step()
            else:
                sim.step()

        if render_graphics:
            screen.fill((20, 22, 28))
            if editor_mode:
                track.draw(screen)
                editor.draw(screen, pygame.mouse.get_pos())
            else:
                track.draw(screen, sim.cars)      # araclar katmanlariyla birlikte cizilir

            if sim.level_up_message > 0:
                sim.level_up_message -= 1
            if sim.note_timer > 0:
                sim.note_timer -= 1

            alive_count = sum(1 for c in sim.cars if c.alive)
            hud.draw(screen, sim.generation, alive_count, POPULATION_SIZE,
                     sim.best_all_time_score, sim.best_all_time_drift,
                     turbo_mode, editor_mode, editor.width, editor.drawing,
                     stats={
                         "level": sim.level,
                         "custom": sim.custom_track,
                         "auto_level": sim.auto_level,
                         "lap_len": track.lap_length,
                         "last_progress": sim.last_gen_progress,
                         "last_laps": sim.last_gen_laps,
                         "best_progress": sim.best_level_progress,
                         "stagnation": sim.stagnation,
                         "layers": track.max_layer,
                         "junctions": len(track.junctions),
                         "crossings": len(track.crossings),
                         "fps": clock.get_fps(),
                         "level_up": sim.level_up_message > 0,
                         "note": sim.note if sim.note_timer > 0 else "",
                         "editor_status": editor.status,
                         "strokes": len(editor.strokes),
                         "sensors": sim.sensor_count,
                         "hidden": sim.cars[0].brain.hidden_size if sim.cars else 0,
                         "speed_cap": (max(sim.cars, key=lambda c: c.fitness).brain.speed_cap
                                       if sim.cars else 1.0),
                         "culls": sim.gen_culls,
                         "total_culls": sim.total_culls,
                     })

            pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
