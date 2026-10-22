import math
import random
import pygame
from ai import NeuralNetwork, HIDDEN_SIZE
from track import line_intersection, segments_intersect

SENSOR_RANGE = 450.0
MIN_SENSORS = 7
MAX_SENSORS = 31
DEFAULT_SENSORS = 15


def sensor_angles(count):
    """Sensor acilari: on tarafa yogun, -75..+75 derece arasinda simetrik.
    7 sensor icin eski dizi ([-75,-45,-20,0,20,45,75]) birebir korunur."""
    count = max(MIN_SENSORS, min(MAX_SENSORS, int(count)))
    if count == 7:
        return [-75, -45, -20, 0, 20, 45, 75]
    half = count // 2
    out = []
    for k in range(1, half + 1):
        f = k / half
        out.append(75.0 * (f ** 1.35))       # merkeze yakin sik, kenarda seyrek
    angles = [-a for a in reversed(out)]
    if count % 2 == 1:
        angles.append(0.0)
    angles += out
    return angles


SENSOR_ANGLES = sensor_angles(DEFAULT_SENSORS)
STALL_LIMIT = 200          # bu kadar adim ANLAMLI ilerleme olmazsa arac elenir
MIN_PROGRESS_GAIN = 30.0   # sayaci sifirlamak icin gereken en az ilerleme (px)
MAX_ROUTE_JUMP = 220.0     # tek adimda kabul edilen max ilerleme (kisayol istismarini engeller)
ROUTE_SKIP_MIN = 60.0      # tek adimda bu kadar mesafe SICRAMASI = rota atlamasi (kestirme girisi/cikisi).
                           # Aracin adim basi hizi <= ~13 px oldugundan normal surusle olusmaz.


class Car:
    def __init__(self, start_pos, start_angle, brain=None, grid_index=0,
                 sensor_count=DEFAULT_SENSORS):
        self.x = float(start_pos[0])
        self.y = float(start_pos[1])

        self.angle = start_angle
        self.vx = 0.0
        self.vy = 0.0
        self.speed = 0.0
        self.slip_angle = 0.0
        self.steering = 0.0
        self.throttle = 0.0

        self.alive = True
        self.fitness = 0.0
        self.drift_score = 0.0
        self.laps_completed = 0
        self.lap_event = False         # bu adimda tur tamamladi mi (tur elemesi icin)
        self.culled = False            # tur geride kaldigi icin elendi mi
        self.time_alive = 0

        self.layer = 0                 # 0 = zemin, 1+ = kopru ustu
        self.route_prev = None         # (yol id, ornek idx): kopruda yol karismasin
        self.route_progress = 0.0      # bu turda kat edilen rota mesafesi
        self.total_progress = 0.0
        self.stall_timer = 0
        self.stall_mark = 0.0
        self.prev_dist = None          # onceki adimdaki 'bitise kalan mesafe'
        self.local_mark = None         # rota atlamasindan sonra yerel ilerleme referansi
        self.skip_armed = False        # kestirmenin uzun kolunda mi (en yuksek ilerlemenin altinda)

        self.sensor_count = max(MIN_SENSORS, min(MAX_SENSORS, int(sensor_count)))
        self.sensor_angles = sensor_angles(self.sensor_count)
        self.sensor_distances = [SENSOR_RANGE] * self.sensor_count
        need = self.sensor_count + 3
        if brain is None:
            brain = NeuralNetwork(input_size=need)
        elif brain.input_size != need or brain.hidden_size != HIDDEN_SIZE:
            brain = brain.resized(need, HIDDEN_SIZE)   # ogrenilmis agirliklari koru
        self.brain = brain
        self.prev_pos = (self.x, self.y)
        self.color = (random.randint(50, 255), random.randint(100, 255),
                      random.randint(150, 255))

    # ------------------------------------------------------------------
    def update(self, track, all_cars=None):
        if not self.alive:
            return

        self.lap_event = False
        self.time_alive += 1
        self.stall_timer += 1
        self.prev_pos = (self.x, self.y)
        rad_heading = math.radians(self.angle)

        # 1. Rota sorgusu: hangi yoldayiz, hangi katmandayiz, bitise ne kadar var
        sample = track.route.nearest(self.x, self.y, rad_heading, self.route_prev)
        if sample is None:
            self.alive = False
            return
        sx, sy, tx, ty, dist_to_goal, layer, sid, idx = sample
        self.layer = layer
        self.route_prev = (sid, idx)

        # Yol yonu ile aracin yonu ayni mi (ileri bakis icin)
        forward = (tx * math.cos(rad_heading) + ty * math.sin(rad_heading)) >= 0
        look = track.lookahead_point(sid, idx, forward)

        angle_to_target = math.degrees(math.atan2(look[1] - self.y, look[0] - self.x))
        angle_diff = (angle_to_target - self.angle + 180) % 360 - 180
        norm_angle_diff = angle_diff / 180.0

        # 2. YSA girdileri (10 girdi - eski beyinlerle ayni boyut)
        norm_sensors = [d / SENSOR_RANGE for d in self.sensor_distances]
        norm_speed = min(1.0, self.speed / 12.0)
        norm_slip = self.slip_angle / math.pi
        inputs = norm_sensors + [norm_speed, norm_slip, norm_angle_diff]
        raw_steering, raw_throttle = self.brain.forward(inputs)

        # Evrimlesen hiz siniri: ileri gaz bu degeri asamaz (geri vites/fren serbest).
        cap = getattr(self.brain, "speed_cap", 1.0)
        if raw_throttle > cap:
            raw_throttle = cap
        self.steering = raw_steering
        self.throttle = raw_throttle

        # 3. Fizik - artik GERI VITES var (cikmaz sokaktan cikabilmek icin).
        #    Dusuk hizda direksiyon zayiflar, yerinde donup kacamaz.
        steer_gain = 4.5 * min(1.0, 0.35 + self.speed / 6.0)
        self.angle += self.steering * steer_gain

        # Ileri giderken hafif rolanti surunmesi var (arac hic kimildamadan
        # bos yere hayatta kalmasin). Gercek geri vites ancak belirgin negatif
        # gazda devreye girer - cikmaz sokaktan geri cikabilmek icin.
        if self.throttle < -0.35:
            accel = (self.throttle + 0.35) * 0.33
        else:
            accel = max(0.08, self.throttle) * 0.45
        rad = math.radians(self.angle)

        self.vx += math.cos(rad) * accel
        self.vy += math.sin(rad) * accel

        current_speed = math.hypot(self.vx, self.vy)
        if current_speed > 0.05:
            move_angle = math.atan2(self.vy, self.vx)
            diff = rad - move_angle
            self.slip_angle = (diff + math.pi) % (2 * math.pi) - math.pi

        is_drifting = abs(self.slip_angle) > 0.35 and current_speed > 2.0
        lateral_grip = 0.09 if is_drifting else 0.26
        longitudinal_grip = 0.965

        # kayma yonu: geri giderken de dogru eksende tutulur
        sign = 1.0 if abs(self.slip_angle) < math.pi / 2 else -1.0
        target_vx = math.cos(rad) * current_speed * sign
        target_vy = math.sin(rad) * current_speed * sign

        self.vx = self.vx * (1 - lateral_grip) + target_vx * lateral_grip
        self.vy = self.vy * (1 - lateral_grip) + target_vy * lateral_grip
        self.vx *= longitudinal_grip
        self.vy *= longitudinal_grip
        self.speed = math.hypot(self.vx, self.vy)

        self.x += self.vx
        self.y += self.vy

        if is_drifting:
            # Gorsel efekt yok; drift puani fitness icin hesaplanmaya devam eder.
            self.drift_score += (abs(self.slip_angle) * self.speed) * 1.0

        # 4. Duvar carpismasi - SADECE kendi katmanindaki duvarlar
        new_pos = (self.x, self.y)
        for w in track.wall_grid.query(self.prev_pos, new_pos):
            if w[2] != self.layer:
                continue
            if segments_intersect(self.prev_pos, new_pos, w[0], w[1]):
                self.alive = False
                return

        self.cast_sensors(track.wall_grid)
        if min(self.sensor_distances) < 8.0:
            self.alive = False
            return

        # 5. Bitis cizgisi ve tur sayimi (sadece ileri yonde gecerse sayilir)
        if track.finish_line and segments_intersect(self.prev_pos, new_pos,
                                                    track.finish_line[0],
                                                    track.finish_line[1]):
            move = (self.x - self.prev_pos[0], self.y - self.prev_pos[1])
            fwd = math.radians(track.start_angle)
            if move[0] * math.cos(fwd) + move[1] * math.sin(fwd) > 0:
                if self.route_progress > track.lap_length * 0.6:
                    self.laps_completed += 1
                    self.lap_event = True
                    self.skip_armed = False
                    self.local_mark = None
                    self.prev_dist = None
                    self.route_progress = 0.0
                    self.stall_mark = 0.0
                    self.stall_timer = 0

        # 6. Ilerleme: "bitise kalan mesafenin azalmasi".
        #    Cikmaz sokakta kalan mesafe artar -> odul yok.
        #    Ayrilan yollarda kisa olan daha hizli odul verir.
        route_now = track.lap_length - dist_to_goal
        if route_now > self.route_progress and (route_now - self.route_progress) < MAX_ROUTE_JUMP:
            gained = route_now - self.stall_mark
            self.route_progress = route_now
            if gained >= MIN_PROGRESS_GAIN:
                self.stall_mark = route_now
                self.stall_timer = 0

        # 6b. Rota atlamasi (kestirme): kestirmenin girisinde 'bitise kalan mesafe' tek
        #     adimda kestirme kazanci kadar SICRAR; kestirmeyi kullanmayan arac, eski en
        #     yuksek ilerlemesini gecene kadar 'ilerlemiyor' gorunur ve stall sayaciyla
        #     yolun ortasinda olurdu. Sicrama gorulunce yerel bir referans kurulur: arac
        #     bu referanstan ileri dogru GERCEKTEN ilerlerse (>= MIN_PROGRESS_GAIN) sayac
        #     sifirlanir. Geri/ileri sallanarak sayaci sifirlamak mumkun degildir
        #     (referans sicramada yeniden kurulur, geri gitmek ilerleme sayilmaz).
        if self.prev_dist is not None:
            d = self.prev_dist - dist_to_goal
            if abs(d) >= ROUTE_SKIP_MIN and abs(d) < 0.6 * track.lap_length:
                self.local_mark = route_now
                self.skip_armed = d < 0                 # mesafe artti: kestirmeyi atladik
            elif self.skip_armed:
                if route_now >= self.route_progress:
                    self.skip_armed = False             # eski en yuksege yetisti: normal kural
                    self.local_mark = None
                elif self.local_mark is not None and \
                        route_now - self.local_mark >= MIN_PROGRESS_GAIN:
                    self.local_mark = route_now
                    self.stall_timer = 0
        self.prev_dist = dist_to_goal

        self.total_progress = self.laps_completed * track.lap_length + self.route_progress

        if self.stall_timer > STALL_LIMIT:
            self.alive = False
            return

    # ------------------------------------------------------------------
    def cast_sensors(self, wall_grid):
        origin = (self.x, self.y)
        for idx, s_angle in enumerate(self.sensor_angles):
            rad = math.radians(self.angle + s_angle)
            ray_end = (self.x + math.cos(rad) * SENSOR_RANGE,
                       self.y + math.sin(rad) * SENSOR_RANGE)

            min_dist = SENSOR_RANGE
            for w in wall_grid.query(origin, ray_end):
                if w[2] != self.layer:
                    continue          # kopru: diger katmanin duvarlari gorunmez
                dist = line_intersection(origin, ray_end, w[0], w[1])
                if dist is not None and dist < min_dist:
                    min_dist = dist

            self.sensor_distances[idx] = min_dist

    def draw(self, surface, track=None):
        if not self.alive:
            return
        # Kopru altinda kalma gorunurlugu artik Track.draw(cars=...) cizim sirasiyla cozuluyor.

        rad = math.radians(self.angle)
        color = (255, 140, 0) if abs(self.slip_angle) > 0.35 else self.color
        end_x = self.x + math.cos(rad) * 15
        end_y = self.y + math.sin(rad) * 15

        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), 7)
        pygame.draw.line(surface, (255, 255, 255), (self.x, self.y), (end_x, end_y), 2)

        if self.throttle < 0:
            bx = self.x - math.cos(rad) * 6
            by = self.y - math.sin(rad) * 6
            pygame.draw.circle(surface, (255, 0, 0), (int(bx), int(by)), 3)
