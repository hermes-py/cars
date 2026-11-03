import math
import os
import random
import time
import pygame
from ai import NeuralNetwork, HIDDEN_SIZE, MIN_HIDDEN, MAX_HIDDEN, HIDDEN_STEP
from track import Track
from car import Car, DEFAULT_SENSORS, MIN_SENSORS, MAX_SENSORS
from ui import HUD

# Key bindings that are easy to remap
KEY_HIDDEN_MORE = pygame.K_k    # more hidden neurons (hold Shift for bigger steps)
KEY_HIDDEN_LESS = pygame.K_l    # fewer hidden neurons
KEY_LOAD = pygame.K_o           # load a saved brain

WIDTH, HEIGHT = 1920, 1080
FPS = 60
POPULATION_SIZE = 30
SAVE_FILENAME = "best_brain.json"
USE_SCALED_WINDOW = True        # True: 1920x1080 logical resolution, automatically fitted to small screens
AUTOSAVE_FILENAME = "autosave_brain.json"   # written automatically on level-up and on exit
TURBO_FRAME_BUDGET = 0.030      # simulation time per frame in turbo mode (seconds)

# Level-up criterion: if the best car completes this many laps in one generation
# and enough cars finish the lap count, the track gets harder.
MASTERY_LAPS = 2
MASTERY_FINISHERS = 3
MAX_GEN_STEPS = 4000            # a generation lasts at most this many steps
SURVIVOR_BONUS = 0.0            # reward added if the generation ends with a SINGLE survivor. Measured (4 seeds, 40k steps):
                                # 20000 -> avg. level 7.25, 0 -> 7.75: the bonus slowed training down, so it is OFF by default.
LOAD_MUTATE_RATE = 0.08         # mutation rate / magnitude of the copies derived from a loaded brain
LOAD_MUTATE_MAG = 0.15
STUCK_GENERATIONS = 60          # the track is swapped if the record has not been broken for this many generations
STUCK_SWAPS_BEFORE_DROP = 3     # if this many consecutive track swaps are not enough, the level drops
FRESH_AFTER = 8                 # random brains are added if the record has not been broken for this many generations
SPEED_EXPLORE_AFTER = 3         # the speed-limit gene is explored if the record has not been broken for this many generations
SPEED_EXPLORE_PROB = 0.5        # when stuck, this fraction of the children receives a gene mutation
SPEED_EXPLORE_SIGMA = 0.6       # when stuck, magnitude of the gene mutation (log scale)
SPEED_RECOVER_PROB = 0.3        # small-adjustment rate when the gene is below 1.0 (even if not stuck)
SPEED_RECOVER_SIGMA = 0.12


def mastery_requirement(level):
    """Requirement (laps, number of cars) for counting a track as 'beaten'. It gets stricter
    as the level rises: more cars are required to complete more laps (competitive population)."""
    laps = MASTERY_LAPS + (1 if level >= 15 else 0) + (1 if level >= 30 else 0)
    finishers = min(POPULATION_SIZE // 2, MASTERY_FINISHERS + level // 2)
    return laps, finishers


def create_population(track, brains=None, sensor_count=DEFAULT_SENSORS, hidden_size=HIDDEN_SIZE):
    cars = []
    for i in range(POPULATION_SIZE):
        brain = brains[i] if brains else None
        cars.append(Car(track.start_pos, track.start_angle, brain=brain, grid_index=i,
                        sensor_count=sensor_count, hidden_size=hidden_size))
    return cars


def fresh_count(stagnation):
    """Number of COMPLETELY RANDOM brains added to every generation.

    Measurement (22 generations): random brains live 73 steps on average and advance
    74 px (children 349 px, elites 718 px); 75% die before step 80. In other words these
    are the 'nonsense' cars that reverse or swerve left/right at once and die every
    generation. Diversity is only needed when the POPULATION IS STUCK: until then none
    is added."""
    if stagnation < FRESH_AFTER:
        return 0
    return 2 if stagnation < 2 * FRESH_AFTER else 3


def create_next_gen(sorted_cars, stagnation=0, input_size=10, hidden_size=HIDDEN_SIZE):
    """Elite + tournament selection + real crossover + mutation that grows during stagnation."""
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
    # Speed-limit gene: when stuck it is explored with BIG steps (once the throttle output
    # is saturated, weight mutation cannot change the speed: measured, throttle > 0.95 in
    # 71% of samples). If not stuck but the gene was already lowered, it can recover with
    # small adjustments. Otherwise the gene is never mutated: normal training behaviour
    # is preserved exactly.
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
        new_brains.append(NeuralNetwork(input_size=input_size, hidden_size=hidden_size))
    return new_brains


class Simulation:
    """Generation state, single-step simulation and automatic difficulty increase."""

    def __init__(self, track, auto_level=True):
        self.track = track
        self.sensor_count = DEFAULT_SENSORS
        self.hidden_size = HIDDEN_SIZE
        self.cars = create_population(track, sensor_count=self.sensor_count,
                                      hidden_size=self.hidden_size)
        self.generation = 1
        self.level = track.level
        self.auto_level = auto_level
        self.custom_track = False        # no level-up on a track drawn in the editor
        self.best_all_time_score = 0
        self.best_all_time_drift = 0
        self.best_level_progress = 0.0   # best progress on this track
        self.last_gen_progress = 0.0
        self.last_gen_laps = 0
        self.stagnation = 0
        self.level_up_message = 0        # how many frames to show on the HUD
        self.gen_steps = 0
        self.note = ""
        self.note_timer = 0
        self.stuck_swaps = 0
        self.total_swaps = 0
        self.gen_culls = 0             # cars eliminated this generation for falling a lap behind
        self.total_culls = 0
        self.best_brain = None         # brain of the last generation's winner (used for saving)
        self.pending_autosave = False  # level-up happened: the main loop should autosave

    def reset_population(self, brains=None):
        self.cars = create_population(self.track, brains, self.sensor_count, self.hidden_size)
        self.gen_steps = 0
        self.gen_culls = 0

    def tick_timers(self):
        """HUD message counters. Called every frame (keeps running while graphics are hidden)."""
        if self.level_up_message > 0:
            self.level_up_message -= 1
        if self.note_timer > 0:
            self.note_timer -= 1

    def set_note(self, text, frames=240):
        self.note = text
        self.note_timer = frames

    def load_brain(self, brain):
        """Builds a new population from a loaded brain: one EXACT copy and the rest slightly
        mutated copies. (Previously all 30 cars shared the same brain object: the first
        generation was 30 identical attempts with no diversity.)"""
        self.sensor_count = max(MIN_SENSORS, min(MAX_SENSORS, brain.input_size - 3))
        self.hidden_size = max(MIN_HIDDEN, min(MAX_HIDDEN, brain.hidden_size))
        base = brain.resized(self.sensor_count + 3, self.hidden_size)
        brains = [base.clone()]
        while len(brains) < POPULATION_SIZE:
            child = base.clone()
            child.mutate(rate=LOAD_MUTATE_RATE, magnitude=LOAD_MUTATE_MAG)
            brains.append(child)
        self.reset_population(brains)
        self.stagnation = 0
        self.best_brain = base

    def set_sensor_count(self, count):
        """Changes the sensor count INSTANTLY: the population restarts with its current brains
        (the brains are adapted to the new input size, what was learned is kept)."""
        count = max(MIN_SENSORS, min(MAX_SENSORS, int(count)))
        if count == self.sensor_count:
            return
        self.sensor_count = count
        self.reset_population([c.brain for c in self.cars])
        self.stagnation = 0
        self.set_note(f"Sensors: {count}", 180)

    def set_hidden_size(self, size):
        """Changes the number of hidden neurons INSTANTLY: the population restarts with its
        current brains, resized to the new layer. Growing is lossless (the new neurons start
        with zero output weights, so every brain behaves exactly as before); shrinking drops
        the surplus neurons from the end (behaviour may change)."""
        size = max(MIN_HIDDEN, min(MAX_HIDDEN, int(size)))
        if size == self.hidden_size:
            return
        self.hidden_size = size
        self.reset_population([c.brain for c in self.cars])
        self.stagnation = 0
        self.set_note(f"Hidden neurons: {size}", 180)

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
        """LAP CULLING: if, among the living cars, a SINGLE car has completed the fewest laps
        and everyone else is at least one lap ahead of it, that car is eliminated.
        (If everyone has done 3 laps and one is still on 2, the one on 2 is eliminated:
        when the 'second to last' car completes a lap, the last one is eliminated.) If the
        new lowest is also alone and behind, the culling chains on. Returns the number of
        cars eliminated in this call."""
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
        """Advances the simulation by one step. Returns True when the generation has ended."""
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

        # --- generation finished ---
        lap_len = max(1.0, track.lap_length)
        for c in cars:
            avg_speed = c.total_progress / max(1, c.time_alive)
            c.fitness = ((c.total_progress / lap_len) * 20000.0
                         + avg_speed * 150.0
                         + c.drift_score
                         - c.time_alive * 0.5
                         + c.laps_completed * 5000.0)

        # Last-survivor reward (SURVIVOR_BONUS): must be added AFTER fitness is computed.
        # (It used to be added before the computation and was immediately overwritten by '=':
        # the reward was effectively never given. Its effect has now been measured and it is
        # off by default.)
        if len(living) == 1 and SURVIVOR_BONUS:
            living[0].fitness += SURVIVOR_BONUS

        cars.sort(key=lambda c: c.fitness, reverse=True)
        self.best_brain = cars[0].brain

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
        new_brains = create_next_gen(cars, self.stagnation, self.sensor_count + 3, self.hidden_size)

        # --- make the track harder if it was earned ---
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
            self.pending_autosave = True
        elif (self.auto_level and not self.custom_track
              and self.stagnation >= STUCK_GENERATIONS):
            # Stuck: this track is too hard for this population or an unlucky geometry.
            # First try a new track at the same level; if that fails, drop the level by one.
            self.stuck_swaps += 1
            self.total_swaps += 1
            if self.stuck_swaps >= STUCK_SWAPS_BEFORE_DROP and self.level > 0:
                self.level -= 1
                self.stuck_swaps = 0
                self.set_note(f"Stuck: level dropped to {self.level}", 300)
            else:
                self.set_note(f"Stuck: new track for level {self.level}", 300)
            self.track.generate_track(self.level)
            self.best_level_progress = 0.0
            self.stagnation = 0
        self.reset_population(new_brains)
        return True


# ----------------------------------------------------------------------
class Editor:
    """Multi-stroke track editor.

    - Hold the left button + drag: draw a road stroke. Releasing the MOUSE ends the stroke.
    - Press again and draw elsewhere: a SEPARATE road (side road / dead end).
    - If you release the first stroke NEAR the start point (green ring) it becomes a
      closed loop (the main circuit). You can wind the road 2-3 times before joining it
      back: passing over the start does not close it, it closes only where you RELEASE.
    - If the end of a new road is near an existing road (yellow ring) it becomes a
      JUNCTION there.
    - If two roads cross, the later one passes OVER (bridge) - figure-8, spirals possible.
    - Roads that are not connected to anything are dropped when the track is built
      (they would be unreachable).
    """
    SNAP_SHOW = 48.0
    CLOSE_DIST = 50.0

    def __init__(self):
        self.strokes = []          # completed: {"points", "widths", "closed"}
        self.cur_pts = []
        self.cur_w = []
        self.drawing = False
        self.pending_end = None
        self.width = 40
        self.status = "Draw the main circuit; RELEASE near the start ring = closed loop"

    def clear(self):
        self.strokes.clear()
        self.cur_pts.clear()
        self.cur_w.clear()
        self.drawing = False
        self.pending_end = None
        self.status = "Cleared - draw the main circuit"

    def undo(self):
        if self.pending_end is not None:
            self.pending_end = None
            self.status = "End selection cancelled"
        elif self.drawing:
            self.drawing = False
            self.cur_pts.clear()
            self.cur_w.clear()
            self.status = "Drawing cancelled"
        elif self.strokes:
            self.strokes.pop()
            self.status = "Last road removed"

    def has_loop(self):
        return any(s["closed"] for s in self.strokes)

    def load_strokes(self, strokes):
        """Loads the strokes into the editor to edit the existing track (takes a copy)."""
        self.strokes = [{"points": [tuple(p) for p in s["points"]],
                         "widths": list(s["widths"]),
                         "closed": bool(s["closed"])} for s in strokes]
        self.cur_pts, self.cur_w, self.drawing = [], [], False
        self.pending_end = None
        self.status = (f"Current track loaded ({len(self.strokes)} strokes) - edit it, "
                       f"[ENTER] to apply")

    def free_ends(self):
        """End points of open roads: (stroke idx, 0 or -1, point).
        Ends that are attached to another road (junctions) are not included."""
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
        """The free (orange) end closest to the mouse position, or None."""
        best, bd = None, radius
        for si, e, p in self.free_ends():
            d = math.hypot(pos[0] - p[0], pos[1] - p[1])
            if d < bd:
                bd, best = d, (si, e)
        return best

    def connect_end(self, pos):
        """Selects orange ends one after another and joins them. Picking ends of two
        different roads makes a single road; picking both ends of the same road CLOSES it."""
        hit = self.end_at(pos)
        if hit is None:
            return False
        if self.pending_end is None:
            self.pending_end = hit
            self.status = "First end selected - click the second orange end to join (right click: cancel)"
            return True
        if self.pending_end == hit:
            self.pending_end = None
            self.status = "End selection cancelled"
            return True
        (sa, ea), (sb, eb) = self.pending_end, hit
        self.pending_end = None
        A, B = self.strokes[sa], self.strokes[sb]
        if sa == sb:
            # both ends of the same road: closed loop
            if len(A["points"]) < 4:
                self.status = "Road too short, could not be closed"
                return True
            A["closed"] = True
            self.status = "Road CLOSED (loop) - [ENTER] to apply"
            return True
        # two different roads: append A's end to B's end
        pa = list(A["points"]); wa = list(A["widths"])
        pb = list(B["points"]); wb = list(B["widths"])
        if ea == 0:                     # reverse A: the connected end goes last
            pa.reverse(); wa.reverse()
        if eb == -1:                    # reverse B: the connected end goes first
            pb.reverse(); wb.reverse()
        # join directly without adding an intermediate point; the gap between the two ends
        # is filled linearly during resampling.
        merged = {"points": pa + pb, "widths": wa + wb, "closed": False}
        keep = [s for i, s in enumerate(self.strokes) if i not in (sa, sb)]
        keep.append(merged)
        self.strokes = keep
        self.status = "Two roads joined - [ENTER] to apply"
        return True

    def begin(self, pos):
        self.drawing = True
        self.cur_pts = [pos]
        self.cur_w = [self.width]

    def motion(self, pos):
        """Mouse is being dragged; adds a point once it has moved far enough."""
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
        """Mouse released: finish the stroke. Near the start it becomes a closed loop."""
        if not self.drawing:
            return
        closed = self.near_start(pos)
        if not closed and self.cur_pts:
            last = self.cur_pts[-1]
            if math.hypot(pos[0] - last[0], pos[1] - last[1]) > 6:
                self.cur_pts.append(pos)          # make the end of the road land exactly where the mouse was released
                self.cur_w.append(self.width)
        self.finish(closed)

    def finish(self, closed=False):
        self.drawing = False
        pts, ws = self.cur_pts, self.cur_w
        self.cur_pts, self.cur_w = [], []
        if len(pts) < (4 if closed else 2):
            self.status = "Stroke too short, ignored"
            return
        self.strokes.append({"points": pts, "widths": ws, "closed": closed})
        if closed:
            self.status = f"Main circuit added ({len(self.strokes)} strokes) - [ENTER] to apply"
        elif not self.has_loop():
            self.status = "Open road added - but a CLOSED main circuit is needed first"
        else:
            self.status = f"Road added ({len(self.strokes)} strokes) - [ENTER] to apply"

    def snap_target(self, pos):
        """If the mouse is near an existing road, returns that point (junction preview)."""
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

        # Free (orange) ends: only those NOT CONNECTED to another road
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
def create_window():
    """1080p logical-resolution window. SCALED+RESIZABLE lets the window fit small
    screens and scales mouse coordinates automatically; if unsupported (old pygame /
    driver problem) it falls back to a plain window."""
    if USE_SCALED_WINDOW:
        try:
            return pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED | pygame.RESIZABLE)
        except (pygame.error, AttributeError):
            pass
    return pygame.display.set_mode((WIDTH, HEIGHT))


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def build_stats(sim, track, editor, clock, paused, gfx_hidden):
    return {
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
        "hidden": sim.hidden_size,
        # Speed-limit gene: value of the best brain (of the first car if there is none yet).
        # (Previously the value of an arbitrary car was shown in a generation whose fitness was still 0.)
        "speed_cap": (getattr(sim.best_brain, "speed_cap", 1.0) if sim.best_brain is not None
                      else (sim.cars[0].brain.speed_cap if sim.cars else 1.0)),
        "culls": sim.gen_culls,
        "total_culls": sim.total_culls,
        "paused": paused,
        "gfx_hidden": gfx_hidden,
    }


def autosave(sim, note=True):
    """Writes the best brain to the autosave file (on level-up and on exit)."""
    if sim.best_brain is None:
        return
    if sim.best_brain.save_to_file(AUTOSAVE_FILENAME) and note:
        sim.set_note(f"Autosaved: {AUTOSAVE_FILENAME}", 180)


def main():
    pygame.init()
    screen = create_window()
    pygame.display.set_caption("AI Drift Racer - 1080p")
    clock = pygame.time.Clock()
    hud = HUD()

    track = Track(WIDTH, HEIGHT)
    sim = Simulation(track)
    editor = Editor()

    turbo_mode = False
    render_graphics = True
    editor_mode = False
    paused = False
    frame = 0

    running = True
    while running:
        clock.tick(FPS)
        frame += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEWHEEL and editor_mode:
                editor.width = max(20, min(80, editor.width + event.y * 3))

            elif event.type == pygame.MOUSEMOTION and editor_mode:
                editor.motion(event.pos)      # every mouse event: corners are not cut when drawing fast

            elif event.type == pygame.MOUSEBUTTONDOWN and editor_mode:
                if event.button == 1:
                    shift = pygame.key.get_mods() & pygame.KMOD_SHIFT
                    if shift or editor.pending_end is not None:
                        if not editor.connect_end(event.pos):
                            editor.status = "No orange (free) end nearby"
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
                            editor.clear()                  # Shift+E: blank canvas
                        else:
                            editor.load_strokes(track.export_strokes())

                elif editor_mode:
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if not editor.has_loop():
                            editor.status = "Draw a CLOSED main circuit first!"
                        elif track.build_from_strokes(editor.strokes, overlap_layers=True):
                            sim.custom_track = True
                            sim.auto_level = False       # do not auto-change a custom track
                            sim.best_level_progress = 0.0
                            sim.stagnation = 0
                            sim.reset_population([c.brain for c in sim.cars])
                            note = (f"Custom track: {plural(len(track.strokes), 'road')}, "
                                    f"{plural(len(track.junctions), 'junction')}, {plural(len(track.crossings), 'bridge')}")
                            if track.layer_method != "crossing":
                                note += " | overlapping roads were layered (spiral / bridge)"
                            if track.dropped_strokes:
                                note += f" | {plural(track.dropped_strokes, 'unconnected road')} dropped"
                            if track.folds:
                                note += f" | WARNING: {track.folds} crossing walls"
                            if track.drive_issues:
                                note += (f" | WARNING: wall too close to the road at {track.drive_issues} points "
                                         f"(widen the junction mouth / move the end away)")
                            if track.junction_mismatch:
                                note += (f" | WARNING: {track.junction_mismatch} junctions lie on / under a bridge "
                                         f"- move the connection off the bridge")
                            sim.set_note(note, 420)
                            editor_mode = False
                        else:
                            # if build_from_strokes fails the previous track is kept as it was
                            editor.status = ("Track could not be built (previous track kept) - "
                                             "close the circuit / connect the roads")
                    elif event.key == pygame.K_BACKSPACE:
                        editor.undo()
                    elif event.key == pygame.K_c:
                        editor.clear()

                else:
                    if event.key == pygame.K_s:
                        if sim.best_brain is None:
                            sim.set_note("No generation completed yet: there is no trained network to save", 200)
                        elif sim.best_brain.save_to_file(SAVE_FILENAME):
                            sim.set_note(f"Saved: {SAVE_FILENAME}", 180)
                        else:
                            sim.set_note("Save FAILED (details in the console)", 240)

                    elif event.key == KEY_LOAD:
                        loaded_brain = NeuralNetwork.load_from_file(SAVE_FILENAME)
                        src = SAVE_FILENAME
                        if loaded_brain is None and os.path.exists(AUTOSAVE_FILENAME):
                            loaded_brain = NeuralNetwork.load_from_file(AUTOSAVE_FILENAME)
                            src = AUTOSAVE_FILENAME
                        if loaded_brain is not None:
                            sim.load_brain(loaded_brain)
                            sim.set_note(f"Loaded: {src} ({sim.sensor_count} sensors, {sim.hidden_size} hidden neurons)", 200)
                        else:
                            sim.set_note(f"Could not load: '{SAVE_FILENAME}' is missing or corrupt", 240)

                    elif event.key in (pygame.K_p, pygame.K_SPACE):
                        paused = not paused

                    elif event.key == pygame.K_t:
                        turbo_mode = not turbo_mode

                    elif event.key == pygame.K_h:
                        render_graphics = not render_graphics

                    elif event.key == pygame.K_r:
                        sim.new_track()

                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_UP):
                        sim.new_track(level=sim.level + 1)

                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_DOWN):
                        sim.new_track(level=max(0, sim.level - 1))

                    elif event.key == pygame.K_a:
                        sim.auto_level = not sim.auto_level

                    elif event.key == pygame.K_RIGHT:
                        sim.set_sensor_count(sim.sensor_count + 2)

                    elif event.key == pygame.K_LEFT:
                        sim.set_sensor_count(sim.sensor_count - 2)

                    elif event.key in (KEY_HIDDEN_MORE, KEY_HIDDEN_LESS):
                        step = HIDDEN_STEP * (4 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1)
                        sim.set_hidden_size(sim.hidden_size + (step if event.key == KEY_HIDDEN_MORE else -step))

        if editor_mode and editor.drawing:
            editor.motion(pygame.mouse.get_pos())

        sim.tick_timers()                 # keeps running while graphics are hidden
        if sim.pending_autosave:
            sim.pending_autosave = False
            autosave(sim)

        if not editor_mode and not paused:
            if turbo_mode:
                deadline = time.perf_counter() + TURBO_FRAME_BUDGET
                while time.perf_counter() < deadline:
                    sim.step()
            else:
                sim.step()

        gfx = render_graphics or editor_mode          # drawing is always on in the editor
        if gfx or frame % 12 == 0:
            screen.fill((20, 22, 28))
            if gfx:
                if editor_mode:
                    track.draw(screen)
                    editor.draw(screen, pygame.mouse.get_pos())
                else:
                    track.draw(screen, sim.cars)      # cars are drawn together with their layers
            # While graphics are hidden only the HUD is drawn, rarely (so the screen does not look frozen).
            alive_count = sum(1 for c in sim.cars if c.alive)
            hud.draw(screen, sim.generation, alive_count, POPULATION_SIZE,
                     sim.best_all_time_score, sim.best_all_time_drift,
                     turbo_mode, editor_mode, editor.width, editor.drawing,
                     stats=build_stats(sim, track, editor, clock, paused, not gfx))
            pygame.display.flip()

    autosave(sim, note=False)         # so that training is not lost on close
    pygame.quit()


if __name__ == "__main__":
    main()
