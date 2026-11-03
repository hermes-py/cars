import math
import random

import numpy as np
import pygame
from ai import NeuralNetwork, HIDDEN_SIZE
from track import segments_intersect

SENSOR_RANGE = 450.0
MIN_SENSORS = 7
MAX_SENSORS = 31
DEFAULT_SENSORS = 15


def sensor_angles(count):
    """Sensor angles: dense towards the front, symmetric within -75..+75 degrees.
    For 7 sensors the old array ([-75,-45,-20,0,20,45,75]) is kept exactly."""
    count = max(MIN_SENSORS, min(MAX_SENSORS, int(count)))
    if count == 7:
        return [-75, -45, -20, 0, 20, 45, 75]
    half = count // 2
    out = []
    for k in range(1, half + 1):
        f = k / half
        out.append(75.0 * (f ** 1.35))       # dense near the centre, sparse at the edges
    angles = [-a for a in reversed(out)]
    if count % 2 == 1:
        angles.append(0.0)
    angles += out
    return angles


SENSOR_ANGLES = sensor_angles(DEFAULT_SENSORS)
STALL_LIMIT = 200          # a car is eliminated after this many steps without MEANINGFUL progress
MIN_PROGRESS_GAIN = 30.0   # minimum progress (px) needed to reset the stall counter
MAX_ROUTE_JUMP = 220.0     # maximum progress accepted in one step (prevents shortcut exploitation)
ROUTE_SKIP_MIN = 60.0      # a distance JUMP this large in one step = route skip (entering / leaving a shortcut).
                           # Cannot happen in normal driving: the car moves <= ~13 px per step.


class Car:
    def __init__(self, start_pos, start_angle, brain=None, grid_index=0,
                 sensor_count=DEFAULT_SENSORS, hidden_size=HIDDEN_SIZE):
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
        self.lap_event = False         # did the car complete a lap this step (used for lap culling)
        self.culled = False            # was it eliminated for falling a lap behind
        self.time_alive = 0

        self.layer = 0                 # 0 = ground, 1+ = on a bridge
        self.route_prev = None         # (road id, sample idx): keeps roads from being confused on bridges
        self.route_progress = 0.0      # route distance covered in the current lap
        self.total_progress = 0.0
        self.stall_timer = 0
        self.stall_mark = 0.0
        self.prev_dist = None          # 'distance to the finish' at the previous step
        self.local_mark = None         # local progress reference after a route skip
        self.skip_armed = False        # on the long arm of a shortcut (below the highest progress)?

        self.sensor_count = max(MIN_SENSORS, min(MAX_SENSORS, int(sensor_count)))
        self.sensor_angles = sensor_angles(self.sensor_count)
        self._sensor_offsets = np.radians(self.sensor_angles)   # ray angles (rad), not recomputed every step
        self.sensor_distances = [SENSOR_RANGE] * self.sensor_count
        need = self.sensor_count + 3
        if brain is None:
            brain = NeuralNetwork(input_size=need, hidden_size=hidden_size)
        elif brain.input_size != need or brain.hidden_size != hidden_size:
            brain = brain.resized(need, hidden_size)   # keep the learned weights
        self.brain = brain
        self.prev_pos = (self.x, self.y)
        self.color = (random.randint(50, 255), random.randint(100, 255),
                      random.randint(150, 255))

    # ------------------------------------------------------------------
    def update(self, track, all_cars=None):
        if not self.alive:
            return

        first_step = (self.time_alive == 0)
        self.lap_event = False
        self.time_alive += 1
        self.stall_timer += 1
        self.prev_pos = (self.x, self.y)
        rad_heading = math.radians(self.angle)

        # 1. Route query: which road are we on, which layer, how far to the finish
        sample = track.route.nearest(self.x, self.y, rad_heading, self.route_prev)
        if sample is None:
            self.alive = False
            return
        sx, sy, tx, ty, dist_to_goal, layer, sid, idx = sample
        self.layer = layer
        self.route_prev = (sid, idx)
        if first_step:
            self.cast_sensors(track)      # sensors at spawn time: the first decision must not be blind

        # Look-ahead target point along the route (towards the finish)
        look = track.lookahead_point(sid, idx)

        angle_to_target = math.degrees(math.atan2(look[1] - self.y, look[0] - self.x))
        angle_diff = (angle_to_target - self.angle + 180) % 360 - 180
        norm_angle_diff = angle_diff / 180.0

        # 2. NN inputs: [sensors..., speed, slip, angle_diff] (sensor_count + 3 inputs)
        norm_sensors = [d / SENSOR_RANGE for d in self.sensor_distances]
        norm_speed = min(1.0, self.speed / 12.0)
        norm_slip = self.slip_angle / math.pi
        inputs = norm_sensors + [norm_speed, norm_slip, norm_angle_diff]
        raw_steering, raw_throttle = self.brain.forward(inputs)

        # Evolving speed limit: forward throttle cannot exceed it (reverse / brake stay free).
        cap = getattr(self.brain, "speed_cap", 1.0)
        if raw_throttle > cap:
            raw_throttle = cap
        self.steering = raw_steering
        self.throttle = raw_throttle

        # 3. Physics - there is now a REVERSE gear (to get out of dead ends).
        # At low speed the steering weakens, so the car cannot spin in place to escape.
        steer_gain = 4.5 * min(1.0, 0.35 + self.speed / 6.0)
        self.angle += self.steering * steer_gain

        # While driving forward there is a slight idle creep (so a car cannot stay alive
        # without moving at all). Real reverse only engages at clearly negative
        # throttle - to be able to back out of a dead end.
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

        # slip direction: also kept on the correct axis when driving backwards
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
            # No visual effect; the drift score is still computed for fitness.
            self.drift_score += (abs(self.slip_angle) * self.speed) * 1.0

        # 4. Wall collision - ONLY walls on the car's own layer
        new_pos = (self.x, self.y)
        for w in track.wall_grid.query(self.prev_pos, new_pos):
            if w[2] != self.layer:
                continue
            if segments_intersect(self.prev_pos, new_pos, w[0], w[1]):
                self.alive = False
                return

        self.cast_sensors(track)
        if min(self.sensor_distances) < 8.0:
            self.alive = False
            return

        # 5. Finish line and lap counting (counts only when crossed in the forward direction)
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

        # 6. Progress: "decrease of the distance remaining to the finish".
        # In a dead end the remaining distance grows -> no reward.
        # On forking roads the shorter one pays off faster.
        route_now = track.lap_length - dist_to_goal
        if route_now > self.route_progress and (route_now - self.route_progress) < MAX_ROUTE_JUMP:
            gained = route_now - self.stall_mark
            self.route_progress = route_now
            if gained >= MIN_PROGRESS_GAIN:
                self.stall_mark = route_now
                self.stall_timer = 0

        # 6b. Route skip (shortcut): at a shortcut entrance the 'distance to the finish' JUMPS
        # by the shortcut's gain in a single step; a car that does not use the shortcut would
        # look 'stalled' until it passes its old highest progress and be killed by the stall
        # counter in the middle of the road. When a jump is seen, a local reference is set up:
        # if the car TRULY advances forward from this reference (>= MIN_PROGRESS_GAIN) the
        # counter is reset. Rocking back and forth cannot reset the counter (the reference
        # is re-established at the jump, and going backwards does not count as progress).
        if self.prev_dist is not None:
            d = self.prev_dist - dist_to_goal
            if abs(d) >= ROUTE_SKIP_MIN and abs(d) < 0.6 * track.lap_length:
                self.local_mark = route_now
                self.skip_armed = d < 0                 # distance grew: we skipped the shortcut
            elif self.skip_armed:
                if route_now >= self.route_progress:
                    self.skip_armed = False             # reached the old highest progress: normal rule again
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
    def cast_sensors(self, track):
        """Casts all sensor rays at once (numpy). Only walls on the car's OWN layer
        are seen (bridge: walls of the other layer are invisible)."""
        angles = math.radians(self.angle) + self._sensor_offsets
        self.sensor_distances = track.cast_rays(self.x, self.y, angles,
                                                self.layer, SENSOR_RANGE)

    def draw(self, surface, track=None):
        if not self.alive:
            return
        # Visibility under bridges is now handled by the draw order of Track.draw(cars=...).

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
