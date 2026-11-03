# AI Drift Racer

A neuroevolution playground: a population of small neural-network "drivers" learns to race around procedurally generated tracks — with junctions, dead ends, forking roads and bridges — using nothing but ray sensors and a genetic algorithm. No training data, no backpropagation: cars that get further survive and breed, the rest are discarded.

Built with **Python, pygame and NumPy**.

![ss](screenshot.png)

## Features

- **Neuroevolution from scratch** – one hidden layer (`tanh`), elitism, tournament selection, uniform crossover and a mutation rate that grows when training stagnates.
- **Drift-capable car physics** – separate lateral grip for sliding vs. gripping, speed-dependent steering and a real reverse gear, so cars can learn to back out of dead ends.
- **Procedural tracks with automatic difficulty** – tracks get narrower and twistier with each level; hairpins, figure-8 bridges, forking roads and dead ends appear later. Beat a track and the next, harder one is generated.
- **Multi-layer tracks (bridges)** – a car only sees the walls of its own layer, so crossing under a bridge does not confuse its sensors.
- **Route-graph progress** – reward is the reduction of the *distance remaining to the finish* along the route graph, so entering a dead end earns nothing and the shorter of two forking roads pays off faster.
- **Built-in map editor** – draw your own circuits, side roads, dead ends, junctions, figure-8s and spirals with the mouse.
- **Live-tunable network** – change the number of sensors (7–31) and hidden neurons (8–256) while training; learned weights are kept.
- **Fast** – ray casting is vectorised with NumPy; a turbo mode runs the simulation on a per-frame time budget and a headless-graphics mode skips rendering entirely.
- **Save / load** brains as JSON, with automatic saves on level-up and on exit.

## Quick start

**Requirements:** Python 3.8+ (tested on 3.12), `pygame` >= 2.0, `numpy`.

```bash
git clone <your-repo-url>
cd <your-repo>
pip install -r requirements.txt
python main.py
```

The window opens at a 1920×1080 logical resolution and is scaled to fit smaller screens (see [Troubleshooting](#troubleshooting)).

## Controls

### Simulation

| Key | Action |
|-----|--------|
| `E` | Open the map editor with the current track loaded (`Shift+E` = blank canvas) |
| `R` | Generate a new track at the same level |
| `+` / `-` or `↑` / `↓` | Raise / lower the difficulty level |
| `A` | Toggle automatic difficulty (level up when the track is beaten) |
| `←` / `→` | Fewer / more sensors (7–31, step 2) |
| `K` / `L` | **More / fewer hidden neurons** (8–256, step 8; hold `Shift` for steps of 32) |
| `T` | Turbo mode (simulation runs on a per-frame time budget) |
| `H` | Hide / show graphics (the HUD keeps updating; fastest way to train) |
| `P` or `Space` | Pause / resume |
| `S` | Save the best brain to `best_brain.json` |
| `O` | Load `best_brain.json` (falls back to `autosave_brain.json`) |

Changing the sensor or hidden-neuron count restarts the current generation with the existing brains adapted to the new size. Growing the hidden layer is lossless (the new neurons start with zero output weights, so every brain behaves exactly as before); shrinking drops neurons from the end and may change behaviour.

### Map editor

| Input | Action |
|-------|--------|
| Left click + drag | Draw a road. Releasing the mouse ends the stroke |
| Release near the green ring | Closes the **main circuit** (the first closed stroke; the start/finish line sits on it) |
| Draw again | A separate road: side road or dead end |
| Move a road end onto another road | Becomes a **junction** (yellow ring) |
| `Shift` + click on two orange ends | Joins them (both ends of one road = closed loop) |
| Cross an existing road | The later road passes **over** it (bridge / figure-8 / spiral) |
| Mouse wheel | Road half-width (20–80 px) |
| Right click / `Backspace` | Undo the last road |
| `C` | Clear everything |
| `Enter` | Build the track and go back to the simulation |
| `E` | Leave the editor without applying |

Roads that cannot be reached from the main circuit are dropped when the track is built. If the editor detects problems (crossing walls, walls too close to the road, junctions on bridges) it shows a warning in the HUD.

## How it works

### The brain

A fully connected network with one hidden `tanh` layer (default 64 neurons) and no bias terms.

- **Inputs** (`sensors + 3`): the distance reported by each ray sensor (normalised by the 450 px range), the car's speed, its slip angle, and the angle to a look-ahead point on the route.
- **Outputs** (2): steering and throttle, both in [-1, 1].
- **Speed-limit gene**: each brain also carries an evolving cap on the forward throttle (0.12–1.0). Once the throttle output saturates, ordinary weight mutations cannot change the speed, so this gene is explored with larger multiplicative steps when training gets stuck.

### Fitness

```
fitness = laps_progress * 20000        # total route distance covered, in laps
        + avg_speed * 150
        + drift_score
        - time_alive * 0.5
        + laps_completed * 5000
```

Cars are eliminated on wall contact, when a sensor reads closer than 8 px, or after 200 steps without meaningful progress (a shortcut-aware stall detector so cars that skip a loop via a shortcut are not unfairly killed).

### Evolution

Population of 30 per generation:

1. The 2 best brains are copied unchanged (**elitism**).
2. The rest are produced by **uniform crossover** of two parents chosen by a 3-way **tournament** from the top third.
3. Children are mutated. The mutation rate/magnitude start at 8 % / 0.20 and grow up to 24 % / 0.60 as the best score stagnates.
4. Completely random brains are only injected when the population is stuck (after 8 stagnant generations), because measurements showed they almost never survive otherwise.
5. **Lap culling**: if exactly one living car is a full lap behind everyone else it is eliminated, which keeps slow cars from dragging a generation out.

### Automatic difficulty

A track counts as *beaten* when enough cars complete enough laps in one generation (2 laps, +1 at level 15 and again at level 30; the number of required finishers grows with the level). Then a harder track is generated. If the record is not broken for 60 generations, a new track is generated at the same level; after 3 such swaps in a row the level drops by one.

### Procedural tracks

Level parameters control road width (46 → 20 px half-width), number of curve harmonics, amplitude, curve sharpness, hairpins (from level 12), figure-8 bridges (from level 5), forking roads (from level 7) and dead ends (from level 8). Every generated track is audited for folded walls, walls too close to the drivable centre line and junction/bridge conflicts, and regenerated (with a progressively simpler variant if needed) until it passes.

### Performance

Almost all simulation time is spent casting sensor rays, so they are computed per car in a single vectorised NumPy operation over the walls of the car's layer. Wall collisions use a spatial grid, and the nearest-route-sample query uses a second grid.

## Configuration

Most tuning knobs are plain constants at the top of the modules.

| Constant | File | Default | Meaning |
|----------|------|---------|---------|
| `POPULATION_SIZE` | `main.py` | 30 | Cars per generation |
| `MAX_GEN_STEPS` | `main.py` | 4000 | Maximum steps per generation |
| `MASTERY_LAPS`, `MASTERY_FINISHERS` | `main.py` | 2, 3 | Base level-up criterion |
| `STUCK_GENERATIONS` | `main.py` | 60 | Generations without a new record before the track is swapped |
| `SURVIVOR_BONUS` | `main.py` | 0.0 | Extra fitness for a lone survivor (measured to slow training, so off) |
| `TURBO_FRAME_BUDGET` | `main.py` | 0.030 | Simulation seconds per frame in turbo mode |
| `USE_SCALED_WINDOW` | `main.py` | `True` | Scale the 1080p logical window to the screen |
| `KEY_HIDDEN_MORE/LESS`, `KEY_LOAD` | `main.py` | `K`, `L`, `O` | Remappable keys |
| `HIDDEN_SIZE`, `MIN_HIDDEN`, `MAX_HIDDEN`, `HIDDEN_STEP` | `ai.py` | 64, 8, 256, 8 | Hidden layer default, limits and key step |
| `MIN_SENSORS`, `MAX_SENSORS`, `DEFAULT_SENSORS`, `SENSOR_RANGE` | `car.py` | 7, 31, 15, 450 | Sensor configuration |
| `STALL_LIMIT` | `car.py` | 200 | Steps without progress before a car is eliminated |

## Saving and loading

`S` writes the best brain of the last completed generation to `best_brain.json` (the write is atomic, so a crash cannot corrupt an existing save). A brain is also written to `autosave_brain.json` whenever a track is beaten (with automatic difficulty on) and when the window is closed.

`O` loads `best_brain.json`, or `autosave_brain.json` if the former does not exist. The population is rebuilt from it — one exact copy plus slightly mutated copies — and the sensor and hidden-neuron counts of the file are adopted. Missing, corrupt or inconsistent files are rejected with a message instead of crashing.

The file is plain JSON:

```json
{
  "input_size": 18,
  "hidden_size": 64,
  "output_size": 2,
  "w1": [[...]],
  "w2": [[...]],
  "speed_cap": 1.0
}
```

## Project structure

| File | Purpose |
|------|---------|
| `main.py` | Entry point: simulation loop, generation handling, evolution, map editor, input handling |
| `car.py` | Car physics, sensors, route-progress and stall logic |
| `ai.py` | Neural network, crossover/mutation, resizing, save/load |
| `track.py` | Track model: stroke processing, walls, layers/bridges, route graph, procedural generation, rendering |
| `ui.py` | Heads-up display |

## Troubleshooting

- **The window is larger than my screen / mouse coordinates feel off** – the game uses pygame's `SCALED | RESIZABLE` window flags. If your driver or pygame version has problems with them, set `USE_SCALED_WINDOW = False` in `main.py`.
- **Training feels slow** – press `T` for turbo mode, and `H` to hide graphics. Fewer sensors and fewer hidden neurons also help.
- **`best_brain.json` loads but the cars drive differently** – the sensor count is restored from the file; if you changed it afterwards the network was adapted, not retrained.

## Ideas for further work

- Add a bias term to the network (currently the steering output is exactly 0 when all inputs are 0).
- Cap or normalise the drift term in the fitness function so very long generations cannot let it overshadow track progress.
- Headless training mode and command-line options (population size, seed, track level).
- Track export/import so custom circuits can be shared.
