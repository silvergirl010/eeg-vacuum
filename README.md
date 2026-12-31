# eeg-vacuum

EEG **motor-imagery** robot vacuum controller with Filter-Bank Riemannian decoding, real-time EOG/EMG/flatline artifact rejection, fail-closed safety gating, autonomous A* room navigation, and hardware back-ends for ESP32/Arduino and iRobot Roomba Open Interface.

> **Status: research prototype.** Verified with unit/integration tests, BrainFlow's synthetic board,
> circular-collision simulation, and mock hardware serial protocols; not yet validated on a physical
> headset, Roomba, or ESP32. Before connecting real hardware, run your own calibration (`calibrate.py`),
> verify cross-validated accuracy and false-command rate (`train.py`), and test with wheels off the floor.

> **Safety.** This is not a medical device or certified safety system. EEG decoding is slow and
> imperfect. Always keep a physical power cut-off within reach and never rely solely on the
> software e-stop. Do not operate near stairs, children, or pets without hardware cliff/bump protection.

## Architecture
```
EEG (BrainFlow) -> signal quality check (NaN / flatline / blink / EMG -> STOP)
  -> mains notch (50/60 Hz) + 8-30 Hz bandpass
  -> Filter-Bank Riemannian tangent space + Shrinkage LDA (+ optional Euclidean Alignment)
  -> safety gate (P_MIN, MARGIN, N_CONFIRM votes, MAX_MOVE_S lock, immediate E-STOP callback)
  -> robot back-end (SimRobot | SerialASCIIRobot + ACK | RoombaOIRobot)
```

| class | default command |
|---|---|
| left hand | LEFT |
| right hand | RIGHT |
| both feet | FORWARD |
| rest | STOP |

Separate left-foot / right-foot imagery is intentionally **not** used: the two foot areas lie
next to each other in the longitudinal fissure and cannot be separated reliably from scalp EEG.

### Back-ends & Navigation
- `sim`: 2-D occupancy-grid simulator with finite vacuum radius (`ROBOT_RADIUS_M = 0.17 m`), circular wall collision checks, line-of-sight path smoothing, custom `.json`/`.yaml` maps (`--map maps/apartment_example.json`), and a live two-panel BCI telemetry HUD.
- `serial`: ASCII protocol (`F`/`B`/`L`/`R`/`S`/`?`) to `firmware_esp32.ino` with `--serial-ack` bidirectional status replies (`OK <cmd> B<0|1> C<0|1> E<0|1>` / `HALT ...`), hardware bumper/cliff/e-stop pins, H-bridge direction dead-time, PWM speed cap, and strict watchdog.
- `roomba`: iRobot Open Interface (500/600/700 series, Create 2) over 5 V TTL serial. Fail-closed on silence/disconnect, wheel-drop blocks **all** movement directions, front bumper blocks `FORWARD`, optional `--roomba-cliffs` polls cliff packets 9–12, and speeds are clamped to `[-500, 500]` mm/s.
- `--mode goto`: choose a destination room by imagery (left/right hand = previous/next, feet held = confirm); A* planning + stuck/timeout guard drives there (requires robot pose: simulator or SLAM robot).

![simulated trip dock -> kitchen](docs/sim_goto.png)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v                                              # full unit & safety test suite
python selftest.py                                     # offline smoke test

# 1) Offline replay on public BCI Competition IV-2a (Session 1 -> Session 2)
python demo_offline.py --subject 1 --mode goto --decoder fb-riemann --align

# 2) Cross-session benchmark (synthetic offline or real BCI IV-2a)
python benchmark.py --synthetic --subjects 1 2 3
python benchmark.py --subjects 1 2 3 4 5 6 7 8 9 --out-md docs/benchmark_bci2a.md

# 3) Record your own calibration trials (drains buffer every trial; Ctrl+C saves partial progress)
python calibrate.py --board cyton --port COM3 --trials 40

# 4) Train & inspect grouped CV accuracy, kappa, and gated false-command rate
python train.py data/calib_*.npz --decoder fb-riemann --exclude-artifacts --out model.joblib

# 5) Run live closed loop
python run_live.py --board cyton --port COM3 --model model.joblib --robot sim --mode goto
python run_live.py --board cyton --port COM3 --model model.joblib --robot serial --robot-port COM5 --serial-ack
python run_live.py --board cyton --port COM3 --model model.joblib --robot roomba --robot-port COM6 --roomba-cliffs
```

Electrode names and powerline notch (`NOTCH_HZ = 50.0` or `60.0`) are configured in `config.py`. C3, Cz, and C4 must be covered.
Supported BrainFlow board aliases: `synthetic`, `cyton`, `cyton_daisy`, `cyton_wifi`, `cyton_daisy_wifi`, `ganglion`, `ganglion_wifi`, `ganglion_native`, `muse_2`, `muse_2_bled`, `muse_s`, `muse_s_bled`, `crown`, `unicorn`, or any raw integer BrainFlow board ID.

## Custom house maps
Pass `--map path/to/map.json` (or `.yaml`) to `run_live.py` or `demo_offline.py`. See `maps/apartment_example.json` for the schema (`cell_m`, `rooms`, and rectangular ASCII `grid` with `#` walls and `.` doorways).

## Real-hardware checklist
1. Verify `NOTCH_HZ` in `config.py` matches your local mains frequency (50 Hz EU/Asia/Iran, 60 Hz North America).
2. Confirm `train.py` reports **>= 65% CV accuracy** and low gated false-command rate before attaching motors.
3. Lift the robot so wheels spin freely off the ground before first live run.
4. For ESP32 (`firmware_esp32.ino`), verify motor direction pins, PWM duty (`MOTOR_DUTY`), and active-low bumper/cliff/e-stop switches before putting the robot on the floor.
5. Keep a physical kill switch within arm's reach; `s` + Enter (terminal) and `SPACE` (simulator) trigger immediate software E-STOP callbacks.

## Known limitations
- Real-headset + real-robot validation table still depends on running `benchmark.py` with MOABB / your own headset recordings:

| setup | subjects | accuracy (window level) | chance |
|---|---|---|---|
| BCI IV-2a, train day 1 -> test day 2 | _run `benchmark.py`_ | _todo_ | 25% |
| own headset, 4 classes, CV | _run `train.py`_ | _todo_ | 25% |

- `train.py` reports **within-session** StratifiedGroupKFold CV; cross-day accuracy will be lower unless multiple sessions are recorded or `--align` (Euclidean Alignment) is used.
- Artifact rejection uses fast time/frequency heuristics (flatline, peak-to-peak amplitude, 35–80 Hz EMG ratio) and fails closed to `STOP`; strong persistent jaw/neck tension will halt motion until relaxed.
- `--mode goto` needs a robot pose (simulator or SLAM robot).

## Privacy
EEG recordings and trained models are personal biometric data. `.gitignore` excludes
`data/`, `*.npz`, and `*.joblib`; keep it that way.

## Data
`demo_offline.py` and `benchmark.py` download BCI Competition IV dataset 2a through [MOABB](https://moabb.neurotechx.com);
the data are not redistributed here. Please cite the dataset and MOABB if you publish results.

## License
MIT (see `LICENSE`).
