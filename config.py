"""Central settings. Edit this file, not the other scripts."""

# Signal and decoding
BAND = (8.0, 30.0)     # mu + beta band in Hz
FILTER_BANK = (        # sub-bands for Filter-Bank Riemannian decoding
    (8.0, 13.0),       # mu rhythm
    (13.0, 22.0),      # low beta
    (22.0, 30.0),      # high beta
    (8.0, 30.0),       # full sensorimotor mu+beta
)
NOTCH_HZ = 50.0        # powerline frequency (50.0 EU/Asia/Iran, 60.0 US, 0.0 = off)
NOTCH_Q = 15.0         # notch filter quality factor (settles cleanly on 2 s windows)
USE_CAR = False        # Common Average Reference (avoid on <=8ch motor-strip boards)
WINDOW_S = 2.0         # length of the sliding window the model sees
STEP_S = 0.25          # a new decision every STEP_S seconds

# Signal quality and artifact rejection (fail-closed to STOP)
ARTIFACT_MAX_PTP_UV = 200.0   # peak-to-peak uV threshold (eye blinks / pops / railing)
ARTIFACT_MIN_STD_UV = 0.5     # flatline / disconnected electrode threshold (uV)
ARTIFACT_EMG_RATIO = 2.5      # 35-80 Hz vs 8-30 Hz RMS ratio (jaw/neck clench)

# Live stream health
MAX_DATA_AGE_S = 1.0          # stall / disconnect timeout
MAX_FUTURE_SKEW_S = 1.0       # reject nonsensical future timestamps

# Electrodes (10-20 names for an 8-channel board; order must match board channels)
# Place electrodes over the sensorimotor strip (C3, Cz, and C4 are primary).
CHANNEL_NAMES = ["FC3", "FC4", "C3", "Cz", "C4", "CP3", "CP4", "Pz"]

# Class to robot command mapping
# Separate left-foot and right-foot imagery is unreliable from scalp EEG
# because both foot areas sit adjacent inside the longitudinal fissure.
MAP_OWN = {            # used with your own calibration (calibrate.py)
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "FORWARD",
    "rest": "STOP",
}
MAP_BNCI2014_001 = {   # used with the public BCI Competition IV-2a demo
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "FORWARD",
    "tongue": "BACKWARD",
}

# Safety gate (controller.py)
P_MIN = 0.55           # top-class probability below this  -> STOP
MARGIN = 0.15          # (top1 - top2) below this          -> STOP
N_CONFIRM = 3          # identical consecutive decisions needed before moving
MAX_MOVE_S = 6.0       # max continuous movement; a STOP decision re-arms it

# Simulator, navigation, and real robot
ROBOT_RADIUS_M = 0.17  # typical 34 cm vacuum cleaner radius in metres
NAV_STUCK_S = 8.0      # abort autonomous NAV if no progress for this many seconds
NAV_TIMEOUT_S = 120.0  # maximum duration for a single autonomous room trip
SPEED_MM_S = 150       # linear speed for RoombaOIRobot (keep it slow, max 500)
