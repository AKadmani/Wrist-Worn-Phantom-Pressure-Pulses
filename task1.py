# task1_pygame.py
import json, os, csv, math, random, time, sys
from datetime import datetime
import pygame
import ardi
import argparse

# --- HVPS config ---
HV_FREQ_HZ = 2.0
HV_DUTY = 0.5
V_STRONG = 6000
V_WEAK = 4000
PHASE_FIRST_DEG = 43
CHANNEL_MAP = {"T": "ch2", "L": "ch3", "R": "ch1", "B": "ch4"}  # editable
ITI_SEC = 2.0

# ---------- config ----------
PARTICIPANT_ID = "P018"  # set per participant before you run
SESSION_ID = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
DATA_DIR = "data"
LAYOUT_PATH = "config/actuator_layout.json"
PLAN_PATH = "config/task1_plan.json"
SIGNALS_PATH = "config/task1_signals.json"
task1name = "task1"

#Resume control: default None. CLI overrides
RESUME = None # e.g. {"block": 2, "trial": 12}

parser = argparse.ArgumentParser()
parser.add_argument("--resume", nargs=2, type=int, metavar=("BLOCK","TRIAL"))
args, _ = parser.parse_known_args()
if args.resume:
    RESUME = {"block": args.resume[0], "trial": args.resume[1]}


# ---------- helpers ----------
def wrap360(deg: float) -> float:
    return (deg % 360.0 + 360.0) % 360.0


def delta_angle(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def polar_from_xy(x: float, y: float):
    ang = math.degrees(math.atan2(y, x))
    return wrap360(ang), math.hypot(x, y)


def ensure_csv_path():
    os.makedirs(os.path.join(DATA_DIR, PARTICIPANT_ID, task1name), exist_ok=True)
    base = os.path.join(DATA_DIR, PARTICIPANT_ID, task1name, f"task1_data_{SESSION_ID}.csv")
    # avoid accidental overwrite if you ever rerun the same PID
    if os.path.exists(base):
        base = os.path.join(DATA_DIR, PARTICIPANT_ID, task1name, f"task1_trials_{SESSION_ID}_redo.csv")
    return base


def load_json(p: str):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def level_to_volts(x: float) -> int:
    return V_STRONG if x >= 0.75 else (V_WEAK if x > 0 else 0)


def parse_order_from_id(cue_id: str):
    # e.g., "P06_TL_WS" -> "TL", "S01_T_S" -> "T"
    parts = cue_id.split("_")
    return list(parts[1]) if len(parts) > 1 else ["T", "L", "R", "B"]


def start_cue_hv(cue_sig: dict):
    order = parse_order_from_id(cue_sig["id"])
    act_list = [a for a in order if cue_sig[a] > 0]  # active in given order

    # zero everything first to avoid leftovers
    for k in ("T", "L", "R", "B"):
        CH[k].zero()

    for i, a in enumerate(act_list):
        volts = level_to_volts(cue_sig[a])
        phase = PHASE_FIRST_DEG if (len(act_list) >= 2 and i == 0) else 0
        CH[a].square(HV_FREQ_HZ, volts, HV_DUTY, phase=phase)


def stop_all_hv():
    for k in ("T", "L", "R", "B"):
        CH[k].zero()


# ---------- load configs ----------
layout = load_json(LAYOUT_PATH)
plan = load_json(PLAN_PATH)
signals = load_json(SIGNALS_PATH)

CARDINAL = {"R": 0.0, "T": 90.0, "L": 180.0, "B": 270.0}
ACT_ANGLES = [CARDINAL["R"], CARDINAL["T"], CARDINAL["L"], CARDINAL["B"]]

CIRCLE_R = float(layout["circle_radius_px"])
BLOCKS = int(plan["blocks"])
TPB = int(plan["trials_per_block"])
STRENGTHS = list(map(float, plan["strengths"]))
TRAINING_TRIALS = int(plan.get("training_trials", 6))
random.seed(int(plan["random_seed"]))

# ---------- pygame init ----------
pygame.init()
FLAGS = pygame.FULLSCREEN  # set to 0 if you prefer windowed
screen = pygame.display.set_mode((0, 0), FLAGS)
W, H = screen.get_size()
CENTER = (W // 2, H // 2)
clock = pygame.time.Clock()
pygame.mouse.set_visible(True)
psu = ardi.autoconnect()
CH = {k: psu.channels[v] for k, v in CHANNEL_MAP.items()}

# fonts
def make_font(size):
    try:
        return pygame.font.SysFont("arial", size)
    except:
        return pygame.font.Font(None, size)


font_small = make_font(20)
font_med = make_font(26)
font_big = make_font(32)

# colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREY1 = (128, 128, 128)
GREY2 = (153, 153, 153)
GREY3 = (204, 204, 204)
BLUEHINT = (180, 180, 230)
DIM_RED = (150, 40, 40)

# ---------- precompute tick geometry ----------
tick_len = 18


def build_ticks():
    segs = []
    for ang in ACT_ANGLES:
        rad = math.radians(ang)
        sx = CENTER[0] + (CIRCLE_R - 22) * math.cos(rad)
        sy = CENTER[1] + (CIRCLE_R - 22) * math.sin(rad)
        ex = CENTER[0] + (CIRCLE_R - 4) * math.cos(rad)
        ey = CENTER[1] + (CIRCLE_R - 4) * math.sin(rad)
        segs.append(((sx, sy), (ex, ey)))
    return segs


tick_segs = build_ticks()

OUTER_RANGE_PX = 200.0
INNER_INSET_PX = 6.0


def draw_circle():
    pygame.draw.circle(screen, GREY1, CENTER, int(CIRCLE_R), width=2)


def draw_max_power_circle():
    # radius where strength = 1.0 (start of the white line)
    pygame.draw.circle(screen, DIM_RED, CENTER, int(CIRCLE_R + OUTER_RANGE_PX), width=1)


def draw_ticks():
    # for (sx, sy), (ex, ey) in tick_segs:
    #     pygame.draw.line(screen, GREY2, (sx, sy), (ex, ey), width=3)
    return


def draw_arrow_inward(gui_deg: float, strength01: float):
    s = max(0.0, min(1.0, strength01))
    rad = math.radians(gui_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    end_x = CENTER[0] + (CIRCLE_R - INNER_INSET_PX) * ux
    end_y = CENTER[1] + (CIRCLE_R - INNER_INSET_PX) * uy
    start_x = CENTER[0] + (CIRCLE_R + s * OUTER_RANGE_PX) * ux
    start_y = CENTER[1] + (CIRCLE_R + s * OUTER_RANGE_PX) * uy
    pygame.draw.line(screen, WHITE, (start_x, start_y), (end_x, end_y), width=6)
    pygame.draw.circle(screen, WHITE, (int(end_x), int(end_y)), 6)


def deg_gui_to_calibrated(gui_deg: float) -> float:
    return wrap360(gui_deg)


# ---------- data sink ----------
csv_path = ensure_csv_path()
write_header = not os.path.exists(csv_path)
f = open(csv_path, "a", newline="", encoding="utf-8", buffering=1)
w = csv.writer(f)
if write_header:
    w.writerow([
        "participant_id", "session_id", "timestamp_iso",
        "block_idx", "trial_idx", "mode",
        "cue_id", "cue_label", "cue_T", "cue_L", "cue_R", "cue_B",
        "selected_angle_deg", "selected_strength",
        "response_time_ms", "replay_count", "skipped"
    ])


def level_char(v):  # 1.0->S, 0.5->W, 0->0
    return "S" if v >= 0.75 else ("W" if v > 0 else "0")


def cue_label(sig):
    parts = []
    for k in ["T", "L", "R", "B"]:
        if sig[k] > 0:
            parts.append(f"{k} {level_char(sig[k])}")
    return ", ".join(parts) if parts else "none"


# ---------- testing order: Williams square, 4 distinct rows per participant ----------

WILLIAMS_BASE_ROW = 0  # set per participant: 0..19; >20 wraps (20->0, 21->1, ...)

def assert_20_signals(sig_list):
    if len(sig_list) != 20:
        raise ValueError(f"Expected 20 signals, got {len(sig_list)}")

def balanced_williams_rows(n: int):
    """Even-n balanced Latin (Williams) square, size n x n."""
    base = []
    for j in range(n):
        base.append(j // 2 if j % 2 == 0 else (n - 1 - j // 2))
    rows, rev = [], list(reversed(base))
    for i in range(n):
        src = base if (i % 2 == 0) else rev
        rows.append([(x + i) % n for x in src])
    return rows

def rotate(lst, k):
    k %= len(lst)
    return lst[k:] + lst[:k]

def avoid_boundary_repeat(prev_block, next_block):
    """Rotate next_block by +1 if last of prev == first of next."""
    if prev_block and next_block and prev_block[-1] == next_block[0]:
        return rotate(next_block, 1)
    return next_block

def make_training_sequence(signals, training_trials):
    """Familiarization: T_S, L_S, R_S, B_S + two adjacent SS pairs (TL, RB if present)."""
    def active_keys(sig): return [k for k in ("T","L","R","B") if sig[k] > 0]
    def is_strong(v): return v >= 0.75

    singles = []
    for k in ("T","L","R","B"):
        for s in signals:
            if active_keys(s) == [k] and is_strong(s[k]): singles.append(s); break

    wanted_pairs = [({"T":1,"L":1}, {"R":0,"B":0}), ({"R":1,"B":1}, {"T":0,"L":0})]
    pairs = []
    for want_on, want_off in wanted_pairs:
        for s in signals:
            ks = [k for k in ("T","L","R","B") if s[k] > 0]
            if len(ks)==2 and all(s[k]>=0.75 for k in want_on) and all(s[k]==0.0 for k in want_off):
                pairs.append(s); break

    base = singles + pairs
    seq = []
    for i in range(training_trials):
        seq.append(("training", base[i % len(base)]))
    return seq

def make_testing_sequence(signals, base_row_index, blocks):
    """Use 4 distinct Williams rows per participant: r, r+5, r+10, r+15 (mod 20)."""
    n = len(signals)
    rows = balanced_williams_rows(n)
    step = n // 4  # 5 for n=20
    blocks_idx = []
    prev = None
    for b in range(blocks):
        r = rows[(base_row_index + b*step) % n]
        r = avoid_boundary_repeat(prev, r)
        blocks_idx.append(r)
        prev = r
    seq = []
    for idxs in blocks_idx:
        for idx in idxs:
            seq.append(("testing", signals[idx]))
    return seq

# ---- build final sequence ----
assert_20_signals(signals)
sequence = []
sequence += make_training_sequence(signals, TRAINING_TRIALS)
sequence += make_testing_sequence(signals, base_row_index=WILLIAMS_BASE_ROW, blocks=BLOCKS)

TRAINING_LEN = len(make_training_sequence(signals, TRAINING_TRIALS))  # same inputs as used above
TOTAL_TEST_TRIALS = BLOCKS * TPB

def compute_start_index():
    if not RESUME:
        return 0  # start from training
    b = RESUME["block"]
    t = RESUME["trial"]
    if not (1 <= b <= BLOCKS and 1 <= t <= TPB):
        raise ValueError(f"Invalid --resume {b} {t}; must be 1≤block≤{BLOCKS}, 1≤trial≤{TPB}")
    return TRAINING_LEN + (b - 1) * TPB + (t - 1)

start_at = compute_start_index()


# ---------- draw text ----------
def draw_text(text, pos, font, color=WHITE, align="center"):
    surf = font.render(text, True, color)
    rect = surf.get_rect()
    if align == "center":
        rect.center = pos
    elif align == "left":
        rect.topleft = pos
    elif align == "right":
        rect.topright = pos
    screen.blit(surf, rect)


# ---------- between-block pause ----------
def pause_screen():
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit();
                sys.exit(0)
            if e.type == pygame.KEYDOWN:
                return
        screen.fill(BLACK)
        draw_circle()
        draw_max_power_circle()
        # draw_ticks()
        draw_text("Break — press any key to continue", (W // 2, H // 2), font_big, GREY3)
        pygame.display.flip()
        clock.tick(60)


# ---------- run ----------
try:
    for idx in range(start_at, len(sequence)):
        mode, cue_sig = sequence[idx]

        # derive block/trial for status + logging
        if mode == "testing":
            test_idx = idx - TRAINING_LEN  # 0-based across all testing trials
            block_idx = test_idx // TPB    # 0-based
            i = test_idx % TPB             # 0-based trial-in-block
            status_txt = f"Block {block_idx + 1}/{BLOCKS}   Trial {i + 1}/{TPB}"
        else:
            block_idx = 0
            i = 0
            status_txt = "Training"

        # --- per-trial state ---
        sel_has = False
        sel_angle_deg = 0.0
        sel_strength = 0.0
        replay_count = 0  # kept for logging; no SPACE replay now
        cant_tell = False
        trial_start = time.time()
        mouse_down = False

        # start continuous cue (HV runs until Enter or panic)
        start_cue_hv(cue_sig)

        # --- frame loop ---
        while True:
            done = False
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        raise KeyboardInterrupt
                    if e.key == pygame.K_s:
                        cant_tell = True
                    if e.key == pygame.K_BACKSPACE:
                        sel_has = False
                    if e.key == pygame.K_p:  # panic zero; stay in trial
                        stop_all_hv()
                    if e.key == pygame.K_RETURN:
                        done = True
                        stop_all_hv()  # stop cue on submit
                        break
                    if e.key == pygame.K_SPACE:
                        screenshot = pygame.Surface(screen.get_size())
                        screenshot.blit(screen, (0, 0))
                        pygame.image.save(screen, "screenshot.png")
                        print("screenshot saved")
                if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    mouse_down = True
                if e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                    mouse_down = False
            else:
                pass  # no break from event loop

            if mouse_down:
                mx, my = pygame.mouse.get_pos()
                vx, vy = mx - CENTER[0], my - CENTER[1]
                gui_deg, r = polar_from_xy(vx, vy)
                strength01 = 0.0 if r <= CIRCLE_R else min(1.0, (r - CIRCLE_R) / OUTER_RANGE_PX)
                sel_angle_deg = deg_gui_to_calibrated(gui_deg)
                sel_strength = strength01
                sel_has = True

            # draw frame
            screen.fill(BLACK)
            draw_circle()
            draw_max_power_circle()
            # draw_ticks()

            if mode == "training":
                draw_text("Click rim to set location; drag outward for strength; Enter = submit",
                          (W // 2, 60), font_med, BLUEHINT)

            if sel_has:
                gui_to_draw = wrap360(sel_angle_deg)
                draw_arrow_inward(gui_to_draw, sel_strength)
                draw_text(f"Angle: {sel_angle_deg:5.1f}° | Strength: {sel_strength * 100:5.1f}%",
                          (W - 320, 80), font_med, WHITE, align="left")

            draw_text(status_txt, (W // 2, H - 60), font_med, GREY3)
            pygame.display.flip()
            clock.tick(60)

            if done:
                break

        # --- log ---
        if cant_tell or not sel_has:
            s_angle, s_strength, skipped = "", "", 1
        else:
            s_angle = f"{sel_angle_deg:.2f}"
            s_strength = f"{sel_strength:.3f}"
            skipped = 0

        resp_ms = int((time.time() - trial_start) * 1000)
        ts = datetime.utcnow().isoformat()

        w.writerow([
            PARTICIPANT_ID, SESSION_ID, ts,
            (block_idx + 1 if mode == "testing" else 0),
            (i + 1 if mode == "testing" else 0),
            mode,
            cue_sig["id"], cue_label(cue_sig),
            f"{cue_sig['T']:.3f}", f"{cue_sig['L']:.3f}", f"{cue_sig['R']:.3f}", f"{cue_sig['B']:.3f}",
            s_angle, s_strength,
            resp_ms, replay_count, skipped
        ])

        # --- ITI (2 s by default via ITI_SEC) ---
        stop_all_hv()  # ensure silent during ITI
        t_end = pygame.time.get_ticks() + int(ITI_SEC * 1000)
        while pygame.time.get_ticks() < t_end:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    raise KeyboardInterrupt
            screen.fill(BLACK)
            draw_circle()
            draw_max_power_circle()
            # draw_ticks()
            pygame.display.flip()
            clock.tick(60)

        # --- between-block pause ---
        if mode == "testing":
            test_idx_plus_one = (idx + 1) - TRAINING_LEN
            if test_idx_plus_one > 0 and test_idx_plus_one % TPB == 0:
                pause_screen()

except KeyboardInterrupt:
    pass
finally:
    f.close()
    stop_all_hv()
    pygame.quit()
