# ardi_listener_json.py
import socket, json
import ardi

UDP_PORT = 7000
psu = ardi.autoconnect()
CHMAP = {"T":"ch2","L":"ch3","R":"ch1","B":"ch4"}
CH = {k: psu.channels[v] for k,v in CHMAP.items()}

V_STRONG = 6000
V_WEAK   = 4000

def level_to_v(x): return V_STRONG if x >= 0.75 else (V_WEAK if x > 0 else 0)

def parse_order(cue_id: str):
    # e.g., "P10_TL_WS" -> "TL"; "S01_T_S" -> "T"
    tokens = cue_id.split("_")
    for tok in tokens:
        if set(tok) <= set("TLRB") and tok:
            return list(tok)
    return ["T","L","R","B"]

def start_cue(payload: dict):
    cue_id = payload["id"]
    order  = parse_order(cue_id)
    actives = [a for a in order if payload.get(a,0) > 0]
    # zero all first
    for k in "TLRB":
        try: CH[k].zero()
        except Exception: pass
    # drive
    for i,a in enumerate(actives):
        v = level_to_v(float(payload[a]))
        phase = float(payload.get("phase_first_deg", 40.0)) if (len(actives)>=2 and i==0) else 0.0
        CH[a].square(float(payload.get("freq",2.0)), v, float(payload.get("duty",0.5)), phase=phase)

def stop_all():
    for k in "TLRB":
        try: CH[k].zero()
        except Exception: pass

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", UDP_PORT))
print("ARDI listener on UDP", UDP_PORT)

while True:
    data, _ = sock.recvfrom(4096)
    try:
        msg = json.loads(data.decode("utf-8"))
    except Exception:
        continue
    cmd = msg.get("cmd","")
    if cmd == "start":
        start_cue(msg)
    elif cmd == "stop" or cmd == "panic":
        stop_all()
