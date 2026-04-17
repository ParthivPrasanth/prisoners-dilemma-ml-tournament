import secrets
import os
import glob
import json
import threading
import datetime
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

app = Flask(__name__)
app.config["SECRET_KEY"] = secrets.token_hex(32)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

latest_leaderboard_data = []
recent_events = []

# ──────────────────────────────────────────────────────────────────────────────
#  IN-MEMORY CACHE
#  The dashboard is read-only, so we pre-compute everything once at startup.
#  Requests then become pure dict lookups — no disk I/O on the hot path.
# ──────────────────────────────────────────────────────────────────────────────

_meta          = {"runs": [], "has_master": False, "timestamp": None}
_leaderboards  = {}          # run_id (str) -> list[dict]
_agent_details = {}          # (agent_id, run_id) -> response dict
_cache_event   = threading.Event()   # set when cache is ready


def _parse_interactions(filepath, agent_id=None):
    """
    Parse one interactions JSONL file.
    If agent_id is given, return data only for that agent.
    Otherwise return data for ALL agents (more efficient for bulk preload).
    Returns: dict {agent_id -> {quadrants, pairwise, round_actions}}
    """
    accum = {}
    with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            a1, a2 = rec.get("agent1"), rec.get("agent2")
            a1_act, a2_act = rec.get("agent1_action"), rec.get("agent2_action")
            a1_pay = rec.get("agent1_payoff", 0)
            a2_pay = rec.get("agent2_payoff", 0)
            rnd = rec.get("round", 0)

            for me, opp, my_act, opp_act, my_pay in [
                (a1, a2, a1_act, a2_act, a1_pay),
                (a2, a1, a2_act, a1_act, a2_pay),
            ]:
                if agent_id and me != agent_id:
                    continue
                if me not in accum:
                    accum[me] = {
                        "quadrants": {"CC": 0, "DC": 0, "CD": 0, "DD": 0},
                        "pairwise": {},
                        "round_actions": {},
                    }
                d = accum[me]
                d["round_actions"].setdefault(rnd, []).append(my_act)

                key = (
                    "CC" if my_act == "COOPERATE" and opp_act == "COOPERATE" else
                    "DC" if my_act == "DEFECT"    and opp_act == "COOPERATE" else
                    "CD" if my_act == "COOPERATE" and opp_act == "DEFECT"    else
                    "DD"
                )
                d["quadrants"][key] += 1

                pw = d["pairwise"].setdefault(opp, {"CC": 0, "DC": 0, "CD": 0, "DD": 0, "net_payoff": 0})
                pw["net_payoff"] += my_pay
                pw[key] += 1
    return accum


def _parse_rounds(filepath, agent_ids=None):
    """
    Parse a rounds JSONL file.
    Returns: dict {agent_id -> list[{round, elo, score}]}
    """
    timelines = {}
    with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rnd = rec.get("round", 0)
            for a in rec.get("agents", []):
                aid = a.get("agent_id")
                if agent_ids and aid not in agent_ids:
                    continue
                timelines.setdefault(aid, []).append({
                    "round": rnd,
                    "elo": a.get("elo", 1200),
                    "score": a.get("score", 0),
                })
    return timelines


def _build_cache():
    """
    Pre-loads and pre-computes all dashboard data into memory.
    Runs in a background thread at startup.
    """
    global _meta, _leaderboards, _agent_details

    log_dir = "logs"
    if not os.path.exists(log_dir):
        print("[Cache] No logs directory found — skipping cache build.")
        _cache_event.set()
        return

    print("[Cache] Building in-memory cache…")

    # ── 1. Discover runs & timestamp ─────────────────────────────────────────
    summary_files = glob.glob(os.path.join(log_dir, "summary_*.json"))
    rids, ts = set(), None
    for f in summary_files:
        bn = os.path.basename(f)
        if "master_" in bn:
            continue
        if "_run" in bn:
            rids.add(bn.split("_run")[-1].replace(".json", ""))
            if ts is None:
                ts = bn.split("summary_")[1].split("_run")[0]
        else:
            rids.add("1")
            if ts is None:
                ts = bn.split("summary_")[1].replace(".json", "")

    runs_sorted = sorted(list(rids), key=lambda x: int(x) if x.isdigit() else 0)
    has_master = bool(glob.glob(os.path.join(log_dir, "master_summary_*.json")))
    _meta = {"runs": runs_sorted, "has_master": has_master, "timestamp": ts}
    print(f"[Cache] Discovered {len(runs_sorted)} runs. Timestamp: {ts}")

    # ── 2. Pre-load leaderboards ─────────────────────────────────────────────
    for rid in runs_sorted:
        suffix = f"_run{rid}" if rid != "1" else ""
        if suffix:
            files = [f for f in summary_files if suffix in f]
        else:
            files = [f for f in summary_files if "_run" not in f and "master_" not in f]
        if not files:
            continue
        with open(files[0], "r") as fh:
            data = json.load(fh)
        agents = sorted(data.get("agents", []), key=lambda x: x.get("final_score", 0), reverse=True)
        _leaderboards[rid] = [{
            "agent_id": a["agent_id"],
            "original_strategy": a.get("original_strategy"),
            "score": a.get("final_score"),
            "elo": a.get("elo_rating"),
        } for a in agents]

    master_files = glob.glob(os.path.join(log_dir, "master_summary_*.json"))
    if master_files:
        with open(master_files[0], "r") as fh:
            ms = json.load(fh)
        _leaderboards["avg"] = ms.get("rankings", [])
    print(f"[Cache] {len(_leaderboards)} leaderboards loaded.")

    # ── 3. Pre-load individual run agent details ──────────────────────────────
    all_int_files = glob.glob(os.path.join(log_dir, "interactions_*.jsonl"))
    all_rnd_files = glob.glob(os.path.join(log_dir, "rounds_*.jsonl"))

    for rid in runs_sorted:
        suffix = f"_run{rid}" if rid != "1" else ""
        int_files = [f for f in all_int_files if (suffix in f if suffix else "_run" not in f)]
        rnd_files = [f for f in all_rnd_files if (suffix in f if suffix else "_run" not in f)]
        if not int_files:
            continue

        print(f"[Cache]  → Parsing run {rid} interactions…")
        int_data = _parse_interactions(int_files[0])

        timeline_data = {}
        if rnd_files:
            timeline_data = _parse_rounds(rnd_files[0])

        # Identity from summary
        if suffix:
            s_files = [f for f in summary_files if suffix in f]
        else:
            s_files = [f for f in summary_files if "_run" not in f and "master_" not in f]
        identity_map = {}
        if s_files:
            with open(s_files[0], "r") as fh:
                s_data = json.load(fh)
            for a in s_data.get("agents", []):
                identity_map[a["agent_id"]] = {
                    "original": a.get("original_strategy", "Unknown"),
                    "current": a.get("current_strategy", "Unknown"),
                }

        for agent_id, d in int_data.items():
            action_timeline = []
            for r in sorted(d["round_actions"].keys()):
                acts = d["round_actions"][r]
                action_timeline.append(max(set(acts), key=acts.count))
            id_info = identity_map.get(agent_id, {})
            _agent_details[(agent_id, rid)] = {
                "agent_id": agent_id,
                "original_strategy": id_info.get("original", "Unknown"),
                "current_strategy": id_info.get("current", "Unknown"),
                "action_timeline": action_timeline,
                "pairwise_stats": d["pairwise"],
                "quadrants": d["quadrants"],
                "timeline": timeline_data.get(agent_id, []),
            }

    # ── 4. Pre-compute AVERAGED agent details ─────────────────────────────────
    print("[Cache] Computing averaged agent details across all runs…")
    avg_accum = {}   # agent_id -> {quadrants, pairwise}
    total_runs = 0

    for int_file in all_int_files:
        total_runs += 1
        data = _parse_interactions(int_file)
        for agent_id, d in data.items():
            if agent_id not in avg_accum:
                avg_accum[agent_id] = {
                    "quadrants": {"CC": 0, "DC": 0, "CD": 0, "DD": 0},
                    "pairwise": {},
                }
            acc = avg_accum[agent_id]
            for k in d["quadrants"]:
                acc["quadrants"][k] += d["quadrants"][k]
            for opp, pw in d["pairwise"].items():
                ap = acc["pairwise"].setdefault(opp, {"CC": 0, "DC": 0, "CD": 0, "DD": 0, "net_payoff": 0})
                for k in pw:
                    ap[k] += pw[k]

    master_identity = {}
    if master_files:
        with open(master_files[0], "r") as fh:
            ms2 = json.load(fh)
        for a in ms2.get("rankings", []):
            master_identity[a["agent_id"]] = a.get("original_strategy", "Unknown")

    if total_runs > 0:
        for agent_id, acc in avg_accum.items():
            avg_quads = {k: round(v / total_runs, 1) for k, v in acc["quadrants"].items()}
            avg_pairwise = {
                opp: {k: round(v / total_runs, 1) for k, v in pw.items()}
                for opp, pw in acc["pairwise"].items()
            }
            _agent_details[(agent_id, "avg")] = {
                "agent_id": agent_id,
                "original_strategy": master_identity.get(agent_id, "Unknown"),
                "current_strategy": "Averaged Results",
                "action_timeline": [],
                "pairwise_stats": avg_pairwise,
                "quadrants": avg_quads,
                "timeline": [],
            }

    total_pairs = len(_agent_details)
    print(f"[Cache] ✅ Done. {total_pairs} agent-run pairs cached. Averaged across {total_runs} runs.")
    _cache_event.set()


# ─── Start cache build in background thread ───────────────────────────────────
threading.Thread(target=_build_cache, daemon=True, name="cache-builder").start()


# ──────────────────────────────────────────────────────────────────────────────
#  SOCKET.IO EVENTS
# ──────────────────────────────────────────────────────────────────────────────

@socketio.on("connect")
def on_connect():
    if latest_leaderboard_data:
        socketio.emit("leaderboard_update", latest_leaderboard_data, to=request.sid)
    for ev in recent_events[-50:]:
        socketio.emit("new_event", ev, to=request.sid)
    if _meta.get("has_master"):
        socketio.emit("new_event", {"message": "🏆 TOURNAMENT COMPLETE! Master Results Ready."}, to=request.sid)
    for rid in _meta.get("runs", []):
        socketio.emit("run_completed", {"run": rid}, to=request.sid)


# ──────────────────────────────────────────────────────────────────────────────
#  REST ENDPOINTS
# ──────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    _cache_event.wait(timeout=5)   # wait up to 5s for basic meta
    return render_template("index.html", runs=_meta["runs"], has_master=_meta["has_master"])


@app.route("/api/runs")
def get_available_runs():
    return jsonify({"runs": _meta["runs"], "has_master": _meta["has_master"]})


@app.route("/api/leaderboard")
def get_run_leaderboard():
    run_id = request.args.get("run", "live")
    if run_id == "live":
        return jsonify([])
    lb = _leaderboards.get(run_id)
    if lb is None:
        # Fallback: try reading from disk if cache not ready yet
        return jsonify({"error": f"No leaderboard for run {run_id}"}), 404
    return jsonify(lb)


@app.route("/api/agent/<path:agent_id>")
def get_agent_details(agent_id):
    run_id = request.args.get("run", "live")

    # Fast path: cache hit
    detail = _agent_details.get((agent_id, run_id))
    if detail is not None:
        return jsonify(detail)

    # Cache miss — either cache is still building or run_id is "live"
    if run_id == "live":
        return jsonify({"error": "Live mode — no detail data"}), 404

    if not _cache_event.is_set():
        return jsonify({"error": "Cache still loading, please try again in a moment"}), 503

    return jsonify({"error": f"No data found for agent '{agent_id}' in run '{run_id}'"}), 404


# ──────────────────────────────────────────────────────────────────────────────
#  CALLED BY TOURNAMENT ENGINE (live simulation mode)
# ──────────────────────────────────────────────────────────────────────────────

def emit_leaderboard(leaderboard_data):
    global latest_leaderboard_data
    latest_leaderboard_data = leaderboard_data
    socketio.emit("leaderboard_update", leaderboard_data)


def emit_master_results(master_data):
    socketio.emit("master_leaderboard", master_data)


def emit_event(event_msg: str):
    global recent_events
    pack = {
        "message": event_msg,
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
    }
    recent_events.append(pack)
    if len(recent_events) > 50:
        recent_events.pop(0)
    socketio.emit("new_event", pack)


def start_server(port=5000):
    socketio.run(app, host="0.0.0.0", port=port, debug=False,
                 use_reloader=False, allow_unsafe_werkzeug=True)


def start_server_thread(port=5000):
    t = threading.Thread(target=start_server, args=(port,))
    t.daemon = True
    t.start()
    return t
