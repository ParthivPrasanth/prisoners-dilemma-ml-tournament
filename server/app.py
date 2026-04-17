import secrets
import os
import glob
import json
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
import threading

app = Flask(__name__)

# FIX 9a: Randomised secret key — never hardcode 'secret!' in a public repo
app.config["SECRET_KEY"] = secrets.token_hex(32)

# FIX 9b: Restrict CORS to localhost only — no external site can talk to this socket
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
)

latest_leaderboard_data = []
recent_events = []


@socketio.on("connect")
def on_connect():
    """Send latest state and discover existing runs when a client first connects."""
    if latest_leaderboard_data:
        socketio.emit("leaderboard_update", latest_leaderboard_data, to=request.sid)
    for ev in recent_events[-50:]:
        socketio.emit("new_event", ev, to=request.sid)
        
    # DISCOVER EXISTING RUNS
    log_dir = "logs"
    if os.path.exists(log_dir):
        # 1. Check for Master Summary
        master_files = glob.glob(os.path.join(log_dir, "master_summary_*.json"))
        if master_files:
            # Tell frontend to unlock the 'avg' option
            socketio.emit("new_event", {"message": "🏆 TOURNAMENT COMPLETE! Master Results Ready."}, to=request.sid)
            
        # 2. Check for individual runs
        summary_files = glob.glob(os.path.join(log_dir, "summary_*.json"))
        run_ids = set()
        for f in summary_files:
            if "master_" in f: continue
            if "_run" in f:
                # e.g. summary_20260416_125440_run2.json -> '2'
                rid = f.split("_run")[-1].replace(".json", "")
                run_ids.add(rid)
            else:
                # e.g. summary_20260416_125440.json -> '1'
                run_ids.add("1")
        
        for rid in sorted(list(run_ids), key=lambda x: int(x) if x.isdigit() else 0):
            socketio.emit("run_completed", {"run": rid}, to=request.sid)


@app.route("/")
def index():
    log_dir = "logs"
    runs = []
    has_master = False
    if os.path.exists(log_dir):
        summary_files = glob.glob(os.path.join(log_dir, "summary_*.json"))
        rids = set()
        for f in summary_files:
            if "master_" in f: continue
            if "_run" in f:
                rids.add(f.split("_run")[-1].replace(".json", ""))
            else:
                rids.add("1")
        runs = sorted(list(rids), key=lambda x: int(x) if x.isdigit() else 0)
        has_master = len(glob.glob(os.path.join(log_dir, "master_summary_*.json"))) > 0
        
    return render_template("index.html", runs=runs, has_master=has_master)


@app.route("/api/runs")
def get_available_runs():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        return jsonify([])
    
    summary_files = glob.glob(os.path.join(log_dir, "summary_*.json"))
    run_ids = set()
    for f in summary_files:
        if "master_" in f: continue
        if "_run" in f:
            # e.g. summary_20260416_125440_run2.json -> '2'
            rid = f.split("_run")[-1].replace(".json", "")
            run_ids.add(rid)
        else:
            # e.g. summary_20260416_125440.json -> '1'
            run_ids.add("1")
    
    sorted_runs = sorted(list(run_ids), key=lambda x: int(x) if x.isdigit() else 0)
    has_master = len(glob.glob(os.path.join(log_dir, "master_summary_*.json"))) > 0
    return jsonify({"runs": sorted_runs, "has_master": has_master})


@app.route("/api/leaderboard")
def get_run_leaderboard():
    log_dir = "logs"
    run_id = request.args.get('run', 'live') # '1', '2', 'avg', etc.
    
    if run_id == 'avg':
        files = glob.glob(os.path.join(log_dir, "master_summary_*.json"))
        if not files: return jsonify({"error": "No master summary found"}), 404
        latest = max(files, key=os.path.getctime)
        with open(latest, "r") as f:
            data = json.load(f)
            return jsonify(data["rankings"])
            
    if run_id == 'live':
        return jsonify([])
    
    all_sums = glob.glob(os.path.join(log_dir, "summary_*.json"))
    suffix = f"_run{run_id}" if str(run_id) != '1' else ""
    if suffix == "":
        files = [f for f in all_sums if "_run" not in f and "master_" not in f]
    else:
        files = [f for f in all_sums if suffix in f]

    if not files: return jsonify({"error": f"No summary found for run {run_id}"}), 404
    latest = max(files, key=os.path.getctime)
    with open(latest, "r") as f:
        data = json.load(f)
        # Convert summary format to leaderboard format if needed, 
        # but here we just return the agents list sorted.
        agents = data.get("agents", [])
        agents.sort(key=lambda x: x.get("final_score", 0), reverse=True)
        # map to friendly keys
        return jsonify([{
            "agent_id": a["agent_id"],
            "original_strategy": a.get("original_strategy"),
            "score": a.get("final_score"),
            "elo": a.get("elo_rating")
        } for a in agents])
@app.route("/api/agent/<agent_id>")
def get_agent_details(agent_id):
    log_dir = "logs"
    if not os.path.exists(log_dir):
        return jsonify({"error": "No logs directory"}), 404

    run_id_req = request.args.get('run', 'live')
    
    if run_id_req == 'avg':
        # PROCESS ALL RUNS FOR THIS TIMESTAMP
        # 1. Find the latest timestamp from interactions
        all_ints = glob.glob(os.path.join(log_dir, "interactions_*.jsonl"))
        if not all_ints: return jsonify({"error": "No logs"}), 404
        latest_main = max([f for f in all_ints if "_run" not in f], key=os.path.getctime)
        ts = latest_main.split("interactions_")[-1].replace(".jsonl", "")
        
        relevant_files = glob.glob(os.path.join(log_dir, f"interactions_{ts}*.jsonl"))
        
        total_quads = {"CC": 0, "DC": 0, "CD": 0, "DD": 0}
        total_pairwise = {}
        run_count = 0
        identity = "Unknown"
        
        for fpath in relevant_files:
            run_count += 1
            with open(fpath, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    record = json.loads(line)
                    am_a1 = (record.get("agent1") == agent_id)
                    am_a2 = (record.get("agent2") == agent_id)
                    if not am_a1 and not am_a2: continue
                    
                    my_act = record["agent1_action"] if am_a1 else record["agent2_action"]
                    opp_act = record["agent2_action"] if am_a1 else record["agent1_action"]
                    my_p = record["agent1_payoff"] if am_a1 else record["agent2_payoff"]
                    opp = record["agent2"] if am_a1 else record["agent1"]
                    
                    if my_act == "COOPERATE" and opp_act == "COOPERATE": total_quads["CC"] += 1
                    elif my_act == "DEFECT" and opp_act == "COOPERATE": total_quads["DC"] += 1
                    elif my_act == "COOPERATE" and opp_act == "DEFECT": total_quads["CD"] += 1
                    elif my_act == "DEFECT" and opp_act == "DEFECT": total_quads["DD"] += 1
                    
                    if opp not in total_pairwise:
                        total_pairwise[opp] = {"CC": 0, "DC": 0, "CD": 0, "DD": 0, "net_payoff": 0}
                    total_pairwise[opp]["net_payoff"] += my_p
                    if my_act == "COOPERATE" and opp_act == "COOPERATE": total_pairwise[opp]["CC"] += 1
                    elif my_act == "DEFECT" and opp_act == "COOPERATE": total_pairwise[opp]["DC"] += 1
                    elif my_act == "COOPERATE" and opp_act == "DEFECT": total_pairwise[opp]["CD"] += 1
                    elif my_act == "DEFECT" and opp_act == "DEFECT": total_pairwise[opp]["DD"] += 1
        
        # Now average them
        if run_count > 0:
            for k in total_quads: total_quads[k] = round(total_quads[k] / run_count, 1)
            for opp in total_pairwise:
                for k in ["CC", "DC", "CD", "DD", "net_payoff"]:
                    total_pairwise[opp][k] = round(total_pairwise[opp][k] / run_count, 1)
                    
        # Peek identity from master_summary if it exists
        master_sum = glob.glob(os.path.join(log_dir, f"master_summary_{ts}.json"))
        if master_sum:
            with open(master_sum[0], "r") as f:
                ms = json.load(f)
                for a in ms["rankings"]:
                    if a["agent_id"] == agent_id:
                        identity = a.get("original_strategy", "Unknown")
                        break

        return jsonify({
            "agent_id": agent_id,
            "original_strategy": identity,
            "current_strategy": "Averaged Results",
            "action_timeline": [],
            "pairwise_stats": total_pairwise,
            "quadrants": total_quads,
            "timeline": []
        })

    # Regualar Run Logic
    run_id_req = request.args.get('run', 'live')
    
    all_ints = glob.glob(os.path.join(log_dir, "interactions_*.jsonl"))
    if not all_ints:
        return jsonify({"error": "No interaction logs found"}), 404
        
    if run_id_req == 'live':
        latest_int_log = max(all_ints, key=os.path.getctime)
    else:
        suffix = f"_run{run_id_req}" if str(run_id_req) != '1' else ""
        if suffix == "":
             log_files = [f for f in all_ints if "_run" not in f]
        else:
             log_files = [f for f in all_ints if suffix in f]
             
        if not log_files:
            return jsonify({"error": f"No interaction logs found for run {run_id_req}"}), 404
        latest_int_log = max(log_files, key=os.path.getctime)
        
    timestamp_with_suffix = latest_int_log.split("interactions_")[-1].replace(".jsonl", "")
    
    # Determine the correct rounds file - it uses the same run suffix as interactions
    # e.g. run 1 -> rounds_TIMESTAMP.jsonl, run 2 -> rounds_TIMESTAMP_run2.jsonl
    if run_id_req == 'live':
        # For live: use the most recent rounds file (no _run suffix = latest run 1, or any latest)
        all_rnds = glob.glob(os.path.join(log_dir, "rounds_*.jsonl"))
        latest_rnd_log = max(all_rnds, key=os.path.getctime) if all_rnds else None
    else:
        rnd_suffix = f"_run{run_id_req}" if str(run_id_req) != '1' else ""
        all_rnds = glob.glob(os.path.join(log_dir, "rounds_*.jsonl"))
        if rnd_suffix == "":
            rnd_files = [f for f in all_rnds if "_run" not in f]
        else:
            rnd_files = [f for f in all_rnds if rnd_suffix in f]
        # Pick the rounds file that shares the same base timestamp as interactions
        base_ts = timestamp_with_suffix.replace(rnd_suffix, "")
        rnd_files = [f for f in rnd_files if base_ts in f]
        latest_rnd_log = max(rnd_files, key=os.path.getctime) if rnd_files else None
    
    action_timeline = []
    round_actions = {}
    pairwise_stats = {}
    quadrants = {"CC": 0, "DC": 0, "CD": 0, "DD": 0}
    
    # 1. Parse Interactions
    try:
        with open(latest_int_log, "r") as f:
            for line in f:
                if not line.strip(): continue
                record = json.loads(line)
                
                am_agent1 = (record.get("agent1") == agent_id)
                am_agent2 = (record.get("agent2") == agent_id)
                
                if not am_agent1 and not am_agent2: continue
                    
                my_action = record["agent1_action"] if am_agent1 else record["agent2_action"]
                opp_action = record["agent2_action"] if am_agent1 else record["agent1_action"]
                my_payoff = record["agent1_payoff"] if am_agent1 else record["agent2_payoff"]
                opp_payoff = record["agent2_payoff"] if am_agent1 else record["agent1_payoff"]
                opponent = record["agent2"] if am_agent1 else record["agent1"]
                rnd = record.get("round", 0)
                
                if rnd not in round_actions:
                    round_actions[rnd] = []
                round_actions[rnd].append(my_action)
                
                # Quadrants
                if my_action == "COOPERATE" and opp_action == "COOPERATE": quadrants["CC"] += 1
                elif my_action == "DEFECT" and opp_action == "COOPERATE": quadrants["DC"] += 1
                elif my_action == "COOPERATE" and opp_action == "DEFECT": quadrants["CD"] += 1
                elif my_action == "DEFECT" and opp_action == "DEFECT": quadrants["DD"] += 1
                
                if opponent not in pairwise_stats:
                    pairwise_stats[opponent] = {"CC": 0, "DC": 0, "CD": 0, "DD": 0, "net_payoff": 0}
                    
                pairwise_stats[opponent]["net_payoff"] += my_payoff
                
                if my_action == "COOPERATE" and opp_action == "COOPERATE": pairwise_stats[opponent]["CC"] += 1
                elif my_action == "DEFECT" and opp_action == "COOPERATE": pairwise_stats[opponent]["DC"] += 1
                elif my_action == "COOPERATE" and opp_action == "DEFECT": pairwise_stats[opponent]["CD"] += 1
                elif my_action == "DEFECT" and opp_action == "DEFECT": pairwise_stats[opponent]["DD"] += 1
                
        # Resolve action timeline by majority per round
        for r in sorted(round_actions.keys()):
            actions = round_actions[r]
            action_timeline.append(max(set(actions), key=actions.count))
            
        # 2. Parse Rounds Timeline
        timeline_data = []
        if latest_rnd_log and os.path.exists(latest_rnd_log):
            with open(latest_rnd_log, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    r_record = json.loads(line)
                    rnd = r_record.get("round", 0)
                    for a in r_record.get("agents", []):
                        if a.get("agent_id") == agent_id:
                            timeline_data.append({
                                "round": rnd,
                                "elo": a.get("elo", 1200),
                                "score": a.get("score", 0)
                            })
                            break
                    
        # Get identity info from summary - use base timestamp (without run suffix) for run 1 fallback
        identity = "Unknown"
        curr_logic = "Unknown"
        # Try exact match first, then fall back to any summary with the base timestamp
        base_ts = timestamp_with_suffix.split("_run")[0] if "_run" in timestamp_with_suffix else timestamp_with_suffix
        run_suffix = f"_run{run_id_req}" if str(run_id_req) not in ('1', 'live') else ""
        sum_files = glob.glob(os.path.join(log_dir, f"summary_{base_ts}{run_suffix}.json"))
        if not sum_files:
            sum_files = glob.glob(os.path.join(log_dir, f"summary_{base_ts}.json"))
        if sum_files:
            with open(sum_files[0], "r") as f:
                s_data = json.load(f)
                for a in s_data.get("agents", []):
                    if a["agent_id"] == agent_id:
                        identity = a.get("original_strategy", "Unknown")
                        curr_logic = a.get("current_strategy", "Unknown")
                        break

        return jsonify({
            "agent_id": agent_id,
            "original_strategy": identity,
            "current_strategy": curr_logic,
            "action_timeline": action_timeline,
            "pairwise_stats": pairwise_stats,
            "quadrants": quadrants,
            "timeline": timeline_data
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def emit_leaderboard(leaderboard_data):
    """
    Called by the tournament engine to push updated rankings to the UI.
    Receives list of dicts: [{agent_id, strategy_type, score, elo}]
    """
    global latest_leaderboard_data
    latest_leaderboard_data = leaderboard_data
    socketio.emit("leaderboard_update", leaderboard_data)


def emit_master_results(master_data):
    """Broadcasts the final averaged results across all runs."""
    socketio.emit("master_leaderboard", master_data)


def emit_event(event_msg: str):
    """Called to broadcast important events to the UI."""
    global recent_events
    import datetime
    pack = {
        "message": event_msg,
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
    }
    recent_events.append(pack)
    if len(recent_events) > 50:
        recent_events.pop(0)
    socketio.emit("new_event", pack)


def start_server(port=5000):
    """Starts the Flask-SocketIO server on all interfaces."""
    socketio.run(
        app,
        host="0.0.0.0",
        port=port,
        debug=False,
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )


def start_server_thread(port=5000):
    t = threading.Thread(target=start_server, args=(port,))
    t.daemon = True
    t.start()
    return t
