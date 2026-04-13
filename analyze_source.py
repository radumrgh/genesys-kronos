
import sqlite3
import json

def analyze():
    conn = sqlite3.connect("data/final_500_clean.db")
    rows = conn.execute("SELECT payload FROM agent_state").fetchall()
    
    print("=== SOURCE INTELLIGENCE & REPUTATION REPORT ===")
    for r in rows:
        a = json.loads(r[0])
        if not a.get("is_alive", True): continue
        
        name = a["name"]
        mms = a.get("mental_models", {})
        
        if not mms:
            print(f"\n{name} hasn't formed any social models yet.")
            continue
            
        print(f"\n{name}'s Social Outlook:")
        # Sort by reliability to see who they trust most/least
        sorted_mms = sorted(mms.items(), key=lambda x: x[1].get('perceived_reliability', 0.5))
        
        for target_id, model in sorted_mms:
            rel = model.get("perceived_reliability", 0.5)
            rep = model.get("public_reputation", 0.5)
            goal = model.get("apparent_goal", "unknown")
            
            status = "TRUSTED" if rel > 0.7 else ("LIAR" if rel < 0.3 else "NEUTRAL")
            print(f"  -> {target_id:<8} | Status: {status:<8} | Reliability: {rel:.2f} | Reputation: {rep:.2f} | Apparent Goal: {goal}")

analyze()
