import sqlite3
import json

def analyze_deaths(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Check deaths
    print("--- DEATHS ---")
    deaths = cursor.execute("SELECT tick, event_type, summary, metadata_json FROM events WHERE event_type='agent_death' ORDER BY tick ASC").fetchall()
    for d in deaths:
        meta = json.loads(d['metadata_json'])
        print(f"Tick {d['tick']}: {d['summary']} (Age: {meta.get('age')}, Cause: {meta.get('cause')})")
        
    # Check births
    print("\n--- BIRTHS ---")
    births = cursor.execute("SELECT tick, summary FROM events WHERE summary LIKE '%birth%' OR summary LIKE '%Jr.%'").fetchall()
    for b in births:
        print(f"Tick {b['tick']}: {b['summary']}")
        
    # Check current survivors
    print("\n--- SURVIVORS ---")
    rows = cursor.execute("SELECT payload FROM agent_state").fetchall()
    agents = [json.loads(r["payload"]) for r in rows]
    alive_agents = [a for a in agents if a.get("is_alive", True)]
    for a in alive_agents:
        inv = a.get("inventory", {})
        print(f"Name: {a['name']}, Hunger: {a['hunger']:.2f}, Fatigue: {a['fatigue']:.2f}, Health: {a['health']:.2f}, Energy: {a['energy']:.2f}, Age: {a['age']}, Food: {inv.get('food')}")
        
    conn.close()

if __name__ == "__main__":
    analyze_deaths("data/village.db")
