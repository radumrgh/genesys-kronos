import sqlite3
import json
import os

def analyze_sustainable_run(db_path):
    if not os.path.exists(db_path):
        print(f"DB not found: {db_path}")
        return
        
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Check max tick
    max_tick_row = cursor.execute("SELECT MAX(tick) as last_tick FROM events").fetchone()
    last_tick = max_tick_row['last_tick'] if max_tick_row else 0
    
    # Check births
    births = cursor.execute("SELECT COUNT(*) as count FROM events WHERE event_type='agent_birth'").fetchone()['count']
    
    # Check deaths
    deaths = cursor.execute("SELECT COUNT(*) as count FROM events WHERE event_type='agent_death'").fetchone()['count']
    
    # Check current survivors
    rows = cursor.execute("SELECT payload FROM agent_state").fetchall()
    agents = [json.loads(r["payload"]) for r in rows]
    alive_agents = [a for a in agents if a.get("is_alive", True)]
    
    print(f"--- Sustainable Run Analysis ---")
    print(f"Total Ticks Simulated: {last_tick}")
    print(f"Births (Population Growth): {births}")
    print(f"Deaths: {deaths}")
    print(f"Current Survivors: {len(alive_agents)}")
    
    if alive_agents:
        print("\nSurvivor Details (Sorted by Health/Food):")
        # Show top 10 survivors with more details
        sorted_agents = sorted(alive_agents, key=lambda x: (x.get('health', 0), x.get('inventory', {}).get('food', 0)), reverse=True)
        for a in sorted_agents[:10]:
            inv = a.get("inventory", {})
            print(f" - {a['name']:<12} | Age: {a['age']:4} | Health: {a['health']:.2f} | Food: {inv.get('food', 0):2} | Hunger: {a['hunger']:.2f}")
    else:
        print("\nNo survivors found. The village has perished.")
            
    conn.close()

if __name__ == "__main__":
    analyze_sustainable_run("data/sustainable_run.db")
