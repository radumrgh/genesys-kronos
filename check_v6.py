import sqlite3
import json
import sys
from pathlib import Path

db_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/village.db")
if not db_path.exists():
    print(f"DB not found at {db_path}")
    exit(1)

conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

print(f"--- Analyzing DB: {db_path} ---")

print("\n--- Birth Events ---")
rows = cursor.execute("SELECT tick, summary FROM events WHERE event_type='agent_birth'").fetchall()
for row in rows:
    print(f"Tick {row['tick']}: {row['summary']}")

print("\n--- Ego Crash Events ---")
rows = cursor.execute("SELECT tick, summary FROM events WHERE event_type='ego_crash'").fetchall()
for row in rows:
    print(f"Tick {row['tick']}: {row['summary']}")

print("\n--- Agent States, Food, Age and Despair ---")
rows = cursor.execute("SELECT payload FROM agent_state").fetchall()
for row in rows:
    data = json.loads(row['payload'])
    food = data['inventory'].get('food', 0)
    health = data['health']
    age = data['age']
    despair = data.get('despair', 0)
    sr = data.get('plan_success_rate', 0)
    ambition = data.get('ambition')
    artifacts = data.get('artifacts', [])
    print(f"Agent {data['name']:<10}: Food={food:2}, Health={health:.2f}, Age={age:4}, Despair={despair:.2f}, SR={sr:.2f}, Ambition={ambition}, Artifacts={len(artifacts)}")
    
    # Check for Genesis Lore (Level 7)
    lexicon = data.get('lexicon', {})
    if any(v.get('o') == 'damnation' for v in lexicon.values()) or any(v.get('o') == 'divine' for v in lexicon.values()):
        print("  -> Genesis Lore present in lexicon.")
    
    if data.get('cognitive_dissonance', 0) > 0.1:
        print(f"  -> Dissonance={data['cognitive_dissonance']:.2f}, Ego={data.get('ego_identity', {}).get('core')}")

conn.close()
