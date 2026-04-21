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

# Check public funds
try:
    world_row = cursor.execute("SELECT payload FROM world_state ORDER BY tick DESC LIMIT 1").fetchone()
    if world_row:
        world_data = json.loads(world_row['payload'])
        print(f"\n--- Village Public Funds ---")
        print(f"Funds: {world_data.get('public_funds', 'N/A')}")
except Exception as e:
    print(f"Could not read public funds: {e}")

print("\n--- Birth Events ---")
rows = cursor.execute("SELECT tick, summary FROM events WHERE event_type='agent_birth'").fetchall()
for row in rows:
    print(f"Tick {row['tick']}: {row['summary']}")

print("\n--- Political/Culture Events ---")
rows = cursor.execute("SELECT tick, event_type, summary FROM events WHERE event_type LIKE 'action_%' OR event_type='politics' ORDER BY tick DESC LIMIT 15").fetchall()
for row in rows:
    print(f"Tick {row['tick']} | {row['event_type']:<12} | {row['summary']}")

print("\n--- Agent States ---")
rows = cursor.execute("SELECT payload FROM agent_state").fetchall()
for row in rows:
    data = json.loads(row['payload'])
    food = data['inventory'].get('food', 0)
    health = data['health']
    age = data['age']
    role = data.get('role', 'balanced')
    artifacts = data.get('artifacts', [])
    print(f"Agent {data['name']:<12}: Food={food:2}, Health={health:.2f}, Age={age:4}, Role={role:<10}, Artifacts={len(artifacts)}")

conn.close()
