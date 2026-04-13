import sqlite3
import json
import os

def deep_analyze(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    print("=========================================")
    print("   GENESYS WORLD: DEEP INTELLIGENCE REPORT")
    print("=========================================\n")
    
    # 1. Economic Inequality (Gini-like)
    rows = cursor.execute("SELECT payload FROM agent_state").fetchall()
    agents = [json.loads(r["payload"]) for r in rows]
    alive = [a for a in agents if a.get("is_alive", True)]
    
    food_wealth = sorted([(a['name'], a['inventory'].get('food', 0)) for a in alive], key=lambda x: x[1], reverse=True)
    total_food = sum(x[1] for x in food_wealth)
    
    print(f"--- ECONOMY ---")
    print(f"Total Village Food: {total_food}")
    if food_wealth:
        top_1 = food_wealth[0]
        percent = (top_1[1] / total_food * 100) if total_food > 0 else 0
        print(f"Wealth Concentration: {top_1[0]} holds {percent:.1f}% of all food.")
    
    # 2. Lineage & Dynasties
    birth_events = cursor.execute("SELECT metadata_json, summary FROM events WHERE event_type='agent_birth'").fetchall()
    print(f"\n--- DYNASTIES ---")
    if not birth_events:
        print("No new dynasties established yet.")
    for b in birth_events:
        meta = json.loads(b['metadata_json'])
        print(f"New Lineage: {b['summary']}")

    # 3. Collective Wisdom (Common Beliefs)
    beliefs = cursor.execute("SELECT subject, predicate, object, COUNT(*) as count, AVG(confidence) as avg_conf FROM beliefs GROUP BY subject, predicate, object HAVING count > 1 ORDER BY count DESC").fetchall()
    print(f"\n--- COLLECTIVE WISDOM (Top Shared Beliefs) ---")
    for b in beliefs[:5]:
        print(f"Pattern: [{b['subject']} {b['predicate']} {b['object']}] | Known by {b['count']} agents | Consensus: {b['avg_conf']*100:.0f}%")

    # 4. Social Web
    rels = cursor.execute("SELECT agent_id, target_id, trust, attachment FROM relationships WHERE trust > 0.7 OR attachment > 0.7").fetchall()
    print(f"\n--- SOCIAL BONDS (High Trust/Attachment) ---")
    # Map IDs to Names
    id_to_name = {a['agent_id']: a['name'] for a in agents}
    for r in rels:
        name1 = id_to_name.get(r['agent_id'], r['agent_id'])
        name2 = id_to_name.get(r['target_id'], r['target_id'])
        print(f"Bond: {name1} <-> {name2} | Trust: {r['trust']:.2f} | Attachment: {r['attachment']:.2f}")

    # 5. Learned Rules
    rules = cursor.execute("SELECT rule_text, COUNT(*) as count FROM rules GROUP BY rule_text ORDER BY count DESC").fetchall()
    print(f"\n--- EMERGENT RULES (Most Induced) ---")
    for r in rules[:3]:
        print(f"Rule: \"{r['rule_text']}\" (Learned by {r['count']} agents)")

    conn.close()

if __name__ == "__main__":
    deep_analyze("data/live_village.db")
