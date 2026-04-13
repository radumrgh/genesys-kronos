
import sqlite3
import json
import os
import sys

def analyze(db_path):
    if not os.path.exists(db_path): 
        print(f"DB not found: {db_path}")
        return
    
    print(f"\n--- Analyzing DB: {db_path} ---")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    
    rows = conn.execute("SELECT payload FROM agent_state").fetchall()
    agents = [json.loads(r["payload"]) for r in rows]
    
    alive_agents = [a for a in agents if a.get("is_alive", True)]
    print(f"Survivors: {len(alive_agents)} / {len(agents)}")
    
    # 2. Economy
    print(f"\nEconomy (Resources):")
    total_food = sum(a.get("inventory", {}).get("food", 0) for a in alive_agents)
    total_wood = sum(a.get("inventory", {}).get("wood", 0) for a in alive_agents)
    print(f"  Total Food in Village: {total_food}")
    print(f"  Total Wood in Village: {total_wood}")
    for a in sorted(alive_agents, key=lambda x: x.get('inventory', {}).get('food', 0), reverse=True)[:3]:
        inv = a.get("inventory", {})
        print(f"  {a['name']} ({a['role']}): Food={inv.get('food', 0)}, Wood={inv.get('wood', 0)}")

    # 3. Evolution
    print(f"\nEvolution (Genetic Drift):")
    for a in alive_agents:
        gw = a.get("genetic_weights", {})
        print(f"  {a['name']:<8} | Hunger: {gw.get('hunger', 0):.2f} | Social: {gw.get('social', 0):.2f} | Curiosity: {gw.get('curiosity', 0):.2f}")

    # 4. Lexicon
    all_tokens = {}
    for a in alive_agents:
        lex = a.get("lexicon", {})
        for token, meaning in lex.items():
            if token == "tok-home": continue
            all_tokens.setdefault(token, []).append(json.dumps(meaning))
            
    print(f"\nCulture (Lexicon):")
    if not all_tokens:
        print("  No emergent language yet.")
    else:
        for token, meanings in all_tokens.items():
            print(f"  Token '{token}': {len(meanings)} agents know it. Consensus: {'YES' if len(set(meanings))==1 else 'NO'}")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/run_200.db"
    analyze(path)
