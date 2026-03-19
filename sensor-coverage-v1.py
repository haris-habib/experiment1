import os
import time
import random
import numpy as np
import pandas as pd
from collections import deque
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- Configuration (Section 7.5) ---
os.environ["GOOGLE_API_KEY"] = "AIzaSyAcyBKHvAeMuzSLW2tUjiLZyDbxFO9WsdM"
NUM_SENSORS = 100        # 
NUM_SECTORS = 25         # [cite: 654]
DETECTION_PROB = 0.25    # p 
MEMORY_SIZE = 5          # m (User requested)
STEPS = 40             # Duration of mission

def initialize_paper_rewards(num_sectors=25):
    """Assigns rewards per Section 7.5 """
    rewards = {}
    indices = list(range(num_sectors))
    random.shuffle(indices)
    
    # 2 sectors ~ U[0, 6]
    for _ in range(2):
        rewards[f"Sector_{indices.pop()}"] = round(random.uniform(0, 6), 4)
    # 4 sectors ~ U[0, 3]
    for _ in range(4):
        rewards[f"Sector_{indices.pop()}"] = round(random.uniform(0, 3), 4)
    # 19 sectors ~ U[0, 1]
    while indices:
        rewards[f"Sector_{indices.pop()}"] = round(random.uniform(0, 1), 4)

    #save rewards for reference
    with open("sector_rewards.csv", "w") as f:
        f.write("Sector,Reward\n")
        for sector, reward in rewards.items():
            f.write(f"{sector},{reward}\n")
    return rewards

class SensorAgent:
    def __init__(self, sensor_id, model):
        self.id = sensor_id
        self.model = model
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.parser = StrOutputParser()
        
    def decide_action(self, all_sectors):
        history_text = "\n".join([f"- Step: Picked {a}, Reward {r}" for a, r in self.memory])
        prompt = PromptTemplate.from_template("""
        You are Sensor {id}. Goal: Maximize reward.
        Rules: Welfare is shared EQUALLY among sensors in the same sector.
        Sectors: {sectors} | p: {p}
        History: {history}
        Pick one sector. Respond ONLY with the name (e.g., Sector_1).
        """)
        chain = prompt | self.model | self.parser
        try:
            # Short delay per agent to respect Free Tier RPM
            time.sleep(0.1) 
            response = chain.invoke({
                "id": self.id, "sectors": ", ".join(all_sectors),
                "p": DETECTION_PROB, "history": history_text or "None"
            })
            action = response.strip()
            return action if action in all_sectors else random.choice(all_sectors)
        except:
            return random.choice(all_sectors)

def run_exact_experiment():
    # Model: Gemini 3 Flash
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash", temperature=0.7)
    
    sector_rewards = initialize_paper_rewards(NUM_SECTORS)
    sensors = [SensorAgent(i, llm) for i in range(NUM_SENSORS)]
    all_sector_names = list(sector_rewards.keys())
    
    results_log = []

    print(f"--- Starting Exact Paper Simulation ---")
    print(f"Config: {NUM_SENSORS} Sensors, {NUM_SECTORS} Sectors, p={DETECTION_PROB}")

    for t in range(STEPS):
        print(f"Timestep {t+1}/{STEPS}...")
        
        # 1. Collective Action Selection
        current_actions = []
        for i, s in enumerate(sensors):
            if i % 10 == 0: print(f"  Processing sensor {i}...")
            current_actions.append(s.decide_action(all_sector_names))
        
        # 2. Global Welfare & Local Utility Calculation [cite: 548, 550, 617]
        counts = {sector: current_actions.count(sector) for sector in all_sector_names}
        
        # Calculate Global Welfare W(a) [cite: 550]
        total_welfare = sum(
            sector_rewards[r] * (1 - (1 - DETECTION_PROB)**counts[r])
            for r in all_sector_names if counts[r] > 0
        )

        for i, action in enumerate(current_actions):
            n_r = counts[action]
            # Equally Shared Utility 
            w_r = sector_rewards[action] * (1 - (1 - DETECTION_PROB)**n_r)
            local_utility = round(w_r / n_r, 4)
            
            sensors[i].memory.append((action, local_utility))
            
            results_log.append({
                "step": t + 1, "sensor_id": i, "action": action,
                "local_reward": local_utility, "global_welfare": total_welfare
            })

        print(f"Step {t+1} Total Welfare: {total_welfare:.4f}")

    # 3. Export to CSV
    df = pd.DataFrame(results_log)
    df.to_csv("exact_paper_experiment.csv", index=False)
    print("\nResults saved to exact_paper_experiment.csv")

if __name__ == "__main__":
    run_exact_experiment()