# test_agent.py - Q-learning ajanini tek bir haritada egitir ve ogrendigini gosterir
import numpy as np
from evorl.maps import train_maps
from evorl.agent import QLearningAgent

rng = np.random.default_rng(0)
env = train_maps()[0]                      # ilk egitim haritasi
agent = QLearningAgent(env.n_states, env.n_actions, alpha=0.1, gamma=0.99)

episodes = 500
epsilon = 1.0          # basta tamamen rastgele (her seyi kesfet)
eps_min = 0.05         # en az bu kadar kesif hep kalsin
eps_decay = 0.99       # her bolumden sonra epsilon'u %1 azalt

successes = []         # her bolumde hedefe ulasti mi? (1/0)

for ep in range(episodes):
    s = env.reset()
    while True:
        a = agent.act(s, epsilon, rng)                       # hareket sec
        s2, r, terminal, truncated, success = env.step(a, rng)  # hareketi yap
        agent.update(s, a, r, s2, terminal)                  # Q tablosunu guncelle
        s = s2
        if terminal or truncated:
            break
    successes.append(int(success))
    epsilon = max(eps_min, epsilon * eps_decay)              # kesfi azalt

    # Her 100 bolumde bir: son 100 bolumun basari orani
    if (ep + 1) % 100 == 0:
        rate = np.mean(successes[-100:])
        print(f"bolum {ep+1:4d} | epsilon={epsilon:.2f} | son 100 bolumde basari: %{rate*100:.0f}")

# Egitimden sonra: ajan ogrendigi yolu (kesif olmadan) yuruyor
print("\nOgrenilen yol:")
s = env.reset()
path = [env.pos]
for _ in range(env.max_steps):
    a = agent.greedy(s, rng)
    s, r, terminal, truncated, success = env.step(a, rng)
    path.append(env.pos)
    if terminal or truncated:
        break

# Yolu haritada '*' ile ciz
for r_i in range(env.rows):
    row = ""
    for c_i in range(env.cols):
        cell = env.grid[r_i][c_i]
        row += "*" if (r_i, c_i) in path and cell == "." else cell
    print(row)
print("Hedefe ulasti!" if success else "Ulasamadi (kayma yuzunden olabilir, tekrar dene)")
