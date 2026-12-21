# test_env.py - Ortamin calistigini gormek icin: rastgele hareket eden bir ajan
import numpy as np
from evorl.maps import train_maps

rng = np.random.default_rng(42)   # seed=42 -> her calistirmada ayni sonuc
env = train_maps()[0]             # ilk egitim haritasini al

state = env.reset()
env.render()

for step in range(10):
    action = rng.integers(4)      # 0-3 arasi rastgele bir hareket sec
    state, reward, terminal, truncated, success = env.step(action, rng)
    print(f"adim {step+1}: hareket={action}, odul={reward}, bitti={terminal}")
    if terminal or truncated:
        break

env.render()
