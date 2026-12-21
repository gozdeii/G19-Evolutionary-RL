# test_train.py - train.py'deki ortak fonksiyonlari dener
import numpy as np
from evorl.maps import train_maps
from evorl.train import run, fitness, DEFAULT_PARAMS

maps = train_maps()
seeds = [0, 1, 2]

# 1) Varsayilan ayarlarla 4 egitim haritasi x 3 seed = 12 calistirma
print("Varsayilan ayarlar:", DEFAULT_PARAMS)
rows = run(DEFAULT_PARAMS, maps, seeds)

print(f"\n{'harita':10s} {'seed':>4s} {'basari':>7s} {'odul':>7s} {'80% e ulasma':>13s}")
for r in rows:
    print(f"{r['map']:10s} {r['seed']:4d} {r['final_success']:7.2f} "
          f"{r['final_return']:7.2f} {r['episodes_to_80']:13d}")

print(f"\nOrtalama basari: {np.mean([r['final_success'] for r in rows]):.2f}")
print(f"Toplam sure: {sum(r['train_time_sec'] for r in rows):.1f} sn")

# 2) fitness: GA'nin kullanacagi tek sayi. Farkli ayarlari karsilastiralim
print("\nFarkli ayarlarin fitness puani (yuksek = iyi):")
for p in [
    {"alpha": 0.1, "eps_decay": 0.99},    # varsayilan
    {"alpha": 0.5, "eps_decay": 0.99},    # hizli ogrenme orani
    {"alpha": 0.1, "eps_decay": 0.9},     # kesif cok hizli bitiyor
    {"alpha": 0.1, "eps_decay": 0.999},   # kesif cok yavas bitiyor
]:
    print(f"  {p} -> {fitness(p):.3f}")
