# Evrimsel Pekiştirmeli Öğrenme

Q-learning ajanının öğrenme ayarlarını ve ödül fonksiyonunu genetik algoritmayla arayan, sonuçları görülmemiş haritalarda sınayan Python projesi.

**Araştırma sorusu:** Evrimle bulunan ayarlar, ajanın daha hızlı ve daha iyi öğrenmesini sağlıyor mu? Yeni haritalarda da işe yarıyor mu?

## Nasıl çalışıyor?

1. Ajan, kaygan zeminli bir ızgara haritada başlangıçtan hedefe gitmeyi Q-learning ile öğrenir.
2. Genetik algoritma, 4 eğitim haritasında en iyi ayarı arar. Her arama yöntemi en fazla 27 deneme yapar.
3. Bulunan ayarlar 4 farklı test haritasında 10 seed ile ölçülür.
4. Yöntemler ortalama, %95 güven aralığı ve Holm düzeltmeli p değerleriyle karşılaştırılır.

## Sonuçlar

| Yöntem | Son ödül (%95 güven aralığı) | %80 başarıya ulaşma (bölüm) |
|---|---|---|
| Varsayılan | 0,06 [−0,06, 0,18] | 259 |
| Rastgele arama | 0,00 [−0,19, 0,20] | 196 |
| Grid search | −0,10 [−0,35, 0,15] | 178 |
| GA (parametre) | −0,30 [−0,55, −0,04] | 188 |
| GA (ödül) | **0,12** [0,11, 0,14] | 240 |

Son ödülde yüksek, bölüm sayısında düşük olan iyidir. Test haritalarında ulaşılabilecek en yüksek ortalama ödül yaklaşık 0,12'dir.

- **Parametre evrimi** öğrenmeyi hızlandırdı, ama son ödülü düşürdü ve yeni haritalara iyi genellenmedi.
- **Ödül evrimi** en yüksek son ödülü aldı ve yeni haritalarda puanını korudu. Varsayılana göre artışı istatistiksel olarak kesin değil.
- **İkisini birleştirmek** ek fayda sağlamadı.

![Yöntemlerin test performansı](figures/son_performans.png)

![Ablasyon sonuçları](figures/ablasyon.png)

## Kurulum ve çalıştırma

```bash
git clone https://github.com/gozdeii/G19-Evolutionary-RL.git
cd G19-Evolutionary-RL
pip install -r requirements.txt
python run_analysis.py
```

| Komut | Ne yapar |
|---|---|
| `python run_baselines.py` | Varsayılan, rastgele arama ve grid search |
| `python run_ga.py` | Öğrenme ayarlarını genetik algoritmayla arar |
| `python run_reward.py` | Ödül ağırlıklarını genetik algoritmayla arar |
| `python run_analysis.py` | Tabloları ve grafikleri üretir |
| `python run_ablation.py --plot` | Kayıtlı ablasyon sonuçlarını gösterir |
| `python run_cost.py` | Arama, eğitim ve karar sürelerini ölçer |

## Klasörler

- `evorl/`: ortam, ajan, genetik algoritma, ödül şekillendirme ve değerlendirme kodu
- `results/`: sonuç tabloları
- `figures/`: grafikler

## Ekip

| Kişi | Katkı |
|---|---|
| Gözde İçöz | Ortam, Q-learning ajanı, karşılaştırma yöntemleri |
| Mohamed Alhamid | Genetik algoritma, parametre evrimi |
| Nehir Sevil | Ödül şekillendirme, ödül evrimi |
| Sıla Özbey | Değerlendirme, istatistiksel analiz, ablasyon, maliyet ölçümü |
