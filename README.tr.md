# Otonom AI Keşif ve Haritalama Ajanı (Yol Planlama)

![Python](https://img.shields.io/badge/Dil-Python-blue.svg) ![AI](https://img.shields.io/badge/Alan-Yapay_Zeka-purple.svg) ![Pathfinding](https://img.shields.io/badge/Algoritma-D%C3%B6n%C3%BC%C5%9F_Maliyetine_Duyarl%C4%B1_Dijkstra-red.svg) ![Mapping](https://img.shields.io/badge/Haritalama-Olas%C4%B1l%C4%B1ksal_Izgara-orange.svg)

[🇺🇸 Click for English Version](README.md)

## Genel Bakış
Bu proje, gürültülü sensör verilerini kullanarak bilinmeyen 2B ızgara (grid) ortamlarını keşfetmek ve haritalamak üzere tasarlanmış tam otonom bir yapay zeka ajanı içerir. Tamamen Python ile sıfırdan geliştirilen bu ajan, karmaşık yol planlama (pathfinding) algoritmaları ve olasılıksal haritalama teknikleri kullanarak engellerden kaçar, yeni ufukları (frontiers) keşfeder ve çevresinin yüksek doğruluklu haritasını çıkarır.

## Temel Teknik Geliştirmeler

* **Dönüş Maliyetine Duyarlı (Turn-Cost-Aware) Dijkstra Algoritması:** Klasik BFS/DFS algoritmaları yerine, robotun dönüş hareketlerini cezalandıran özel olarak modifiye edilmiş bir Dijkstra algoritması kullanılmıştır. Bu sayede robot, gereksiz dönüşlerden kaçınarak düz çizgilerde ilerlemeyi tercih eder ve toplam simülasyon adımlarını optimize ederek enerji/zaman verimliliğini maksimize eder.
* **Olasılıksal Izgara Haritalama (Occupancy Grid Mapping):** Robot, gürültülü (hatalı) sensör okumalarını filtreleyerek çevrenin olasılıksal bir haritasını çıkarır. Işın izleme (ray-casting) algoritmaları ile hücrelerin durumu (Boş, Dolu, Bilinmeyen) zamanla güncellenir ve sensör anomalileri ortadan kaldırılır.
* **Sınır Tabanlı Keşif (Frontier-Based Exploration):** Yapay zeka, haritalanmış boş alanlar ile henüz bilinmeyen karanlık bölgeler arasındaki "sınırları" (frontiers) otonom olarak tespit eder ve harita kapsamını maksimuma çıkarmak için aktif olarak bu noktalara yönelir.
* **Akıllı Dönüş Taraması (Smart Spin-Scan):** Yeni bir sınıra ulaştığında robot, hemen yeni bir yola girmek yerine stratejik olarak olduğu yerde dönüp 360 derece tarama (scan_queue) yaparak sensör verisi toplar.

## Proje Yapısı

* `student_code/agent.py`: Dijkstra mantığını, sınır tespitini ve harita güncellemelerini barındıran çekirdek yapay zeka beyni.
* `student_code/occupancy_grid.py`: Olasılıksal harita güncellemelerini ve ışın izleme (ray-casting) algoritmalarını işleyen veri yapısı.
* `environment/`: Simülasyon çekirdeği, fizik motoru ve gürültülü sensör modelleri.
* `run_simulation.py`: Yapay zekayı rastgele veya belirlenmiş haritalarda test etmek için ana başlatıcı.

## Nasıl Çalıştırılır?

1. Depoyu klonlayın.
2. Gerekli kütüphaneleri kurduğunuzdan emin olun: `pip install numpy matplotlib`
3. Otonom simülasyonu başlatın:
   ```bash
   python run_simulation.py
   ```
4. Ajanı belirli bir zorlu haritada test etmek isterseniz:
   ```bash
   python run_simulation.py worlds/world1.npy
   ```

## Performans Metrikleri
Projedeki 8 haritanın her birinde 20 denemenin ortalaması (gürültülü sensör verisiyle):

| Harita | Adım | Doğruluk | Kapsama |
|---|---|---|---|
| world1 | 378 | 95.5% | 95.9% |
| world2 | 345 | 96.3% | 96.9% |
| world3 | 325 | 97.1% | 98.1% |
| world4 | 319 | 97.4% | 98.2% |
| world5 | 340 | 96.2% | 97.2% |
| world6 | 323 | 97.0% | 97.8% |
| world7 | 386 | 93.9% | 94.5% |
| world8 | 382 | 94.0% | 94.4% |
| **Ortalama** | **350** | **95.9%** | **96.6%** |

![Gerçek harita ve ajanın çıkardığı harita](photos/world1_result.png)
