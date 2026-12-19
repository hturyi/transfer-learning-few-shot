# Analiza wyników

Seed: 63839; episode_seed: 29.

## Metodyka
VGG-16 wykorzystuje features i avgpool (25088 cech), bez oryginalnego klasyfikatora ImageNet. Ogranicza to liczbę trenowanych parametrów do liniowej głowy. PCA dopasowano tylko na support; w 1-shot maksymalnie 9 składowych, w 10-shot 99, w 20/30-shot 128. Dystans euklidesowy zachowuje skalę cech, a kosinusowy normalizuje wektory zapytań i prototypów do normy jednostkowej. Obrazy query nie są augmentowane.

## Porównania
Różnice porównano z większym z dwóch odchyleń standardowych (kryterium pomocnicze, nie test istotności).
- resnet18, 1 vs 10-shot: 64.8% → 96.0%; zmiana +31.2 p.p.; próg SD 11.0 p.p. Różnica przekracza próg.
- resnet18, 10 vs 20-shot: 96.0% → 97.0%; zmiana +1.0 p.p.; próg SD 2.7 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18, 20 vs 30-shot: 97.0% → 95.4%; zmiana -1.6 p.p.; próg SD 3.6 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 1-shot: liniowy vs kosinusowy: 64.8% → 84.6%; zmiana +19.8 p.p.; próg SD 11.0 p.p. Różnica przekracza próg.
- resnet18 1-shot: euklidesowy vs kosinusowy: 77.0% → 84.6%; zmiana +7.6 p.p.; próg SD 9.6 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 1-shot: frozen vs fine-tuning 1e-04: 64.8% → 33.0%; zmiana -31.8 p.p.; próg SD 11.0 p.p. Różnica przekracza próg.
- resnet18 1-shot: frozen vs fine-tuning 1e-03: 64.8% → 10.0%; zmiana -54.8 p.p.; próg SD 11.0 p.p. Różnica przekracza próg.
- resnet18 10-shot: liniowy vs kosinusowy: 96.0% → 96.4%; zmiana +0.4 p.p.; próg SD 2.7 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 10-shot: euklidesowy vs kosinusowy: 96.6% → 96.4%; zmiana -0.2 p.p.; próg SD 3.3 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 10-shot: frozen vs fine-tuning 1e-04: 96.0% → 87.2%; zmiana -8.8 p.p.; próg SD 7.7 p.p. Różnica przekracza próg.
- resnet18 10-shot: frozen vs fine-tuning 1e-03: 96.0% → 9.8%; zmiana -86.2 p.p.; próg SD 2.7 p.p. Różnica przekracza próg.
- resnet18 20-shot: liniowy vs kosinusowy: 97.0% → 96.6%; zmiana -0.4 p.p.; próg SD 3.0 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 20-shot: euklidesowy vs kosinusowy: 96.6% → 96.6%; zmiana +0.0 p.p.; próg SD 3.2 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 20-shot: frozen vs fine-tuning 1e-04: 97.0% → 83.8%; zmiana -13.2 p.p.; próg SD 2.1 p.p. Różnica przekracza próg.
- resnet18 20-shot: frozen vs fine-tuning 1e-03: 97.0% → 10.0%; zmiana -87.0 p.p.; próg SD 2.1 p.p. Różnica przekracza próg.
- resnet18 30-shot: liniowy vs kosinusowy: 95.4% → 95.2%; zmiana -0.2 p.p.; próg SD 4.9 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 30-shot: euklidesowy vs kosinusowy: 95.2% → 95.2%; zmiana +0.0 p.p.; próg SD 5.3 p.p. Brak jednoznacznej przewagi według tego kryterium.
- resnet18 30-shot: frozen vs fine-tuning 1e-04: 95.4% → 81.2%; zmiana -14.2 p.p.; próg SD 7.0 p.p. Różnica przekracza próg.
- resnet18 30-shot: frozen vs fine-tuning 1e-03: 95.4% → 10.6%; zmiana -84.8 p.p.; próg SD 3.6 p.p. Różnica przekracza próg.
- CNN vs resnet18 frozen: 12.4% → 96.0%; zmiana +83.6 p.p.; próg SD 3.8 p.p. Różnica przekracza próg.
- vgg16, 1 vs 10-shot: 52.8% → 71.6%; zmiana +18.8 p.p.; próg SD 6.2 p.p. Różnica przekracza próg.
- vgg16, 10 vs 20-shot: 71.6% → 80.0%; zmiana +8.4 p.p.; próg SD 6.2 p.p. Różnica przekracza próg.
- vgg16, 20 vs 30-shot: 80.0% → 85.2%; zmiana +5.2 p.p.; próg SD 5.1 p.p. Różnica przekracza próg.
- vgg16 1-shot: liniowy vs kosinusowy: 52.8% → 59.6%; zmiana +6.8 p.p.; próg SD 9.8 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 1-shot: euklidesowy vs kosinusowy: 35.6% → 59.6%; zmiana +24.0 p.p.; próg SD 9.8 p.p. Różnica przekracza próg.
- vgg16 1-shot: frozen vs fine-tuning 1e-04: 52.8% → 37.2%; zmiana -15.6 p.p.; próg SD 6.8 p.p. Różnica przekracza próg.
- vgg16 1-shot: frozen vs fine-tuning 1e-03: 52.8% → 12.0%; zmiana -40.8 p.p.; próg SD 3.9 p.p. Różnica przekracza próg.
- VGG 1-shot cosine: bez PCA vs PCA: 59.6% → 57.0%; zmiana -2.6 p.p.; próg SD 9.8 p.p. Brak jednoznacznej przewagi według tego kryterium.
- VGG 1-shot euclidean: bez PCA vs PCA: 35.6% → 35.6%; zmiana +0.0 p.p.; próg SD 7.6 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 10-shot: liniowy vs kosinusowy: 71.6% → 89.4%; zmiana +17.8 p.p.; próg SD 6.2 p.p. Różnica przekracza próg.
- vgg16 10-shot: euklidesowy vs kosinusowy: 83.6% → 89.4%; zmiana +5.8 p.p.; próg SD 5.9 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 10-shot: frozen vs fine-tuning 1e-04: 71.6% → 65.4%; zmiana -6.2 p.p.; próg SD 6.2 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 10-shot: frozen vs fine-tuning 1e-03: 71.6% → 10.4%; zmiana -61.2 p.p.; próg SD 6.2 p.p. Różnica przekracza próg.
- VGG 10-shot cosine: bez PCA vs PCA: 89.4% → 89.0%; zmiana -0.4 p.p.; próg SD 5.9 p.p. Brak jednoznacznej przewagi według tego kryterium.
- VGG 10-shot euclidean: bez PCA vs PCA: 83.6% → 83.6%; zmiana +0.0 p.p.; próg SD 5.9 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 20-shot: liniowy vs kosinusowy: 80.0% → 88.6%; zmiana +8.6 p.p.; próg SD 6.0 p.p. Różnica przekracza próg.
- vgg16 20-shot: euklidesowy vs kosinusowy: 86.0% → 88.6%; zmiana +2.6 p.p.; próg SD 6.0 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 20-shot: frozen vs fine-tuning 1e-04: 80.0% → 69.8%; zmiana -10.2 p.p.; próg SD 10.5 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 20-shot: frozen vs fine-tuning 1e-03: 80.0% → 10.0%; zmiana -70.0 p.p.; próg SD 5.1 p.p. Różnica przekracza próg.
- VGG 20-shot cosine: bez PCA vs PCA: 88.6% → 87.6%; zmiana -1.0 p.p.; próg SD 6.3 p.p. Brak jednoznacznej przewagi według tego kryterium.
- VGG 20-shot euclidean: bez PCA vs PCA: 86.0% → 86.0%; zmiana +0.0 p.p.; próg SD 5.9 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 30-shot: liniowy vs kosinusowy: 85.2% → 88.2%; zmiana +3.0 p.p.; próg SD 6.1 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 30-shot: euklidesowy vs kosinusowy: 85.0% → 88.2%; zmiana +3.2 p.p.; próg SD 6.4 p.p. Brak jednoznacznej przewagi według tego kryterium.
- vgg16 30-shot: frozen vs fine-tuning 1e-04: 85.2% → 73.2%; zmiana -12.0 p.p.; próg SD 4.6 p.p. Różnica przekracza próg.
- vgg16 30-shot: frozen vs fine-tuning 1e-03: 85.2% → 10.0%; zmiana -75.2 p.p.; próg SD 4.6 p.p. Różnica przekracza próg.
- VGG 30-shot cosine: bez PCA vs PCA: 88.2% → 87.2%; zmiana -1.0 p.p.; próg SD 6.1 p.p. Brak jednoznacznej przewagi według tego kryterium.
- VGG 30-shot euclidean: bez PCA vs PCA: 85.0% → 84.8%; zmiana -0.2 p.p.; próg SD 6.6 p.p. Brak jednoznacznej przewagi według tego kryterium.
- CNN vs vgg16 frozen: 12.4% → 71.6%; zmiana +59.2 p.p.; próg SD 6.2 p.p. Różnica przekracza próg.

## Wnioski
Transfer wiedzy wyraźnie poprawia wyniki względem CNN od podstaw. Augmentacja nie zwiększa liczby niezależnych źródeł: support zawiera odpowiednio 10, 100, 100 i 100 unikalnych obrazów. Korzyści z dodatkowych kopii zależą od architektury. Wysoki learning rate pogarsza wyniki; nie dowodzi to katastroficznego zapominania bez pomiaru zachowania wiedzy ImageNet. Pięć epizodów ogranicza możliwość uogólnienia.

## BatchNorm
- adapt: 92.2% ± 4.1%.
- batch: 54.6% ± 5.0%.
- frozen: 94.8% ± 3.7%.
- full: 92.4% ± 4.1%.
- Frozen BN vs batch: 94.8% → 54.6%; zmiana -40.2 p.p.; próg SD 5.0 p.p. Różnica przekracza próg.
- Frozen BN vs adapt: 94.8% → 92.2%; zmiana -2.6 p.p.; próg SD 4.1 p.p. Brak jednoznacznej przewagi według tego kryterium.
- Frozen BN vs full: 94.8% → 92.4%; zmiana -2.4 p.p.; próg SD 4.1 p.p. Brak jednoznacznej przewagi według tego kryterium.
Statystyki ImageNet mogą być stabilniejsze przy małym support. Batch Statistics korzysta ze statystyk bieżącej partii, również query (ocena transdukcyjna, bez etykiet); pozostałe warianty nie aktualizują statystyk na query. Full BN trenuje tylko parametry BN i głowę.
