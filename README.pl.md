# EdgeAI-VisionSorter

[English version](README.md)

EdgeAI-VisionSorter to projekt sortownika taśmowego, który będzie rozdzielać owoce według widocznych oznak zepsucia. Raspberry Pi 3 Model B+ rozpozna rodzaj owocu i oceni wygląd jego powierzchni na podstawie jednego zdjęcia.

## Stan projektu

Modelem referencyjnym jest **MobileNetV3 Small C w formacie PyTorch FP32**. Na [ustalonym zbiorze testowym](results/evaluation/README.md#test-results) model poprawnie sklasyfikował 473 z 479 zdjęć (98,75%) przed zastosowaniem progu pewności. Na [zdjęciach z telefonu](results/evaluation/README.md#generalization-to-phone-images) rozpoznał gatunek na 3 z 12 ujęć znanych owoców i odrzucił 11 z 32 zdjęć obiektów spoza obsługiwanych klas (OOD). Skuteczność w warunkach stanowiska z kamerą OV3660 wymaga osobnego pomiaru.

Pierwszym celem jest klasyfikacja pliku JPEG na Raspberry Pi bez dostępu do internetu. Dalsze prace obejmują eksport MobileNetV3 Small do ONNX i porównanie inferencji FP32 oraz INT8 na CPU. Pierwsze testy taśmy obejmą jabłka, banany i pomarańcze.

## Jak będzie działać sortowanie

W każdym cyklu Stop & Go sterownik STM32F411 zatrzyma taśmę z jednym owocem pod kamerą. ESP32-S3 prześle zdjęcie JPEG z kamery OV3660 do Pi. Pi uruchomi model w ONNX Runtime i wybierze pojemnik. STM32F411 ustawi rynnę przed ponownym uruchomieniem taśmy.

[Reguła sortowania według pewności (POL1)](vision/policy.py) wykorzystuje najwyższy wynik Softmax spośród 16 klas. [Próg FP32](models/EXP-037/metadata.json) wybrano na zbiorze walidacyjnym. Odrzucane są tylko wyniki ściśle poniżej progu (`confidence < threshold`).

| Pojemnik | Reguła wyboru |
|---|---|
| A | Zaakceptowana klasa Fresh (`OK`, owoc świeży). |
| B | Pewność wyniku spadnie poniżej progu (`UNKNOWN`). Operator oceni owoc ręcznie. |
| C | Zaakceptowana klasa Rotten (`BAD`, owoc zepsuty). |

Błąd wykonania zdjęcia, komunikacji lub inferencji (`FAULT`) zatrzyma cykl bez przypisania pojemnika.

Model może z dużą pewnością błędnie rozpoznać obcy przedmiot. Jedno zdjęcie nie wystarcza do oceny, czy owoc nadaje się do spożycia.

## Dane

Projekt wykorzystuje oryginalne zdjęcia ze zbioru [Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality](https://data.mendeley.com/datasets/bdd69gyhv8/1), wersja 1. Autorzy to Nusrat Sultana, Musfika Jahan i Mohammad Shorif Uddin (2022). Zbiór jest dostępny na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Zbiór obejmuje osiem rodzajów owoców (jabłko, banan, pomarańcza, winogrono, gujawa, jujuba, granat i truskawka) w dwóch stanach (świeży i zepsuty). Według [tabeli 1 w publikacji](https://doi.org/10.1016/j.dib.2022.108552) na każdą z 16 klas przypada 200 oryginałów, łącznie 3200 zdjęć. Pominięto dostarczone ze zbiorem obrazy po augmentacji. Losowe przekształcenia są stosowane wyłącznie do zdjęć treningowych.

Zobacz [dziennik decyzji projektowych po angielsku](DECISIONS.md) oraz [deklarację wykorzystania AI](AI_USAGE.md).

## Zamrożony podział i baseline na PC

Po wykluczeniu [siedmiu identycznych kopii](data/exclusions.csv) [manifest](data/split.csv) obejmuje 3193 zdjęcia w 2607 grupach. Do zbioru treningowego trafiło 2235 zdjęć, do walidacyjnego i testowego po 479. Przypisanie wszystkich ujęć z danej grupy do jednego podzbioru ogranicza [ryzyko przecieku danych](results/eda/README.md#residual-leakage-risk) między treningiem a oceną modelu.

Do porównań modeli służy ten sam manifest. Identyfikator podziału to skrót SHA-256 pliku `split.csv`. [Atrybuty Git](.gitattributes) chronią zakończenia linii w `data/*.csv` przed konwersją.

Polecenia na PC należy uruchamiać pojedynczo z katalogu głównego projektu w Pythonie 3.12 na Linuksie. Baseline wymaga tylko biblioteki standardowej, manifestu i [logu eksperymentów](experiments.csv). Każdy przebieg dopisuje wiersz do logu i zapisuje osobny wynik JSON.

```bash
python3 -m ml.baseline
```

[Klasyfikator większościowy](results/baseline/EXP-023.json) zawsze przewiduje klasę `FreshApple`. W zbiorze treningowym 15 klas liczy po 140 zdjęć. Remis rozstrzyga najniższy indeks klasy. Zarówno na walidacji, jak i na teście wynik dla 16 klas wynosi **6,263% accuracy** i **0,007367 macro-F1**.

## Wejście modelu na PC

[Moduł danych PyTorch](ml/data/dataset.py) sprawdza zamrożony manifest i wczytuje każde zdjęcie na żądanie. Indeksy klas zachowują [kolejność z baseline](results/baseline/EXP-023.json). Po korekcie orientacji EXIF obraz RGB jest skalowany proporcjonalnie z interpolacją biliniową do granic 224 × 224. Szare dopełnienie (128 w każdym kanale) centruje kadr. Nadmiarowy piksel trafia na prawą stronę lub na dół. Wynikiem jest tensor float32 w układzie CHW z normalizacją ImageNet.

Wariant C dostraja ostatnie trzy moduły ekstraktora i klasyfikator. Trening, walidacja i inferencja korzystają z deterministycznego preprocessingu A. W [porównaniu strategii](results/evaluation/README.md#training-strategy-comparison) C uzyskał średnie macro-F1 równe 0,9854 dla trzech wartości ziarna losowego. [Próg pewności](results/evaluation/README.md#confidence-threshold-selection) wybrano wyłącznie na walidacji.

[Raport ewaluacji](results/evaluation/README.md) zawiera [analizę dziesięciu przypadków](results/evaluation/README.md#error-analysis), wyniki prób OOD i [instrukcję odtworzenia oceny](results/evaluation/README.md#reproducing-the-evaluation). Wagi i prywatne zdjęcia pozostają poza publicznym repozytorium. Zapisane wyniki można sprawdzić bez tych plików.

## Kontrola oryginałów na PC

Poza repozytorium należy rozpakować tylko oryginalne zdjęcia. Katalog z 16 folderami klas wskazuje argument `--data-dir`, a w razie jego braku zmienna `DATASET_ROOT`. Domyślna ścieżka `../datasets/sultana-2022/raw/Original Image/` jest względna wobec katalogu głównego projektu.

Polecenie `python3 -m ml.data.split` odtwarza podział z oryginałów i [zaakceptowanych powiązań](data/group_links.csv) z ziarnem losowym równym 42, po czym sprawdza manifest i listę wykluczeń. Weryfikacja podziału i baseline działają bez SIFT, DINOv2 i pamięci podręcznej obrazów.

Do analizy zdjęć potrzebne jest środowisko wirtualne. W PyCharm należy wybrać ten sam interpreter `.venv/bin/python` i moduł `ml.prepare`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python -m ml.prepare
```

Moduł `ml.prepare` aktualizuje log, wykresy i podsumowanie w [raporcie EDA](results/eda/README.md). Opcja `--review-dir` zapisuje też wykaz zdjęć i listę par do dalszej analizy.

### Opcjonalna analiza podobnych ujęć na PC

Poniższe polecenia tworzą wykaz zdjęć i uruchamiają pilotaż dla FreshApple oraz wybranych par kontrolnych. Pełny przebieg porównuje cechy SIFT w obrębie każdego rodzaju owocu w obu stanach jakości i wyszukuje sąsiadów pHash w całym zbiorze. Każdy przebieg analizy podobieństw zapisuje osobne podsumowanie w `results/eda/`.

```bash
.venv/bin/python -m pip install -r requirements-review.txt
.venv/bin/python -m ml.prepare --review-dir "../eda-review"
.venv/bin/python -m ml.similarity --review-dir "../eda-review" --pilot
.venv/bin/python -m ml.similarity --review-dir "../eda-review"
```

Pełny przebieg zapisuje wyniki porównania par w `similarity.json` bez zmiany manifestu. Katalog przeglądu, wagi i pamięć podręczna powinny pozostać poza repozytorium. Polecenie `.venv/bin/python -m ml.similarity.examples` odtwarza [przykłady dopasowań](results/eda/inliers.jpg).

### Wyszukiwanie podobnych zdjęć z DINOv2 na PC

Po pełnym przebiegu SIFT można użyć [DINOv2 ViT-B/14](https://huggingface.co/facebook/dinov2-base) z zamrożonymi wagami. [Środowisko analizy](requirements-review.txt) zawiera PyTorch w wersji CPU. Wszystkie kroki wymagają tego samego zestawu oryginałów.

```bash
review="../eda-review"
revision=f9e44c814b77203eaa57a6bdbbd535f21ede1415
mkdir -p "$review/dinov2-base"
curl -fsSL "https://huggingface.co/facebook/dinov2-base/resolve/$revision/{config.json,preprocessor_config.json,model.safetensors}" -o "$review/dinov2-base/#1"
.venv/bin/python -m ml.embeddings --review-dir "$review" --pilot
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m ml.embeddings --review-dir "$review"
```

Pilotaż porównuje dwa sposoby przygotowania obrazu. Pełny przebieg tworzy rankingi dla wszystkich oryginałów z zachowaniem całego kadru. Zapisane wektory cech można wykorzystać ponownie, jeśli zgadzają się SHA-256 zdjęcia, rewizja modelu i sposób przygotowania obrazu. Aby pominąć pamięć podręczną, należy wykonać wszystkie kroki analizy w nowym katalogu przeglądu.
