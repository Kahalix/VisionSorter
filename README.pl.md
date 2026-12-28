# EdgeAI-VisionSorter

[English version](README.md)

EdgeAI-VisionSorter to projekt sortownika taśmowego, który będzie rozdzielać owoce według widocznych oznak zepsucia. Raspberry Pi 3 Model B+ rozpozna rodzaj owocu i oceni wygląd jego powierzchni na podstawie jednego zdjęcia.

## Stan projektu

Pierwszym celem jest klasyfikacja obrazu z pliku JPEG na Pi bez dostępu do internetu. Plan obejmuje dostrojenie modelu MobileNet V3 Small w PyTorch na PC, eksport do ONNX i porównanie inferencji FP32 oraz INT8 na CPU. Trening i próby sprzętowe są jeszcze przed nami. Pierwsze testy taśmy obejmą jabłka, banany i pomarańcze.

## Jak będzie działać sortowanie

W każdym cyklu Stop & Go sterownik STM32F411 zatrzyma taśmę z jednym owocem pod kamerą. ESP32-S3 prześle zdjęcie JPEG z kamery OV3660 do Pi. Pi uruchomi model w ONNX Runtime i wybierze pojemnik. STM32F411 ustawi rynnę przed ponownym uruchomieniem taśmy.

| Pojemnik | Reguła wyboru |
|---|---|
| A | Model uzna owoc za świeży, a pewność wyniku osiągnie lub przekroczy próg. |
| B | Pewność wyniku spadnie poniżej progu (`UNKNOWN`). Operator oceni owoc ręcznie. |
| C | Model uzna owoc za zepsuty, a pewność wyniku osiągnie lub przekroczy próg. |

Próg pewności zostanie dobrany na zbiorze walidacyjnym. Błąd wykonania zdjęcia, komunikacji lub inferencji (`FAULT`) zatrzyma cykl bez przypisania pojemnika.

Model może z dużą pewnością błędnie rozpoznać obcy przedmiot. Jedno zdjęcie nie wystarcza do oceny, czy owoc nadaje się do spożycia.

## Dane

Projekt wykorzysta oryginalne zdjęcia ze zbioru [Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality](https://data.mendeley.com/datasets/bdd69gyhv8/1), wersja 1. Autorzy to Nusrat Sultana, Musfika Jahan i Mohammad Shorif Uddin (2022). Zbiór jest dostępny na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Model będzie rozróżniał 16 klas. Każdy z ośmiu rodzajów owoców (jabłko, banan, pomarańcza, winogrono, gujawa, jujuba, granat i truskawka) występuje w dwóch stanach, świeżym i zepsutym. Według [tabeli 1 w publikacji](https://doi.org/10.1016/j.dib.2022.108552) na każdą klasę przypada 200 oryginałów, łącznie 3200 zdjęć. Po rozpakowaniu potwierdziliśmy po 200 plików JPEG w każdym z 16 katalogów klas. Najpierw podzielimy oryginały, a losowe przekształcenia będziemy stosować na bieżąco wyłącznie podczas treningu. Pominiemy gotowe obrazy po augmentacji dostarczone przez autorów.

Zobacz [dziennik decyzji projektowych po angielsku](DECISIONS.md) oraz [deklarację wykorzystania AI](AI_USAGE.md).
