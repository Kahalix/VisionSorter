# Wykorzystanie narzędzi AI

W projekcie korzystałem z ChatGPT i Codex (OpenAI) jako asystentów do programowania, wyszukiwania źródeł i konsultowania rozwiązań technicznych.

Decyzje projektowe podejmowałem samodzielnie po rozważeniu dostępnych alternatyw. Dotyczyły one między innymi wyboru zbioru danych, modelu, architektury systemu, sposobu przygotowania i podziału danych oraz strategii uczenia. Najważniejsze decyzje wraz z uzasadnieniem opisałem w [DECISIONS.md](DECISIONS.md).

Kod generowany przez AI przeglądałem, a poprawność jego działania sprawdzałem na podstawie testów, wyników liczbowych i wykresów. Obejrzałem również wybrane fotografie, przygotowałem własny zbiór zdjęć oraz zaplanowałem dodatkowe eksperymenty na podstawie analizy uzyskanych wyników.

## Zakres wykorzystania

### ChatGPT (OpenAI)

- Wyszukiwanie publicznie dostępnych zbiorów danych i publikacji naukowych.
- Wyszukiwanie i porównywanie metod uczenia pod kątem ich przydatności w projekcie.
- Konsultacje dotyczące architektury systemu i organizacji projektu.
- Przegląd kodu i dokumentacji oraz sugerowanie poprawek.

### Codex (OpenAI)

- Generowanie i refaktoryzacja kodu do analizy i przygotowania danych, treningu oraz ewaluacji modelu.
- Przygotowanie narzędzi do przeglądu fotografii i pomoc w ich wizualnym porównywaniu.
- Przygotowanie wykresów i zestawień wyników oraz wsparcie przy redagowaniu dokumentacji.

## Weryfikacja informacji

Informacje dotyczące wybranego zbioru danych zweryfikowałem na podstawie repozytorium Mendeley Data oraz publikacji autorów.

## Przykład błędu AI

W wygenerowanym kodzie do obliczania współczynnika odrzuceń obiektów nieznanych (URR) o ważności predykcji decydowała obecność przypisanego pojemnika.

Podczas przeglądu kodu zauważyłem, że rekord oznaczony jako awaria techniczna (`FAULT`) z błędnie przypisanym pojemnikiem B mógłby zostać uznany za poprawne odrzucenie obiektu.

Próba na danych syntetycznych potwierdziła problem. Pojedynczy rekord `FAULT` z przypisanym pojemnikiem B dawał URR równy 100% mimo braku ważnych predykcji.

Po poprawce do obliczania URR trafiają wyłącznie rekordy o statusie `PREDICTED`. Test regresyjny sprawdza również, czy przy samych awariach URR pozostaje nieokreślony.

Błąd został wykryty i poprawiony przed przeprowadzeniem eksperymentów OOD, dzięki czemu nie wpłynął na raportowane wyniki.

- [Implementacja](ml/ood.py)
- [Testy](tests/test_ood.py)
