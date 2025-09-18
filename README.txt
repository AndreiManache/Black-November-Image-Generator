Black November – Generator imagini (Python)
==========================================

1) Instalează dependențele:
   pip install pillow requests python-dateutil

2) Pregătește CSV-ul cu capete:
   ad_id,image_url,price_old,price_new
   Exemple în input_sample.csv

   Reguli:
   - dacă price_old > price_new => afișăm preț vechi tăiat + preț nou + "-X €"
   - altfel => doar banner "BLACK NOVEMBER" (fără prețuri)
   - poți folosi "10,800" sau "10800" – scriptul normalizează.

3) Rulează:
   python generate_black_november.py input.csv --out out --size 1280x960

4) Rezultate:
   - imaginile ies în folderul "out" cu numele <ad_id>.jpg
   - fiecare anunț este logat în consolă.
