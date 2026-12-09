# Step 12B — Correzione prestazionale della valutazione finale

## Problema

La versione precedente di `graphsage/metrics.py` ricostruiva `set(targets.tolist())` **una volta per ogni link positivo** nella funzione `_rank_source`. Quando una sorgente ha molti destinatari positivi, l'overhead CPU può diventare elevato.

## Correzione minima

Sostituire soltanto la riga:

```python
if any(int(t) not in set(targets.tolist()) for t in positive_targets):
```

con:

```python
if positive_targets and not positive_targets.issubset(set(targets.tolist())):
```

La verifica è logicamente equivalente per gli insiemi di indici interi usati nel progetto. L'insieme dei candidati viene ora creato **una volta per sorgente**, anziché una volta per positivo. Il ranking e le metriche restano invariati.

## Installazione manuale

1. Interrompere il processo originale con `Ctrl+C` nel suo terminale.
2. Conservare il log e lasciare intatti eventuali output incompleti del tentativo interrotto.
3. Fare una copia di `graphsage/metrics.py` (versione Step 12) prima di sostituirlo.
4. Copiare manualmente `graphsage/metrics.py` dallo ZIP al percorso omonimo nel progetto.
5. Aggiungere i due file documentali dello ZIP sotto `docs/`.
6. Eseguire i self-test e il preflight come prima.
7. Ripetere lo stesso comando holdout **senza cambiare opzioni** eccetto `--output-dir`, scegliendo una cartella nuova, ad esempio `reports/final_test_holdout_retry_technical`. Non effettuare alcuna selezione basata sui risultati del test.

## Tracciabilità

L'accesso al test è già iniziato nel tentativo originale: documentare quindi il secondo avvio come **retry tecnico per problema prestazionale**, non come secondo esperimento indipendente. Non modificare checkpoint, seed, split, score, politica di ranking, budget o metriche. Se dopo il fix il processo continua a non avanzare, fermarsi e verificare la CPU e il punto di esecuzione anziché introdurre ulteriori modifiche empiriche.

Il pacchetto non contiene né legge file del test.
