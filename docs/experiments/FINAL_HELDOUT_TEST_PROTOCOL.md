# Step 12 — Valutazione finale del test temporale (protocollo congelato)

## Stato

- VALIDATION conclusa: `2024__to__Jan-Jul_25`.
- Architettura principale selezionata: `graphsage_popularity`, **ranking globale** (senza quote).
- Controllo strutturale: `graphsage` originale.
- Refit dei due modelli **da zero** sulle quattro transizioni fino a `2024__to__Jan-Jul_25`.
- Epoche finali prefissate prima del test: GraphSAGE **12**, GraphSAGE+popolarità **13**.
- Il test finale `Jan-Jul_25__to__Jul_25` NON viene aperto dai self-test né da `--test-preflight`.

## Installazione manuale (nessun comando di estrazione)

Copia i file dall'archivio nello stesso albero del progetto:

| File nello ZIP | Percorso sotto `GraphSAGETemporalLinkPrediction/` | Azione |
| --- | --- | --- |
| `graphsage/metrics.py` | `graphsage/metrics.py` | **sostituisci**, facendo prima una copia di backup |
| `docs/FINAL_HELDOUT_TEST_PROTOCOL.md` | `docs/FINAL_HELDOUT_TEST_PROTOCOL.md` | aggiungi |
| `docs/FINAL_HELDOUT_TEST_PATCH_MANIFEST.json` | `docs/FINAL_HELDOUT_TEST_PATCH_MANIFEST.json` | aggiungi |

NON sostituire altri moduli, checkpoint, dataset o report. La versione di partenza di `metrics.py` è esattamente lo Step 11, SHA-256 `a4a4755093203f022e93701f94d5e07df18512f2d27d12bcfd603f3c6669c2bc`.

## Fase A: controlli senza accesso al test

Da PowerShell, nella root del progetto, esegui:

```powershell
python -m graphsage.metrics --self-test
python -m graphsage.supervised_train --self-test
```

Il **preflight** controlla solo entrambi i checkpoint finali e gli iperparametri fissati. Non apre la directory del test e non scrive report:

```powershell
python -m graphsage.metrics `
  --test-preflight `
  --device cuda `
  --max-sources 0 `
  --top-links 100000 `
  --network-properties `
  --path-sources 32 `
  --graphsage-checkpoint ".\reports\rolling_retrain\graphsage\stage_04_final_refit\graphsage_mean_temporal.pt" `
  --popularity-checkpoint ".\reports\rolling_popularity\graphsage_popularity\stage_04_final_refit\graphsage_popularity_temporal.pt" `
  --output-dir ".\reports\final_test_holdout"
```

**Fermarsi dopo il preflight e verificare l'output.** Il preflight non produce metriche di test. Non lanciare il comando seguente fino alla verifica del protocollo.

## Fase B: una sola valutazione del test (solo dopo preflight approvato)

Il comando effettivo è identico, ma utilizza `--test-final` e richiede **anche** `--confirm-frozen-test`:

```powershell
python -m graphsage.metrics `
  --test-final `
  --confirm-frozen-test `
  --device cuda `
  --max-sources 0 `
  --top-links 100000 `
  --network-properties `
  --path-sources 32 `
  --graphsage-checkpoint ".\reports\rolling_retrain\graphsage\stage_04_final_refit\graphsage_mean_temporal.pt" `
  --popularity-checkpoint ".\reports\rolling_popularity\graphsage_popularity\stage_04_final_refit\graphsage_popularity_temporal.pt" `
  --output-dir ".\reports\final_test_holdout"
```

Questo comando legge esplicitamente le label del test e deve essere l'**unica valutazione per la scelta già congelata**. I risultati non vanno usati per alterare feature, epoche, iperparametri, quote o decoder. In caso di errore puramente tecnico, documentare causa ed eventuale riesecuzione identica.

## Verifiche automatiche

- Checkpoint original GraphSAGE Stage 4: esattamente quattro transizioni, epoca 12, seed 42, validation `None`, nessun threshold ereditato.
- Checkpoint GraphSAGE+popolarità Stage 4: esattamente quattro transizioni, epoca 13, seed 42, validation `None`, prior `log1p(indegree_target_storico)`.
- Esclude i checkpoint Stage 3 anche se hanno nomi simili. Non usa la baseline testuale Stage 3 come se fosse un refit Stage 4.
- Budget invariabile **100.000** archi, tutte le sorgenti, K=(10,50,100), seed 42, batch size 8.192, 32 BFS per la topologia; `--overwrite` rifiutato.
- Il ranking completo considera tutte le coppie dirette ammissibili con almeno un utente nuovo, escludendo old→old e self-loop. Le label NON entrano negli embedding o nel prior. I pareggi sono risolti per indice target crescente.
- I punteggi usati nel test provengono dai checkpoint Stage 4, senza normalizzazioni o soglie ottimizzate sul test.

## Output della fase B

In `reports/final_test_holdout/`:

| File | Contenuto |
| --- | --- |
| `comparison.csv` | MAP completa, MAP@K, P@K, R@K, F1 globale a budget 100.000, Top-L hit e composizione per categoria |
| `category_metrics.csv` | MAP, MAP@K, P@K, R@K esatte all'interno di `old->new`, `new->old`, `new->new` |
| `sampled_binary_metrics.csv` | AUC e AP su **10.000 positivi e negativi 1:1**, F1 con soglia fissa logit 0. I numeri non misurano la prevalenza reale. |
| `network_properties.csv` | storia, rete reale del test, rete predetta GraphSAGE e rete predetta GraphSAGE+popolarità |
| `experiment.json` | Protocollo, hash SHA-256 di tutti gli input e checkpoint, report e limiti |
| `<modello>/summary.json` | Resoconto del ranking completo per il modello |
| `<modello>/per_source.csv` | AP per sorgente, inclusi utenti senza positivi |
| `<modello>/per_source_category.csv` | Diagnosi AP per sorgente/categoria |
| `<modello>/top_predictions.csv` | Prime 100.000 coppie, score, direzione, indicator `observed_in_test` |
| `<modello>/prediction_network_preview.png` | Esempi concreti di link predetti con ID anonimizzati |
| `<modello>/top_scores_preview.png` | Distribuzione dei top-score come figura |

## Limitazioni metodologiche

1. Gli archi non hanno timestamp esatti. Il periodo attribuito segue la **prima apparizione osservata**, non il vero istante di formazione del link.
2. Gli embedding testuali degli utenti nuovi sono quelli dello snapshot di arrivo: si prevede il link **dopo aver visto il contenuto disponibile degli utenti arrivati, ma prima dei loro nuovi archi**. Non si dichiara previsione pre-arrivo.
3. I modelli hanno quantità di parametri e prior differenti; GraphSAGE+popolarità ha 410.241 parametri, GraphSAGE originale 410.113.
4. Le reti generate aggiungono soltanto i 100.000 archi maggiormente scored e per questo possono avere densità diversa dalla rete reale. Non attribuire a un solo modello eventuali gap topologici.
5. Shortest path è stimato con BFS a sorgenti campionate sulla componente connessa maggiore della **proiezione non orientata**; Louvain e clustering sono calcolati sulla stessa proiezione.
6. ROC-AUC e AP del campione 1:1 non sono misure candidate-complete: sono riportate separatamente dalla MAP e dalle metriche Top-L. Il threshold F1=0,5 è fissato a priori e **non calibrato**.
7. Solo GraphSAGE e GraphSAGE+popolarità sono testati come refit finali. La baseline feature-only non è stata riaddestrata su quattro transizioni e non è direttamente confrontabile in questa fase senza un refit già scelto prima di aprire il test.
8. Gli archi non osservati entro lo snapshot non sono necessariamente falsi per sempre.

## Test tecnici svolti prima di rilasciare Step 12

- Self-test metriche e ranking Step 11: superati.
- Checkpoint Stage 4 reale GraphSAGE+popolarità, `weights_only=True`: correttamente riconosciuto, e **rifiutato** nel vecchio percorso di validation.
- Un checkpoint GraphSAGE Stage 4 simulato **esclusivamente per prova di compatibilità**: accettato nel nuovo percorso e rifiutato nella vecchia validation.
- End-to-end scoring di tutte le coppie di un minuscolo grafo artificiale: categoria, MAP, grafici, top predictions e campione AUC/F1: superati.
- Simulazione dell'orchestrazione e dei report: superata. La prova di preflight ha accertato che non viene chiamato il loader del test.
- **NESSUN file della transizione test reale è stato letto per realizzare o verificare questa patch**.
