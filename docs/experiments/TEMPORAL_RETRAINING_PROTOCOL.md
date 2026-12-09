# Protocollo rolling-origin: GraphSAGE e baseline (retraining da zero)

**Stato:** implementato in `graphsage/supervised_train.py` (modalita' opzionale); **NON modifica** il training condiviso precedente o i suoi checkpoint. Gli esperimenti precedenti restano confronti esplorativi separati.

## Motivazione

Il modello originale usato per la prima validation e' **un unico modello** addestrato su tre transizioni. Questa aggiunta realizza una valutazione *rolling-origin* con storia espandente: ogni volta che uno snapshot diventa osservabile, si riaddestra un nuovo modello **da zero** sui collegamenti di tutte le transizioni passate e si valuta la transizione successiva ancora non osservata.

Le feature dei nuovi utenti provengono dai loro post dello snapshot di arrivo; gli archi dello snapshot di arrivo sono SOLO etichette della validation, mai utilizzati dal grafo di aggregazione GraphSAGE. Non si stanno predicendo link *prima* che siano disponibili i post di quegli utenti.

| Stage | Transizioni usate per TRAIN | Transizione VALIDATION | Uso del test finale |
|---|---|---|---|
| 1 | 2016–2021 → 2022 | 2022 → 2023 | Nessuno |
| 2 | 2016–2021 → 2022; 2022 → 2023 | 2023 → 2024 | Nessuno |
| 3 | le prime tre transizioni fino al 2024 | 2024 → Jan–Jul 2025 | Nessuno |
| 4, refit finale | le prime quattro transizioni fino a Jan–Jul 2025 | **Nessuna**: numero di epoche fissato alla migliore epoca dello stage 3 | **Nessuno** |

Non e' possibile formare un training di link prediction ante-2022, perche' manca uno snapshot precedente al periodo 2016–2021 con etichette di nuovi collegamenti. La quarta fase **non e' una validation**: prepara il modello con tutta la storia disponibile prima del test `Jan-Jul 25 → Jul 25`, che verra' eseguito solo piu' avanti con protocollo congelato.

## Proprietà verificabili

- Ogni stage chiama nuovamente `fix_seeds`, crea un `nn.Module` e un optimizer `AdamW` **nuovi** (non usa i pesi/checkpoint dello stage precedente). Lo SHA-256 dei **pesi iniziali** e' salvato in `run_manifest.json`; a seed, architettura e versione software invariati, l'hash iniziale deve coincidere fra stage.
- `FeatureScaler.fit` usa **solo le transizioni di training dello stage**, mai la validation o il test.
- I positivi di validation provengono soltanto dallo snapshot immediatamente successivo. Lo `negative sampling` esclude tutti i positivi di quello snapshot e mantiene le categorie `old→new`, `new→old`, `new→new`.
- La selezione del checkpoint usa la **ROC-AUC su negativi campionati**. Le metriche `AP`, `F1` e `MAP` campionate **non** equivalgono alla MAP *candidate-complete*; e' necessario il ranking completo per il report finale.
- La fase 4 riusa solo il **numero di epoche** scelto allo stage 3; non usa una validation dentro lo stesso dataset di addestramento. La soglia decisionale viene lasciata `None`, perche' non e' automaticamente calibrata dopo un refit.
- I metadati registrano che i timestamp effettivi dei follow sono sconosciuti. `nuovo` = prima osservazione nel dataset.
- Non vengono letti file di `Jan-Jul_25__to__Jul_25`, neppure per calcolarne hash o statistiche. Non vengono processati file sintetici.

## Installazione

Estrarre `graphsage_rolling_retrain_step9.zip` nella radice di `GraphSAGETemporalLinkPrediction`, dopo aver conservato una copia locale di `graphsage/supervised_train.py`. Lo ZIP sostituisce **solo** `graphsage/supervised_train.py` e aggiunge **solo** questo file di documentazione in `docs/`.

### Controlli senza training

```powershell
python -m graphsage.supervised_train --self-test
python -m graphsage.supervised_train --rolling-dry-run
python -m graphsage.supervised_train --rolling-smoke-test --device cuda
```

Il `--rolling-smoke-test` usa la prima transizione di training, una validation successiva, una sola epoca e al massimo 16 coppie positive per split; non crea output.

### Tre stage da zero (separati; `--rolling-stage all` li esegue in sequenza)

```powershell
python -m graphsage.supervised_train --rolling-stage 1 --device cuda --epochs 20 --patience 5 --validation-max-positives 10000 --output-dir ".\reports\rolling_retrain"
python -m graphsage.supervised_train --rolling-stage 2 --device cuda --epochs 20 --patience 5 --validation-max-positives 10000 --output-dir ".\reports\rolling_retrain"
python -m graphsage.supervised_train --rolling-stage 3 --device cuda --epochs 20 --patience 5 --validation-max-positives 10000 --output-dir ".\reports\rolling_retrain"
```

Non impostare `--train-max-positives` se si desidera il training con tutti i positivi. Il valore di `--validation-max-positives 10000` mantiene il protocollo di validation campionata degli esperimenti preesistenti. Usa **gli stessi argomenti** per tutti gli stage; `rolling_summary.csv` blocca la fusione accidentale di configurazioni differenti.

Il refit finale **non va eseguito finche' non sono stati controllati gli stage 1–3**; quando sara' opportuno, usando gli stessi argomenti rilevanti e i risultati stage 3 ancora immutati:

```powershell
python -m graphsage.supervised_train --rolling-stage final --device cuda --epochs 20 --patience 5 --validation-max-positives 10000 --output-dir ".\reports\rolling_retrain"
```

Il refit usa il `best_epoch` validato allo stage 3, non le `--epochs` massime; puo' essere opportuno ripetere una analoga sequenza con `--model-type features_only` in un secondo momento.

## Output

```
reports/rolling_retrain/
  graphsage/
    rolling_summary.csv
    stage_01_2023/
      graphsage_mean_temporal.pt
      metrics.json
      history.csv
      run_manifest.json
    stage_02_2024/
      ...
    stage_03_Jan-Jul_25/
      ...
    stage_04_final_refit/     # SOLO QUANDO ESEGUITO ESPLICITAMENTE
      ...
```

Sono contenuti: split esatti, metriche selezionate sulla validation, feature scaler per stage, seed, hash dei pesi iniziali, SHA-256 dei **soli** input temporalmente ammessi e SHA-256 degli output. Gli stage non sovrascrivono quelli gia' esistenti senza esplicita richiesta `--overwrite`; si raccomanda un nuovo `--output-dir` invece di sovrascrivere.

## Differenza rispetto al paper originale

Questa e' una **estensione applicativa** del metodo GraphSAGE, non la riproduzione esatta degli esperimenti NIPS 2017. L'aggregatore e' mean con ingresso/uscita distinti e usa tutti i vicini storici attraverso matrici sparse, non il neighbor sampling stocastico originale. Il decoder e' un MLP per archi diretti. La repository TF1 rimane intatta in `graphsage_legacy/`; i Dockerfile storici non sono modificati.

## Limiti da dichiarare nel report

1. Previsione *conditional cold-start*: sono disponibili i testi nello snapshot di arrivo, non i collegamenti nuovi.
2. Gli archi sono osservati per la prima volta nello snapshot, non necessariamente creati in esso.
3. La validation campionata ha prevalenza artificiale 1:1: richiede ranking completo per confronti di deployment.
4. Le quattro proprieta' topologiche delle reti generate (grado medio, cammini minimi, modularita', clustering) sono una fase **separata**, gia' sviluppata per la validation, da ripetere per il modello rolling/finale dopo il congelamento del protocollo.
5. I checkpoint e i report dei modelli condivisi preesistenti non vengono rinominati: non vanno chiamati retroattivamente “rolling retraining”.
