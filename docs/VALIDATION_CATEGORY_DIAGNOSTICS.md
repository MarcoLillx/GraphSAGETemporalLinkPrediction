# GraphSAGE Temporal Link Prediction — diagnostica per categoria sulla validation

**Versione:** step 8 · 5 dicembre 2026  
**Ambito:** unicamente `2024__to__Jan-Jul_25`, con checkpoint già addestrati.  
**Non vengono letti dati o label `Jan-Jul_25__to__Jul_25` e non si effettua training.**

## Motivazione

Il ranking completo ha valutato 144.851.626 coppie e ha prodotto:

| Modello | MAP per sorgente, destinazioni complete | Link veri nelle Top-100.000 globali |
|---|---:|---:|
| GraphSAGE mean + MLP | 0,011778 | 2.126 |
| DistilBERT + MLP | 0,011162 | 2.129 |

Nelle Top-100.000 globali di GraphSAGE non compare nessun arco `new->new`, pur avendone 53.116 nella ground truth. La differenza tra **ranking all'interno di una categoria** e **comparabilità dei punteggi fra categorie** richiede analisi distinta.

| Categoria diretta | Coppie ammissibili | Positivi osservati | Prevalenza |
|---|---:|---:|---:|
| `old->new` | 66.936.172 | 149.095 | 0,22274% |
| `new->old` | 66.936.172 | 159.320 | 0,23802% |
| `new->new` | 10.979.282 | 53.116 | 0,48378% |

La MAP complessiva non va confusa con la MAP delle tre categorie: cambiano il numero dei destinatari e i denominatori della media.

## File sostituiti

Solo `graphsage/metrics.py` viene sostituito. `docs/VALIDATION_CATEGORY_DIAGNOSTICS.md` è documentazione, non codice. Nessun altro `.py` aggiunto. I modelli, gli output precedenti, i Dockerfile e `graphsage_legacy` rimangono invariati.

## Esecuzione

PowerShell dalla root del progetto, `.venv` attivo:

```powershell
Expand-Archive -Path ".\graphsage_category_diagnostics_step8.zip" -DestinationPath "." -Force
python -m graphsage.metrics --self-test
python -m graphsage.supervised_train --self-test
```

### 1. Diagnostica rapida, prima di tutto

```powershell
python -m graphsage.metrics --diagnose-validation --device cuda --max-sources 240 --score-samples 5000 --ranking-report ".\reports\ranking_validation_full\experiment.json" --output-dir ".\reports\validation_category_demo"
```

La coorte di **240 sorgenti** è riproducibile con seed 42, selezionata **senza leggere le label**, e stratificata circa 50:50 tra utenti storici e nuovi; **non è proporzionale alla popolazione totale**. Per ciascuna sorgente selezionata si considerano **tutti i destinatari ammissibili per categoria**, non negativi campionati. L'analisi dei logit sceglie separatamente **5.000 coppie uniformi per categoria** fra tutta la validation, indipendentemente da questa coorte.

Il parametro `--ranking-report` opzionale legge il precedente `experiment.json` e le Top-100.000 già esportate; verifica gli SHA-256 di **checkpoint e dati**, le categorie, i rank e le label, e genera una tabella della concentrazione delle prime predizioni. Non ricalcola il precedente ranking globale. Se uno degli hash differisce, l'audit si arresta: occorre accertare quale file sia cambiato, non forzare la compatibilità.

### 2. Diagnostica completa (solo dopo i controlli rapidi)

```powershell
python -m graphsage.metrics --diagnose-validation --device cuda --max-sources 0 --score-samples 10000 --ranking-report ".\reports\ranking_validation_full\experiment.json" --output-dir ".\reports\validation_category_full"
```

`--max-sources 0` include tutte le 23.512 sorgenti: la MAP per categoria è allora completa rispetto alle sorgenti con positivi in quella categoria. Per non spendere calcoli inutili, le sorgenti **senza positivi in una specifica categoria** hanno AP non definita e hit/P@K pari a zero: il modello non deve essere invocato per stabilirlo. Questo non cambia le metriche esatte. Il calcolo può essere impegnativo; nessuna matrice di tutte le coppie viene tenuta in memoria.

## Definizioni sperimentali

Per ogni sorgente `u` e categoria `c`:

- **Candidati:** solo destinazioni `v` con `(u,v)` nella categoria, `u ≠ v`; non si includono archi `old->old`.
- **AP per sorgente e categoria:** AP del ranking completo delle destinazioni appartenenti alla categoria, se esiste almeno un positivo.
- **MAP per categoria:** media delle AP sulle **sorgenti con almeno un positivo in quella categoria**; viene riportato il numero di sorgenti incluse.
- **P@K macro:** media su **tutte le sorgenti eleggibili** per la categoria, comprese quelle senza positivi (con 0 hit).
- **Recall@K macro:** media sulle sorgenti con almeno un positivo nella categoria.
- **Caso:** ranking casuale con seed fissato; in aggiunta si riporta l'aspettativa analitica della AP per ciascuna sorgente (`expected_random_map`).
- **Popolarità bersaglio:** ranking per **grado entrante sul solo grafo storico**; gli utenti nuovi non hanno vicini osservati, quindi hanno grado storico zero. I pari merito vengono risolti casualmente con seed indipendente dalle label, **non in base all'ID**. Questa baseline è sensata soprattutto per `new->old`, ma è volutamente priva di informazione nei confronti di target nuovi.
- **Score sample:** coppie uniformi senza reinserimento in ciascuna delle tre categorie, indipendenti dalle label; i quantili sono calcolati sui **logit non calibrati**, non sulle probabilità reali. Con 5.000 campioni, il numero di positivi per categoria è limitato: sono diagnostiche descrittive, non metriche finali di classificazione.
- **Top-L già calcolata:** l'audit riusa le predizioni salvate per verificare percentuali delle categorie, percentuale di link corretti, numero di sorgenti/target distinti, quota dovuta alle prime dieci sorgenti e indice HHI delle sorgenti. Non si introduce alcun leakage.

**Protocollo temporale:** feature testuali dello snapshot di arrivo disponibili; archi dello snapshot di arrivo nascosti all'encoder. Arco “nuovo” significa osservato per la prima volta nello snapshot, non necessariamente creato allora. **Un link non osservato** non è un rapporto impossibile per sempre.

## Output

| File | Uso nel report |
|---|---|
| `category_metrics.csv` | AP/MAP, P@K, Recall@K e aspettativa casuale, per categoria e modello |
| `per_source_category_{modello}.csv` | AP per sorgente, utile per analisi successive e bootstrap |
| `score_distributions.csv` | Quantili di logit non calibrati per categoria |
| `score_sample_examples.csv` | Piccolo campione di link con score, label e ID originali, **non** Top-L globale |
| `previous_global_top_mix.csv` | Audit delle precedenti Top-100.000, se `--ranking-report` specificato |
| `category_map_comparison.png` | Figura di confronto dei quattro ranking |
| `score_by_category.png` | Mediana e intervallo interquartile del logit per categoria |
| `diagnostic_manifest.json` | Seed, split, campioni, conteggi, SHA-256 input, checkpoint e codice, assunzioni |

I CSV hanno intestazioni e decimali non arrotondati; nei grafici sono riportate le definizioni delle metriche. Per il report pubblico è preferibile pseudonimizzare gli ID degli utenti negli esempi, se necessario.

## Criterio di verifica e di interpretazione

1. Controllare che la **validation demo** produca file validi; nessun file del test finale deve essere aperto.
2. Verificare che gli hash del ranking precedente coincidano con quelli attuali (se indicato `--ranking-report`).
3. Confrontare MAP categoria / aspettativa casuale / popolarità per categorie distinte: una MAP modesta può essere significativa in un ranking estremamente sbilanciato.
4. Confrontare i quantili dei logit: differenze di distribuzione possono spiegare la mancata presenza di link `new->new` nella Top-L globale, senza implicare necessariamente un errore software.
5. Evitare di selezionare nuovi iperparametri in risposta al test finale. Ogni decisione ulteriore va motivata e presa **sulla validation**, documentandola prima di usare il test finale una sola volta.
6. Le quattro proprietà richieste dal docente — **grado medio, cammino minimo medio, modularità, clustering medio** — sono state già calcolate nel ranking completo; questo audit le integra, **non le sostituisce**.

## Compatibilità

È stata verificata la modalità `--self-test` del modulo `metrics.py` (metriche binarie, ranking e nuovi controlli), il `--self-test` di `supervised_train.py` e una prova end-to-end con grafi e checkpoint ridotti. Le prestazioni sui sei snapshot reali rimangono da eseguire sul PC con la GPU RTX 5060. Il modello non viene riaddestrato né vengono sovrascritti i checkpoint.
