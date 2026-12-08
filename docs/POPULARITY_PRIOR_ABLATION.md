# Step 10 — GraphSAGE + grado entrante storico del destinatario

**Stato:** variante sperimentale, NON ancora valutata sul dataset completo. **Soltanto validation**, mai transizione `Jan-Jul_25__to__Jul_25`.

## Motivazione

Sulla validation `2024__to__Jan-Jul_25`, la MAP `new->old` era circa 0,02392 per GraphSAGE, contro 0,04487 per il ranking per popolarità storica. L'obiettivo è studiare se un decoder GraphSAGE che conosca esplicitamente la popolarità storica del destinatario sfrutti meglio questa informazione. **Non è garantito un miglioramento**; occorre misurare anche le altre categorie.

## Definizione e prevenzione leakage

Per ogni transizione t→t+1, per ogni nodo destinatario `v`, si calcola una sola volta:

```
p_t(v) = log(1 + numero di archi storici u -> v nel solo inference-G.json)
score_t(u,v) = MLP([z_u, z_v, |z_u-z_v|, z_u*z_v, p_t(v)])
```

Il grafo `inference-G.json` contiene soltanto la rete storica allo snapshot t: i nuovi utenti sono isolati. **Non** si consulta `positive_edges.edg` per costruire `p_t`. I positivi di arrivo sono utilizzati solo per supervisionare e valutare le predizioni. Il vettore viene rigenerato in modo indipendente per ogni transizione, **non** cumulando informazioni da transizioni successive. Il modulo nega esplicitamente archi storici che tocchino un nodo marcato nuovo.

Non sono introdotti ID embeddings o lookup di popolarità futura. I nuovi destinatari hanno `p_t(v)=0`. Il decoder impara il peso della feature; non somma un bonus predefinito. Il primo layer del decoder della variante ha **513 input** con embedding dim 128, contro 512 nel modello precedente. La nuova variante ha 128 parametri di peso aggiuntivi nel primo layer; il confronto non è a parametri esattamente abbinati.

## File sostituiti

- `graphsage/prediction.py`: decoder con feature opzionale, default `False` retrocompatibile.
- `graphsage/models.py`: opzione del predictor + `historical_target_popularity` con controlli di isolamento dei nuovi utenti.
- `graphsage/supervised_train.py`: tipo `graphsage_popularity` nel **protocollo rolling**, contesto distinto per transizione, checkpoint e report separati. Training legacy continua ad accettare gli stessi tipi originali; per la variante si usa solo `--rolling-stage`.
- `graphsage/metrics.py`: carica entrambi i formati di checkpoint, supporta la variante nel ranking e nella diagnostica, ed è in grado di **riusare senza ricalcolarli** i risultati verificati dei due modelli originari.

Non modificati `aggregators.py`, `minibatch.py`, `utils.py`, encoder BERT, preprocessing, grafi, checkpoint e cartelle legacy. Il warning Torch sui controlli di invarianza sparse, già presente nel progetto, rimane invariato.

## Installazione PowerShell

Dalla root del progetto, **dopo backup dei quattro file attuali**:

```powershell
$backup = '.\reports\code_backup_before_popularity'
New-Item -ItemType Directory -Force -Path $backup | Out-Null
Copy-Item '.\graphsage\prediction.py','.\graphsage\models.py','.\graphsage\supervised_train.py','.\graphsage\metrics.py' -Destination $backup
Expand-Archive -Path '.\graphsage_popularity_step10.zip' -DestinationPath '.' -Force
```

**Se hai modificato i file con l'agente locale dopo aver creato lo ZIP di partenza, controlla il diff prima dell'estrazione:** questa patch è basata sulla copia fornita in `graphsage_current_modules.zip` e non preserva modifiche successive.

## Test senza training completo

```powershell
python -m graphsage.models --self-test
python -m graphsage.metrics --self-test
python -m graphsage.supervised_train --self-test
python -m graphsage.supervised_train --rolling-dry-run --model-type graphsage_popularity
python -m graphsage.supervised_train --rolling-smoke-test --model-type graphsage_popularity --device cuda
```

I self-test includono il controllo che cambiare **solo** le label future non alteri la popolarità, che un arco con nuovo utente nel grafo storico sia rifiutato, che i gradienti arrivino al decoder e che il vecchio modello mantenga la stessa shape del decoder.

## Training di ablazione sulla validation: Stage 3 soltanto

Per confrontare sulla stessa transizione di validation i due GraphSAGE, **non** rifare il refit finale e **non** sovrascrivere i risultati precedenti. Si addestra la variante da zero sulle prime 3 transizioni e si valida sulla quarta:

```powershell
python -m graphsage.supervised_train --rolling-stage 3 --model-type graphsage_popularity --device cuda --epochs 20 --patience 5 --validation-max-positives 10000 --output-dir '.\reports\rolling_popularity'
```

Checkpoint atteso:

`reports/rolling_popularity/graphsage_popularity/stage_03_Jan-Jul_25/graphsage_popularity_temporal.pt`

Il campionamento di validation usa il medesimo seed, le medesime transizioni, lo stesso rapporto di negativi e lo stesso limite di 10.000 positivi dello Stage 3 precedente. Le metriche `roc_auc_sampled`, `average_precision_sampled` e `f1_sampled` sono **su negativi bilanciati**, NON ranking completo.

## Ranking iniziale a 240 sorgenti

Questo comando valuta tutti e tre i modelli su ogni destinazione ammissibile delle **stesse** 240 sorgenti (la coorte non è proporzionale alla popolazione). Non utilizza il checkpoint di refit finale; usa soltanto il modello di Stage 3 della variante.

```powershell
python -m graphsage.metrics --rank-validation --device cuda --max-sources 240 --top-links 30 --popularity-checkpoint '.\reports\rolling_popularity\graphsage_popularity\stage_03_Jan-Jul_25\graphsage_popularity_temporal.pt' --output-dir '.\reports\ranking_popularity_demo'
```

Output `comparison.csv`, `experiment.json` e cartelle per `graphsage`, `features_only`, `graphsage_popularity`, ciascuna con `summary.json`, `per_source.csv`, `top_predictions.csv` e grafici.

## Ranking completo: riuso verificato delle due baseline già valutate

**Solo dopo aver controllato lo Stage 3**. Richiede il precedente `reports/ranking_validation_full/experiment.json` e che dati, checkpoint base, seed, sorgenti, `ks`, budget e split coincidano. Il codice verifica hash di input e checkpoint e rifiuta discrepanze. **Ricalcola soltanto le 144.851.626 coppie della variante**, non le altre due reti.

```powershell
python -m graphsage.metrics --rank-validation --device cuda --max-sources 0 --top-links 100000 --popularity-checkpoint '.\reports\rolling_popularity\graphsage_popularity\stage_03_Jan-Jul_25\graphsage_popularity_temporal.pt' --reference-ranking-report '.\reports\ranking_validation_full\experiment.json' --output-dir '.\reports\ranking_popularity_full'
```

Nel nuovo `experiment.json` la sezione `reference_ranking` indica esplicitamente il riuso e l'hash del report precedente. I CSV delle predizioni dei modelli originali **rimangono** nella vecchia cartella `ranking_validation_full`; nella nuova cartella viene scritto il ranking completo **soltanto** della variante. Non combinare i `top_predictions.csv` di cartelle con budget o selezione sorgenti differenti.

Con `--reference-ranking-report` **non** usare `--network-properties`: gli output topologici originali sono già salvati e non devono essere presentati come se fossero appena ricalcolati. Se, in seguito, la variante migliora e serve il nuovo confronto topologico, si può eseguire un ranking a tre modelli con `--network-properties` oppure sviluppare un confronto topologico che utilizza gli archi dei ranking verificati.

## Diagnostica per categoria

Dopo il training Stage 3 (o dopo il ranking demo) è possibile misurare le tre categorie, aggiungendo anche il modello nuovo:

```powershell
python -m graphsage.metrics --diagnose-validation --device cuda --max-sources 240 --score-samples 5000 --popularity-checkpoint '.\reports\rolling_popularity\graphsage_popularity\stage_03_Jan-Jul_25\graphsage_popularity_temporal.pt' --output-dir '.\reports\diagnostic_popularity_demo'
```

Per l'intera popolazione usare `--max-sources 0` e una cartella di output diversa (più costoso). Confrontare MAP `old->new`, `new->old`, `new->new`, MAP full, P@10/50/100, recall, hit Top-L e composizione delle prime predizioni. Il campione uniforme per quantili logit **non** rappresenta la coda Top-100.000.

## Criterio di decisione

Considerare un eventuale miglioramento *solo* se la variante offre un vantaggio rilevante nella MAP candidate-complete e nei risultati per categoria senza peggiorare sistematicamente `old->new` e `new->new`. La validation è già stata analizzata molte volte: l'ablazione è una scelta di sviluppo, **non** una conferma indipendente. Non eseguire `--rolling-stage final` per questa variante finché non è stata selezionata sulla validation. Il test `Jan-Jul_25__to__Jul_25` rimane riservato.

### Controlli locali eseguiti durante la preparazione

- I tre self-test passano senza dati reali.
- Il vecchio checkpoint GraphSAGE carica ancora con il decoder da 512 input.
- Un checkpoint della variante addestrato su un piccolo grafo di prova viene ricaricato con decoder da 513 input.
- Stage 3, smoke-test, ranking 3 modelli, ranking con riuso verificato, rifiuto di budget non compatibile, diagnostica per categoria e topologia con piccolo grafo sono stati esercitati **su fixture artificiali create solo per testare il codice**. Non sono stati utilizzati i dataset sintetici del progetto né il test finale; **non** è stato svolto un training della variante sui tuoi dati reali.
