# Temporal GraphSAGE — Ranking, esempi reali e proprietà dei grafi

## Scopo e stato dell'esperimento

Estensione **solo di valutazione**, senza modificare i checkpoint esistenti o
riaddestrare i modelli. Rimangono invariati il README e i Dockerfile originali
(TensorFlow 1.x), conservati in `graphsage_legacy/`. I due file Python aggiornati
sono `graphsage/metrics.py` e `graphsage/utils.py` (quest'ultimo sostituisce le
utility legacy incompatibili con NetworkX moderno). NON vengono utilizzati i
file sintetici del progetto.

La relazione deve distinguere tre fonti:

1. **Paper**: Hamilton, Ying, Leskovec (2017), *Inductive Representation Learning
   on Large Graphs*: apprendimento induttivo per aggregazione di vicini.
2. **Adattamenti**: media distinta in/out, encoder su feature DistilBERT,
   decoder MLP ordinato; nodi nuovi senza archi disponibili nell'inferenza.
3. **Protocollo**: archi senza timestamp reali, prima osservazione negli snapshot;
   feature testuali dello snapshot di arrivo disponibili anche per i nuovi utenti.

### Prerequisiti

PyTorch/Pandas/NumPy già presenti nella `.venv`; per i grafici e le proprietà
servono inoltre le versioni moderne di NetworkX e Matplotlib. Se mancano:

```powershell
python -m pip install "networkx>=3.2" "matplotlib>=3.8"
```

Il **test finale** `Jan-Jul_25__to__Jul_25` non viene letto da questo modulo.
La sola ground truth accessibile è `2024__to__Jan-Jul_25/positive_edges.edg`.
La codifica dei nodi usa `inference-feats.npy` e solo `inference-G.json` con
archi storici. Né la baseline né GraphSAGE vengono riaddestrati.

## Procedura consigliata (graduale)

Dalla radice del progetto:

1. Test dei moduli senza dati reali:

```powershell
python -m graphsage.metrics --self-test
python -m graphsage.utils
```

2. **Dimostrazione** con 240 sorgenti campionate deterministicamente, metà
   vecchie e metà nuove, **senza usare le etichette per selezionarle**:

```powershell
python -m graphsage.metrics --rank-validation --device cuda --max-sources 240 --top-links 30 --output-dir ".\reports\ranking_validation_demo"
```

I candidati per **ciascuna sorgente selezionata sono completi** (tutte le
possibili destinazioni ammissibili), ma il campione di 240 sorgenti non è
rappresentativo della frequenza reale vecchi/nuovi perché è stratificato 50/50.
Le metriche risultanti si riferiscono a questa **coorte**, non all'intera rete.

3. **Ranking completo** (eseguire dopo l'esame della demo):

```powershell
python -m graphsage.metrics --rank-validation --device cuda --max-sources 0 --top-links 100000 --network-properties --path-sources 32 --output-dir ".\reports\ranking_validation_full"
```

Questo calcola lo score delle **144.851.626 coppie candidate** della validation
(come definite dai dati), a chunk di 8192 coppie, **senza creare una matrice
N×N**. L'operazione completa richiede più lavoro di inferenza e calcoli CPU
per modularità/clustering/cammini. Evitare di avviare subito il comando completo
se la demo non è stata verificata. La VRAM resta limitata ai chunk del decoder,
ma la CPU e il disco devono poter leggere i bundle.

Il budget `--top-links 100000` è una **scelta sperimentale esplicita**: NON deriva
dal numero di positivi della validation e non è una stima calibrata del numero
reale di archi futuri. Va congelato prima del test finale. Per altri budget,
creare una directory distinta e documentare il motivo.

## Definizione rigorosa dei candidati e metriche

Sia `V_old` l'insieme dei nodi storici e `V_new` quello dei nuovi nodi nello
snapshot di arrivo. Si considerano solo coppie ordinate `(u,v)` con `u != v` e
almeno un estremo in `V_new`:

- `old→new`
- `new→old`
- `new→new`

Sono escluse tutte le coppie `old→old`; nessun positivo dei dati ha tale forma.
Il ground truth è il file `positive_edges.edg`, mai inserito nel grafo
usato dall'encoder. Le coppie non osservate sono negativi **rispetto allo
snapshot**, non falsificazioni di possibili connessioni future.

Per ciascuna sorgente valutata, il modello assegna uno score a **tutti** i suoi
destinatari eleggibili. L'ordinamento usa i **logit grezzi** decrescenti (in
caso di parità, ID numerico interno della destinazione crescente), riducendo
problemi di saturazione/arrotodamento della sigmoid. La sigmoid in CSV è un
punteggio compreso tra 0 e 1, **non una probabilità calibrata sulla prevalenza
reale**.

- **AP full per source**: media delle precisioni alle posizioni occupate dai
  positivi della sorgente, su tutte le destinazioni ammissibili.
- **MAP full**: media delle AP full delle **sole sorgenti con almeno un
  positivo osservato**; salvare il conteggio delle sorgenti coperte.
- **AP@K**: `sum(P@rank * relevant_at_rank)/min(K, #positive_source)`.
- **MAP@K**: media delle AP@K sulle sorgenti positive.
- **Precision@K macro**: media sulle **tutte** le sorgenti scelte (incluse quelle
  senza positivi); `K` viene ridotto solo se i candidati sono meno di `K`.
- **Recall@K macro**: media delle recall solo sulle sorgenti con positivi.
- **Top-L globale**: migliori L coppie tra tutte le sorgenti valutate, dopo
  ranking completo dei loro destinatari; precision e recall con denominatore
  corrispondente alla coorte. Con `--max-sources 0` è top-L globale reale.

**Non vengono ancora calcolate ROC-AUC globale e AP globale sull'intera
popolazione di 144,9 milioni di coppie.** Le metriche `roc_auc_sampled` e
`average_precision_sampled` del training erano riferite ai campioni 1:1 e non
vanno confrontate numericamente con MAP per sorgente.

## File generati (senza sovrascrivere il training)

```text
reports/ranking_validation_demo/
├── experiment.json                 # protocollo, hashes, seed, limiti
├── comparison.csv                  # confronto GraphSAGE/baseline
├── graphsage/
│   ├── summary.json
│   ├── per_source.csv               # AP, P@K e R@K per ogni sorgente
│   ├── top_predictions.csv          # coppie ORIENTATE top-score, ID e label
│   ├── prediction_network_preview.png
│   └── top_scores_preview.png
└── features_only/
    └── ... stessi 5 file ...
```

Solo con `--max-sources 0 --network-properties` si aggiungono:
`network_properties.csv` e `network_properties.json`.

Le colonne `source_id` e `target_id` dei CSV contengono gli **ID originali** del
dataset (nessuna conversione a float). Nel report pubblico è preferibile
pseudonimizzarli. Le figure mostrano alias `U01`, `U02`, ecc. creati localmente;
le etichette non vanno scambiate per identificativi originali.

### Interpretare le immagini

- **`top_scores_preview.png`**: i collegamenti con score più alto e il loro esito
  osservato nella validation; verde = osservato, rosso = non osservato.
- **`prediction_network_preview.png`**: un *sottografo illustrativo* dei
  collegamenti top-score (frecce); nodi arancioni = nuovi, blu = storici.
  **Non** rappresenta la rete completa, non include ogni arco storico e non
  costituisce evidenza di accuratezza fuori dalla validation.

Esempio puramente illustrativo, NON risultato calcolato sul dataset:

| Coppia | Score (non calibrato) | Osservato nel periodo |
|---|---:|---|
| U01 → U03 | 0,81 | Sì |
| U02 → U05 | 0,76 | No |

I veri esempi devono provenire **esclusivamente** da `top_predictions.csv`.

## Proprietà topologiche richieste dal professore

Per la validation completa, `utils.py` calcola per quattro grafi con stessi
nodi, inclusi isolati:

1. **Storico**: solo `G_t`.
2. **GraphSAGE predetto**: `G_t` + i top-L archi predetti da GraphSAGE.
3. **Baseline predetta**: `G_t` + i top-L archi predetti dalla baseline.
4. **Reale**: `G_t` + tutte le connessioni effettivamente osservate in `t+1`.

| Metrica | Convenzione |
|---|---|
| Average degree | Su DiGraph: grado entrante, uscente = E/N; grado totale = 2E/N |
| Average shortest path | **Stima** media delle distanze con BFS da 32 sorgenti uniformi nella componente connessa maggiore della proiezione non orientata; non media esatta sull'intero grafo disconnesso |
| Modularity | Louvain (NetworkX), resolution 1, seed 42, su proiezione non orientata |
| Average clustering | NetworkX su proiezione non orientata; nodi isolati inclusi |

Si riportano anche numero di archi, nodi isolati, dimensione della componente
maggiore e numero di comunità. La proiezione non orientata collassa i legami
reciproci in una sola coppia non orientata.

**Limiti:** confrontare `G_t+100000` con `G_{t+1}` contenente 361531 nuovi archi
non è un confronto a pari densità: parte delle differenze topologiche può essere
dovuta al **budget di archi**. Il budget fissato viene dichiarato e le metriche
non devono essere presentate come una ricostruzione perfetta del grafo reale.
La componente maggiore può cambiare tra i grafi: la media dei cammini non è una
misura identica di tutte le coppie; la stima è documentata nel CSV. Louvain può
avere variabilità algoritmica tra versioni: conservare versioni e seed.

## Trasparenza e riutilizzo

- Conservare `metrics.json`, `run_manifest.json` e checkpoint **già creati**
  per GraphSAGE e baseline. Il nuovo ranking non li modifica.
- `experiment.json` registra hash SHA-256 dei checkpoint, input della
  validation e moduli Python, versioni principali, seed e dimensione coorte.
- Il codice prova la prediction **senza archi di validazione nella matrice di
  adiacenza**, ma usa le label **dopo** lo scoring per calcolare le metriche.
- L'insieme di validation è già stato usato per scegliere i checkpoint; i
  risultati non equivalgono a una validazione indipendente del tuning.
- Le regole di ranking e il budget top-L andranno **congelati prima** di
  aprire il test finale. Non scegliere il budget guardando le label di test.
- `graphsage/metrics.py --self-test` e `graphsage/utils.py` includono test
  senza dati reali; lo script originale GraphSAGE/TF1 rimane in
  `graphsage_legacy/` per il confronto storico.
