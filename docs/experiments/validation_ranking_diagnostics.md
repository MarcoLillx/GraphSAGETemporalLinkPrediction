# Diagnostica della link prediction temporale — validation completa

**Stato:** analisi retrospettiva della transizione `2024__to__Jan-Jul_25`, esclusivamente sui file forniti. Nessun accesso alle label del test finale. Nessuna modifica ai dati, ai modelli o al codice del progetto.

## 1. Consistenza dei risultati

- Sorgenti confrontate: **23.512**; allineamento degli indici, degli ID, delle coorti, dei candidati e delle etichette verificato.
- Sorgenti con almeno un link positivo: **14.377**; sorgenti senza positivi: **9.135**.
- Coppie candidate: **144.851.626**; positivi: **361.531**.
- Tutte le **18 metriche** aggregate ricostruibili da ciascun file per sorgente coincidono con `experiment.json` entro tolleranza 1e-12; **36 controlli numerici** superati in totale.
- Le sorgenti senza positivi sono correttamente escluse dalla MAP per sorgente, ma concorrono a Precision@K macro.

## 2. Quanto superiamo il caso

Per ogni sorgente con `m` veri positivi su `N` destinatari ammissibili, il valore atteso esatto di AP sotto una permutazione casuale uniforme è:

`E[AP] = H_N / N + (m - 1) * (N - H_N) / (N * (N - 1))`, dove `H_N = sum(1/k, k=1..N)`.

| Ranking | MAP per sorgente | Rapporto rispetto al caso |
|---|---:|---:|
| Caso (valore atteso condizionale ai positivi) | 0.005689 | 1,00× |
| GraphSAGE + MLP | 0.011778 | 2,07× |
| DistilBERT + MLP | 0.011162 | 1,96× |

Precision globale tra i primi 100.000 collegamenti: GraphSAGE **2,126%**, baseline **2,129%**; prevalenza sull’intero spazio **0,250%**.

## 3. Confronto appaiato sulle sorgenti

| Coorte sorgente | Sorgenti totali | Con positivi | GraphSAGE MAP | Baseline MAP | Differenza | IC bootstrap 95% della differenza |
|---|---:|---:|---:|---:|---:|---:|
| Sorgente storica | 20198 | 11515 | 0.010219 | 0.010383 | -0.000164 | [-0.000711, +0.000382] |
| Sorgente nuova | 3314 | 2862 | 0.018050 | 0.014296 | +0.003753 | [+0.003136, +0.004348] |
| **Totale** | **23512** | **14377** | **0.011778** | **0.011162** | **+0.000616** | **[+0.000160, +0.001073]** |

Intervalli ottenuti con **10.000 replicazioni bootstrap appaiate delle sorgenti** per il totale (5.000 per coorte), seed 42. Sono descrittivi/esplorativi: le sorgenti condividono il medesimo grafo e non costituiscono necessariamente unità indipendenti.

**Interpretazione:** il vantaggio medio di GraphSAGE è concentrato nelle sorgenti nuove; sulle sorgenti storiche la differenza non emerge con chiarezza. La baseline è ancora in crescita all’epoca 40, quindi non possiamo affermare che le architetture abbiano raggiunto lo stesso grado di convergenza.

## 4. Problemi prioritari da documentare e verificare

1. **Categorie non bilanciate nel ranking globale.** Tra i 100.000 archi top di GraphSAGE non compare alcun `new->new`, sebbene nella ground truth di validation ci siano **53.116** positivi di questa categoria. La baseline ne seleziona 8.896, con 179 positivi osservati. Questo richiede analisi per categoria e delle scale degli score, non è una prova automatica di un bug.
2. **Cold start.** I nuovi utenti sono tutti isolati nell’adiacenza usata dall’encoder; quindi GraphSAGE non può aggregare collegamenti dei nuovi utenti. Per essi l’encoder usa solo le feature testuali, mentre per gli utenti storici usa anche i vicini. Questo limita intrinsecamente il task `new->new`.
3. **Protocollo di negative sampling.** Nel training sono campionati tanti negativi quanti positivi in ogni categoria. La distribuzione effettiva dei candidati è molto più sbilanciata; AUC/AP/F1 campionate non rappresentano precision/recall nello spazio candidato completo. La sigmoid non è una probabilità calibrata del collegamento reale.
4. **Semantica temporale.** L’arco viene assegnato alla prima presenza osservabile dei suoi estremi nei dataset, senza timestamp del follow. Questo non prova che l’arco sia stato creato nel periodo. Le feature testuali appartengono allo snapshot di arrivo; l’esperimento è “post osservati, link non ancora rivelati”, non previsione effettuata prima dell’ingresso degli utenti.
5. **Scelta del training.** Il trainer attuale allena un unico modello condiviso sulle tre transizioni storiche, con selezione su validation. Se la specifica del progetto richiede riaddestramento da zero per ogni snapshot, tale protocollo è ancora da implementare e confrontare.
6. **Statistica delle reti.** I grafi predetti contengono 100.000 archi aggiunti contro 361.531 archi del grafo reale. Modularità e clustering non vanno presentati come ricostruzione perfettamente comparabile a densità uguale. Shortest path è stimato con 32 BFS sulla proiezione non orientata della componente maggiore.

## 5. Esempi verificabili di link prediction

Gli ID originali sono recuperati per join `source_index -> source_id` dai file per-sorgente; gli score sono sigmoid **non calibrate**.

| Modello | Rank | Sorgente originale | Destinatario originale | Categoria | Score | Osservato? |
|---|---:|---:|---:|---|---:|---|
| graphsage | 1 | `2016993` | `1661320` | `new->old` | 0.926903 | No |
| graphsage | 2 | `2016993` | `155731` | `new->old` | 0.926783 | No |
| graphsage | 9 | `2016993` | `3659701` | `new->old` | 0.926263 | Sì |
| graphsage | 56 | `2016993` | `3326194` | `new->old` | 0.925683 | Sì |
| features_only | 1 | `935514` | `2093273` | `old->new` | 0.995628 | No |
| features_only | 2 | `386157` | `2093273` | `old->new` | 0.995387 | No |
| features_only | 47 | `150961` | `1909355` | `old->new` | 0.992965 | Sì |
| features_only | 140 | `1909355` | `431905` | `new->old` | 0.992140 | Sì |

Gli esempi sono selezionati dal file di esempi fornito e non costituiscono un campionamento rappresentativo. Il fatto che uno score 0,926 sia osservato o meno non ne fa una probabilità del 92,6%.

## 6. Verifica del codice disponibile

- Ho esaminato la versione di `graphsage/metrics.py` e `graphsage/utils.py` contenuta nel pacchetto ranking e gli altri moduli PyTorch dei pacchetti forniti. I relativi hash SHA-256 coincidono con quelli riportati in `experiment.json` per i moduli elencati.
- La funzione di ranking considera tutte le destinazioni ammissibili per ciascuna sorgente; elimina i self-loop, esclude coppie `old->old` e usa le label soltanto per misurare gli esiti, non per scegliere le destinazioni o produrre gli score.
- Le AP per sorgente, le metriche @K e le aggregazioni nel manifest risultano numericamente coerenti con i CSV forniti.
- Non è stato possibile rieseguire l’intera pipeline sui sei dataset locali presenti nel PC dell’utente. Il presente audit non costituisce una certificazione dell’assenza di tutti i possibili bug.

## 7. Prossimi controlli consigliati, prima del test finale

1. **Audit per categoria:** metriche sui candidati `old->new`, `new->old`, `new->new` e percentili degli score per categoria; valutare la categoria `new->new` senza forzare l’esito desiderato.
2. **Baseline di popolarità e casuale**, valutate sulle stesse coppie candidate, per distinguere il contributo del GNN dalle scorciatoie di grado.
3. **Analisi di sensibilità:** quota di nuovi archi per categoria predetta, distribuzione del grado dei nodi bersaglio, precision-recall ai budget Top-K, seed e intervalli bootstrap.
4. **Migliorare la documentazione temporale:** descrivere esplicitamente le assunzioni sugli archi senza timestamp e la disponibilità dei post dello snapshot di arrivo.
5. **Bloccare protocollo e iperparametri sulla validation**, quindi usare il test finale una sola volta.

## 8. File di origine e impronte SHA-256

- `experiment.json`: `6c000db0f3b40d324f3e63431b3484a7cd8d526d5d2c8787d0c76c1f400ea510`
- `per_source_graphsage.csv`: `a24d3d6169321c2ee07e118adb5e956f63d83c4181874c35591b3d23127a02cf`
- `per_source_featureonly.csv`: `87ee06909d124ca1ae7ac4ac01318203ccfc868a80da092e9ee16156f41626f2`
- `examples_graphsage.csv`: `3ef072527de7c4bc6be8a9467009f5ba14e1e27b24c693da0c88fe550882a6e0`
- `examples_features_only.csv`: `84357cd7d20fd14356b86a1276d5fef37752d6b0c86e115e0dae04570763aa41`

Analisi effettuata sui file caricati; non modificati.
