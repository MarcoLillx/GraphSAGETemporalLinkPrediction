# Diagnostica completa della validation: categorie, popolarità e punteggi

**Progetto:** GraphSAGETemporalLinkPrediction  
**Periodo di validazione:** `2024__to__Jan-Jul_25`  
**Ambito:** tutte le 23.512 sorgenti e 144.851.626 coppie dirette ammissibili.  
**Origine dei risultati:** `category_metrics.csv`, `score_distributions.csv` condivisi dall'autore; si tratta di metriche **osservate**, non simulate.  
**Status:** diagnostica su validation; **test finale `Jan-Jul_25__to__Jul_25` non utilizzato**.

## 1. Definizioni

Gli archi sono orientati `follower → followed`. Le coppie ammissibili escludono self-loop e richiedono almeno un utente appena comparso. Le tre categorie sono `old->new`, `new->old`, `new->new`; non vi sono nuove etichette `old->old` in questa ricostruzione temporale.

Per ogni sorgente e *categoria*, l'average precision (AP) viene calcolata ordinando **tutti** i destinatari ammissibili; MAP è la media delle AP delle sole sorgenti con almeno un link osservato **in quella categoria**. Sorgenti prive di positivi sono escluse dalla MAP, ma incluse nella macro Precision@K. Questa MAP non coincide con la MAP full-destinations non segmentata, perché cambiano i candidati e il denominatore della media.

## 2. Dimensioni del problema

| Categoria | Coppie eleggibili | Positivi osservati | Sorgenti con positivi | Prevalenza | MAP casuale attesa (condizionata) |
|---|---:|---:|---:|---:|---:|
| `old->new` | 66,936,172 | 149,095 | 11,515 | 0.223% | 0.006217 |
| `new->old` | 66,936,172 | 159,320 | 2,757 | 0.238% | 0.003330 |
| `new->new` | 10,979,282 | 53,116 | 2,379 | 0.484% | 0.009043 |

**Totale:** 144.851.626 coppie candidate, 361.531 collegamenti positivi, prevalenza globale circa 0,2496%. L'aspettativa casuale di AP è diversa dalla prevalenza globale, perché qui è mediata per sorgenti condizionate alla presenza di un positivo.

## 3. MAP osservata per categoria

| Categoria | GraphSAGE + MLP | DistilBERT + MLP | Casuale (seed 42) | Popolarità storica |
|---|---:|---:|---:|---:|
| `old->new` | 0.010219 | 0.010383 | 0.006025 | 0.006196 |
| `new->old` | 0.023921 | 0.018925 | 0.003310 | 0.044873 |
| `new->new` | 0.012631 | 0.013235 | 0.008858 | 0.008760 |

Figura: `validation_full_category_map.png` (dati delle 23.512 sorgenti, non della precedente demo da 240).

**Lettura:**

- `old->new`: GraphSAGE 0,010219, baseline testuale 0,010383. La baseline è lievemente superiore; entrambe superano il caso (~0,006217 atteso).
- `new->old`: GraphSAGE 0,023921 > baseline testuale 0,018925, ma **popolarità 0,044873** è nettamente superiore, circa **1,876×** GraphSAGE. Precision@100: popolarità 0,038078 contro GraphSAGE 0,017749.
- `new->new`: baseline testuale 0,013235 > GraphSAGE 0,012631; entrambe soltanto moderatamente sopra la casuale attesa 0,009043.

L'interpretazione scientifica importante non è che GraphSAGE sia sbagliato, ma che non ha ancora incorporato efficacemente un prior di **attrattività/popolarità dei destinatari storici**. La popolarità è definita con il solo *in-degree storico* (`target_popularity`); per destinatari nuovi il grado storico è zero e i pari merito sono risolti casualmente, senza etichette.

## 4. Distribuzioni degli score: attenzione alle code

I logit seguenti derivano da 20.000 coppie **uniformemente campionate per categoria**, senza selezione basata sulle etichette:

| Categoria | Mediana GraphSAGE | P99 GraphSAGE | Mediana baseline | P99 baseline |
|---|---:|---:|---:|---:|
| `old->new` | -1.0590 | 2.3217 | -1.7407 | 2.9575 |
| `new->old` | -1.1483 | 2.3037 | -1.7529 | 2.8845 |
| `new->new` | -0.6143 | 1.2523 | -1.3474 | 3.0095 |

La mediana di GraphSAGE su `new->new` è più alta, ma il **99° percentile (1,2523)** è nettamente inferiore rispetto a `old->new` (2,3217) e `new->old` (2,3037). Ciò spiega plausibilmente perché nessun arco `new->new` compaia nelle Top-100.000 globali di GraphSAGE, pur esistendone 53.116 nella ground truth. Non dimostra una causa esclusiva: il percentile è stimato su un campione di 20.000 e il budget globale riguarda un'estremità molto più rara (<0,1%).

**Non interpretare sigmoid(logit) come probabilità calibrata:** il training adotta negativi artificiali 1:1 e la prevalenza reale è molto più bassa.

## 5. Integrità e limiti del protocollo

- I manifest precedenti riportano che grafo storico, matrice feature e ground truth sono separati; test e self-test non hanno segnalato violazioni. Le implementazioni di ranking per categoria includono tutti i destinatari ammissibili per le sorgenti con positivi.
- Le categorie delle coppie risultano coerenti: `old->new` 66.936.172, `new->old` 66.936.172, `new->new` 10.979.282.
- **La precisione@K** è la media sulle *tutte* le sorgenti della categoria, anche senza positivi; MAP e recall sono mediate solo su sorgenti positive. Specificare sempre la convenzione.
- Il confronto su tre categorie è effettuato sulla validation usata anche per la scelta dei checkpoint. Ogni ulteriore selezione di iperparametri o modelli su questa validation comporta un rischio di adattamento alla validation; congelare le scelte prima del test finale.
- La relazione temporale indica *prima osservazione* di un collegamento nel grafo ricostruito, **non** il timestamp reale del follow. Le feature testuali dello snapshot di arrivo sono disponibili in inferenza mentre gli archi dello stesso snapshot sono nascosti.
- Il protocollo implementato finora addestra **un modello comune su tre transizioni storiche**, non un modello riaddestrato indipendentemente da zero per ogni snapshot. Verificare che questa scelta coincida con la richiesta accademica prima del risultato finale.
- I risultati non sono una certificazione completa del codice: servono anche controlli indipendenti delle trasformazioni temporali, delle feature e dei salvataggi dei checkpoint.

## 6. Decisione metodologica e prossimo esperimento

**Non aprire il test finale né effettuare tuning incontrollato.** Trattare il segnale di popolarità come una baseline forte e come ipotesi di miglioramento, non come prova di superiorità del modello attuale.

Intervento consigliato: un'**ablazione controllata con prior strutturale**, aggiungendo al decoder una feature `log1p(in-degree storico del destinatario)` calcolata soltanto sul grafo di contesto. Confrontare sulla medesima validation GraphSAGE + MLP, GraphSAGE + prior, baseline testuale, popolarità storica, conservando seed e campioni; registrare anche l'effetto sulle categorie `new->new`, in cui il prior dei nuovi destinatari non è disponibile. È importante definire *prima* i criteri di selezione e riportare i risultati anche se il miglioramento è nullo.

Una seconda priorità indipendente è il protocollo **incrementale da zero ad ogni snapshot**, che potrebbe essere un requisito esplicito del lavoro; non confondere questa variante con il training comune già svolto.

## 7. Figure e riutilizzo nel report

`validation_full_category_map.png` rappresenta i valori MAP per categoria sull'intera validation, sostituendo il grafico della demo stratificata di 240 utenti. Per le proprietà di rete (degree, shortest path, modularità, clustering) rimangono valide le tabelle generate nella precedente `reports/ranking_validation_full/`, dichiarando che le reti predette hanno 100.000 nuovi archi ciascuna contro 361.531 archi nel grafo reale.

**File sorgente:** `category_metrics.csv`, `score_distributions.csv`.  
**Versioni di modello:** checkpoint precedentemente verificati su validation; codice di ranking registrato nel manifest originale.  
**Data di compilazione:** 2026-12-05 (ambientale, non data degli eventi sociali).
