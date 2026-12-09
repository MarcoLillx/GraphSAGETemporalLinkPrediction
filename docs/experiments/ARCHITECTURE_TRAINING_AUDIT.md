# Verifica di architettura e training temporale

Data: 6 dicembre 2026. Ambito: codice attuale, tre transizioni di training e
validation `2024 -> Jan-Jul 25`. Nessun dato del test finale e nessun dataset
sintetico utilizzati. I piccoli grafi dei self-test servono soltanto come fixture
numeriche. Checkpoint, report precedenti, Dockerfile e codice legacy conservati.

## Esito e confini della verifica

L'encoder e il decoder implementano l'architettura dichiarata; i controlli
numerici eseguiti confermano aggregazione orientata, propagazione su due livelli,
gradienti e ottimizzazione a chunk. La conversione reale e' coerente con le
sorgenti fino alla validation. Le metriche campionate sono riproducibili dai
checkpoint, con differenze assolute entro `1e-8` sui valori confrontati.

Il trainer continua ad addestrare **un modello comune sulle tre transizioni**.
Il riaddestramento indipendente da zero a ogni snapshot **non e' implementato**.
Questa verifica non introduce quel protocollo e non riesegue il training completo.

## Architettura effettiva

| Componente | Implementazione verificata |
|---|---|
| Feature | 768 dimensioni DistilBERT; z-score con statistiche del solo training |
| Livello 1 | Linear su `[self, mean(in), mean(out)]`: 2304 -> 128; ReLU, L2 |
| Livello 2 | Linear sullo stesso schema: 384 -> 128; ReLU, L2 |
| Dropout | 0,1 prima di ogni aggregazione; stesso tensore mascherato per self e vicini |
| Adiacenze | Sparse, medie per riga; duplicati rimossi, self-loop rifiutati |
| Decoder | `[src, dst, abs(src-dst), src*dst]`, Linear 512 -> 128, ReLU, dropout, Linear -> 1 |
| Obiettivo | BCE sui logit; sigmoid utilizzata per score e metriche |
| Parametri GraphSAGE | Encoder 344.320, decoder 65.793, totale 410.113 |
| Baseline | Due livelli MLP self-only 768 -> 128 -> 128; stesso decoder; totale 180.737 |

Per `u -> v`, `incoming[v,u]` trasmette le feature del follower a `v`, mentre
`outgoing[u,v]` trasmette quelle del followed a `u`. I vicini entranti precedono
quelli uscenti nella concatenazione. Un nodo isolato riceve medie nulle in
entrambi i versi. Per i nuovi utenti entrambi i livelli dipendono quindi dal
solo testo, attraverso i blocchi self e i bias appresi.

Non ci sono embedding addestrabili per ID. La permutazione coerente delle righe,
degli archi e delle coppie conserva gli score. La concatenazione ordinata nel
decoder consente score diversi per i due versi; non impone che ogni coppia abbia
sempre valori diversi.

La struttura di aggregazione, concatenazione e normalizzazione segue
l'Algoritmo 1 del [paper GraphSAGE](https://arxiv.org/html/1706.02216v4#S3).
Le medie in/out distinte e il decoder MLP diretto sono adattamenti del progetto.
Si usano **tutti i vicini**, senza il campionamento stocastico descritto nel paper.
Il parametro `batch_size` divide le coppie del decoder, senza ridurre il grafo
elaborato dall'encoder.

## Training effettivo

In `graphsage/supervised_train.py`, modello e AdamW sono costruiti una volta
prima del ciclo delle epoche. Ogni epoca visita nell'ordine:

1. `2016-2021 -> 2022`;
2. `2022 -> 2023`;
3. `2023 -> 2024`.

Ogni transizione produce **un aggiornamento AdamW**, indipendentemente dal
numero di chunk. Le BCE sommate nei chunk sono divise per il numero totale di
coppie della transizione. Il gradiente degli embedding staccati viene accumulato
e poi propagato una volta nell'encoder; clipping globale a 1 prima dello step.
La loss registrata e' la media delle tre loss per transizione, senza pesatura
per il diverso numero di coppie. Il modello non viene reinizializzato tra
transizioni o epoche. Lo scaler usa 52.580 righe complessive di training,
includendo le osservazioni ripetute degli utenti nei diversi contesti.

I negativi sono rigenerati a ogni epoca con seed dipendente da epoca e
transizione, mentre il campione di validation rimane fisso. Il rapporto 1:1 e'
preservato per categoria. L'esclusione di tutti i positivi dello snapshot target
serve alla costruzione supervisionata degli esempi; le label non entrano
nell'encoder. Non si escludono link sulla base di snapshot successivi al target.

Il checkpoint e' selezionato per AUC campionata della validation; anche la soglia
F1 e' scelta sulla stessa validation. I suoi valori di precision, recall e F1
sono quindi diagnostici, senza indipendenza dal processo di selezione.

## Controlli eseguiti

| Controllo | Esito e portata |
|---|---|
| Self-test modelli | Superato; aggiunti confronto sparse/dense su entrambi i livelli e invarianza alla rinumerazione |
| Self-test training | Superato; aggiunto confronto con backward diretta per entrambi i modelli, CPU e CUDA, chunk 1, 3 e maggiore del campione |
| Gradienti e AdamW | Loss, gradienti di tutti i parametri e pesi dopo lo step confrontati in float64; dropout disabilitato per confrontare la stessa funzione |
| Self-test sampler | Superato; orientamento, categorie, seed, esclusione dei positivi anche con sottocampionamento |
| Self-test metriche | Superato; AUC/AP, soglia F1, ranking, categorie e gestione dei pari merito |
| Self-test topologia | Superato sul grafo di riferimento del modulo |
| Conversione reale | Superata per 5 snapshot e 4 transizioni, fino a Jan-Jul 25 |
| Scaler checkpoint | Ricalcolato su tutte le tre transizioni di training; mean e std esattamente uguali per entrambi i checkpoint |
| Provenienza validation | Hash dei 5 input e dei 2 checkpoint uguali al manifest del ranking precedente |
| Inferenza checkpoint | Caricamento strict e metriche campionate riprodotte con CUDA, 10.000 positivi e 10.000 negativi |

La verifica della conversione confronta tutti gli archi con gli `.edg` sorgente,
ID append-only, feature con i dizionari utente e grafo di inferenza con il solo
storico. Il delta reale coincide con le label e non contiene nuovi archi
`old->old`. Nella validation: 23.512 nodi, 342.751 archi storici e 361.531 label.
Non e' stata ripetuta l'inferenza DistilBERT dai testi o la ricostruzione delle
medie dai singoli embedding di post; la verifica corrente delle feature riguarda
allineamento ai dizionari salvati, forma, dtype e finitezza.

| Metrica campionata riprodotta | GraphSAGE | Baseline |
|---|---:|---:|
| ROC-AUC | 0,825492645 | 0,727088030 |
| AP globale | 0,811008925 | 0,712678027 |
| Precision | 0,704257284 | 0,602983569 |
| Recall | 0,838700000 | 0,836700000 |
| F1 | 0,765621434 | 0,700871168 |

Il CSV dell'audit conserva valori registrati, riprodotti e scarti, inclusa la
sampled MAP. Il ranking completo e le proprieta' dei grafi non sono stati
ricalcolati in questo audit: rimangono i risultati dei report precedenti.

## Correzioni apportate durante la verifica

`verify_graphsage_conversion.py --through 'Jan-Jul 25'` inizialmente falliva
perche' confrontava la lunghezza del manifest completo con quella del prefisso
richiesto. Ora accetta un manifest piu' esteso, mantiene il controllo sulla
consistenza del numero di transizioni e apre soltanto i file selezionati.
Il messaggio finale dichiara fino a quale snapshot e' stata fatta la verifica.
Il comando corretto e' stato eseguito con successo sui dati reali.

Sono stati estesi i self-test nei moduli esistenti e aggiornate le docstring che
indicavano training/ranking come ancora da implementare. Nessuna modifica al
forward, all'ottimizzatore o alla compatibilita' dei checkpoint.

Il test di equivalenza numerica fissa seed 42. Durante la sua preparazione il
confronto dei pesi dopo AdamW in float32 ha evidenziato sensibilita' ai gradienti
quasi nulli: l'ordine delle somme cambia gli arrotondamenti e l'epsilon di Adam
puo' amplificarli. Il riferimento finale usa float64 (tolleranze sui gradienti
e pesi `rtol=1e-7`, `atol=1e-10`). Questo verifica l'equivalenza del calcolo,
senza promettere aggiornamenti bitwise identici tra chunk in float32. Training
reale e checkpoint restano in float32.

## Limiti da conservare nella relazione

- **Disponibilita' temporale:** tutte le feature, anche quelle degli utenti
  storici, provengono dallo snapshot di arrivo. Il task assume post osservati e
  connessioni di quello snapshot nascoste. Se la previsione deve avvenire alla
  fine dello snapshot precedente, queste feature sarebbero informazione futura.
- **Cold start:** il protocollo copre coppie con almeno un nuovo utente;
  l'assenza di `old->old` e' verificata sui delta controllati. Non costituisce
  una valutazione generale di ogni possibile nuovo arco tra utenti storici.
- **Metriche:** le quantita' campionate non equivalgono alla MAP completa o a
  precision di popolazione. La sigmoid non e' calibrata sulla prevalenza reale.
- **Confronto:** il budget parametrico differisce. La baseline estesa usa
  40 epoche massime e patience 7 contro 20 e 5 del riferimento; il suo checkpoint
  migliore e' all'epoca 40. Non e' dimostrata pari convergenza.
- **Riproducibilita':** seed fissato; CUDA non garantisce identita' bit per bit.
  L'AUC riprodotta di GraphSAGE differisce di `1e-8` dal report. Nella directory
  `training_full/` manca un manifest di training: l'audit non puo' ricostruire
  retroattivamente tutte le condizioni della run originale.
- **Topologia:** clustering e modularita' usano la proiezione non orientata;
  shortest path e' stimato nella componente maggiore. I grafi predetti con
  100.000 nuovi archi hanno densita' diversa dal reale con 361.531 nuovi archi.
- **Ambiente:** README, Dockerfile e dipendenze TF1 sono storici. Restano alcuni
  moduli TF1 anche in `graphsage/` (`supervised_models.py`, `layers.py`,
  `neigh_samplers.py`, `inits.py`, `unsupervised_train.py`): non sono nel percorso
  PyTorch verificato. L'intero package non va dichiarato migrato o compatibile
  con il container originale. Versioni moderne sono registrate nel manifest.
- **Comandi:** il trainer senza `--validation-only` puo' valutare il test dopo
  la selezione; `--dry-run` legge anche i suoi metadata. Nessuno dei due percorsi
  e' stato usato qui. Usare esplicitamente le modalita' indicate sotto.

## Riproduzione e artefatti

Dalla radice del progetto, con la `.venv` attiva:

```powershell
python -m graphsage.models --self-test
python -m graphsage.minibatch --self-test
python -m graphsage.supervised_train --self-test
python -m graphsage.metrics --self-test
python -m graphsage.utils
python verify_graphsage_conversion.py --through 'Jan-Jul 25'
```

La riproduzione delle metriche e' stata eseguita tramite un comando Python
inline riusando `_read`, `_sample`, `FeatureScaler.fit`, `prepare_context`,
`_model_from_checkpoint`, `predict_probabilities` e `binary_evaluation`.
Campione: seed del checkpoint + 222222, limite 10.000 positivi; soglia e
batch size salvati. Un audit hook bloccava le aperture di file del test finale,
del suo snapshot e della cache globale dei post. Non e' stato aggiunto uno script
di inferenza duplicato.

Output nuovi in `reports/architecture_training_audit_2026_12_06/`:

- `checkpoint_validation_reproduction.csv`: confronto numerico per modello;
- `audit_manifest.json`: ambiente, hash del codice, input, checkpoint e CSV,
  controlli di riproduzione e comandi di verifica;
- `verification_checks.csv`: verifiche eseguite e loro ambito.

Il prossimo intervento funzionale rimane definire e implementare il
riaddestramento da zero per snapshot con split e scaler temporalmente corretti,
conservando questi checkpoint come riferimento del protocollo comune.
