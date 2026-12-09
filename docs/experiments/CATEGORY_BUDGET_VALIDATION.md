# Step 11 — Ranking per categoria con budget fissato (VALIDATION)

## Obiettivo

Confrontare **la selezione globale Top-100.000** con una selezione **a quota fissa proporzionale alla numerosità dei candidati** per le categorie di arco `old->new`, `new->old`, `new->new`. La variazione è **solo un post-processing della selezione dei link**: modello, pesi, logits, feature GraphSAGE e MAP per sorgente restano invariati. Il test `Jan-Jul_25__to__Jul_25` non viene letto. Il metodo non usa i dati sintetici del progetto.

La variante GraphSAGE + popolarità attuale poneva 99.995/100.000 link in `new->old`; per ricostruire una rete con tutte le modalità d'ingresso, è utile misurare la conseguenza di una politica che garantisca copertura. **Le quote non sono una stima delle vere frequenze di edge futuri e non assicurano prestazioni migliori.**

## Regola delle quote: nessuna label futura

Sia `O` il numero di utenti già osservati e `N` quello dei nuovi utenti del grafo di inferenza. Il numero di candidati ammissibili orientati è:

| Categoria | Candidati | Budget Top-100.000 per 2024 -> Jan-Jul 2025 |
|---|---:|---:|
| `old->new` | `O*N` = 66.936.172 | 46.210 |
| `new->old` | `N*O` = 66.936.172 | 46.210 |
| `new->new` | `N*(N-1)` = 10.979.282 | 7.580 |
| **Totale** | **144.851.626** | **100.000** |

Calcolo con metodo dei **resti maggiori**, usando aritmetica intera e ordinamento stabile per risolvere i pari merito. Dati usati per le quote: **solo** `new_node_mask` del grafo di inferenza. I positivi di validation vengono consultati **dopo** aver selezionato i candidati, per misurare precision/recall. Nessuna quota dipende da quanti link sono stati davvero osservati nel periodo.

Per ogni categoria viene mantenuto uno heap di dimensione al più pari alla quota, con ranking esatto per `logit` decrescente e pari merito risolto con `(source_index, target_index)` crescenti. Le coppie vengono valutate a chunk, senza creare una matrice NxN; si assegnano punteggi **a tutti** i candidati ammissibili per ottenere la Top-K esatta di ogni categoria. Si usa il checkpoint **Stage 3** `graphsage_popularity`, non il modello già riaddestrato sullo snapshot di validation. Gli embedding e la popolarità provengono dal grafo storico della transizione, non dai link da predire.

## Installazione

Da PowerShell, nella root `GraphSAGETemporalLinkPrediction`:

```powershell
$expected = '9524BA5CC2D41AD05CA55065A357232FB450E02370B106965FB5F46D12F1EC9'
$current = (Get-FileHash '.\graphsage\metrics.py' -Algorithm SHA256).Hash
if ($current -ne $expected) { throw "metrics.py e' cambiato dopo step10: confrontare prima di applicare lo ZIP." }
Copy-Item '.\graphsage\metrics.py' '.\graphsage\metrics_before_category_budget.py.bak'
Expand-Archive -Path '.\graphsage_category_budget_step11.zip' -DestinationPath '.' -Force
python -m graphsage.metrics --self-test
python -m graphsage.supervised_train --self-test
```

Il controllo SHA-256 nel primo comando è deliberato: se il tuo agente locale ha modificato `metrics.py` dopo il precedente pacchetto, **non sovrascriverlo** prima di confrontare le versioni. Il backup `.bak` non viene importato come modulo Python.

## Esecuzione reale (solo validation)

```powershell
python -m graphsage.metrics `
  --category-budget-validation `
  --device cuda `
  --max-sources 0 `
  --top-links 100000 `
  --network-properties `
  --path-sources 32 `
  --popularity-checkpoint ".\reports\rolling_popularity\graphsage_popularity\stage_03_Jan-Jul_25\graphsage_popularity_temporal.pt" `
  --ranking-report ".\reports\ranking_popularity_full_rolling\experiment.json" `
  --output-dir ".\reports\category_budget_validation"
```

Non occorre ripetere il ranking degli altri checkpoint: il comando **verifica** gli hash del dataset e della variante, rilegge i file `top_predictions.csv` già salvati per i tre modelli nel ranking precedente e ricontrolla numeri, ordine, categorie, positivi e budget. **Ricalcola una sola volta** i 144.851.626 score della variante per estrarre le Top-K per categoria. Ricalcola la topologia **solo** della nuova rete e riusa i valori precedenti soltanto se seed e numero di BFS sono compatibili. Pertanto la cartella completa `reports/ranking_popularity_full_rolling/`, inclusi i CSV `top_predictions.csv`, deve rimanere presente.

Per eseguire il ranking senza topologia ometti `--network-properties`. Non usare `--overwrite` a meno di voler sovrascrivere un esperimento deliberatamente.

## Output

- `strategy_comparison.csv`: stesso budget 100.000 per i ranking globali di GraphSAGE, baseline, GraphSAGE + popolarità e per la nuova politica di quote; precision/recall globali, hits e composizione per categoria. Il valore MAP **non cambia** tra globale e quote dello stesso checkpoint perché la classifica di ogni sorgente non viene modificata.
- `category_comparison.csv`: candidati eleggibili, quote prefissate, veri positivi (solo per valutazione), selezionati, hits, precision e recall per categoria.
- `candidate_proportional_graphsage_popularity/top_predictions.csv`: link orientati esatti con identificatori originali, score, categoria e verifica successiva rispetto alla validation; rank nella propria categoria e rank fra i link selezionati.
- `candidate_proportional_graphsage_popularity/*.png`: esempi concreti per tutte e tre le categorie, senza esporre gli ID utenti nei grafici.
- `network_properties.csv/json`: tutte le reti del ranking precedente più la nuova rete a quota. Grado medio orientato, clustering, Louvain e **stima BFS su LCC non orientata** per shortest path.
- `experiment.json`: quote, criteri, SHA-256 di input, checkpoint e CSV di riferimento, controlli, limiti scientifici.

## Interpretazione e limiti

1. La policy proporzionale ai candidati è **un esperimento di generazione di reti** e non una calibrazione statistica. Può aumentare la copertura di `old->new` e `new->new` a discapito della Precision@100.000 globale.
2. Il confronto con la rete reale è influenzato dal budget: **100.000** archi aggiunti dai modelli contro **361.531** nuovi archi osservati nella validation. Questa differenza limita i confronti topologici.
3. I cammini medi sono stimati con BFS su una componente della proiezione non orientata, non cammini medi esatti sul grafo diretto. La modularità e il clustering sono anch'essi calcolati sulla proiezione non orientata.
4. La selezione della policy avviene sulla validation: non si può usare come conferma statistica indipendente. Prima del test finale fissare checkpoint, strategia, quota e budget, senza modifiche basate sulle label di test.
5. Non disponiamo dei timestamp reali dei follow; ogni positivo significa *primo arco osservato* nel periodo, non necessariamente arco nato in quel momento. Le feature testuali dello snapshot di arrivo sono considerate disponibili prima che si osservino i follow.

## Test implementati

Il self-test controlla quote proporzionali esatte, limite dei candidati, gestione dei pari merito, heap Top-K contro ordinamento esaustivo. È stato inoltre provato end-to-end su un piccolo grafo temporale artificiale **indipendente dai dataset sintetici del progetto**, inclusi il riuso dei tre report globali, calcolo delle proprietà topologiche e il rifiuto di budget non compatibili.
