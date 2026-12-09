# Validation: diagnostica per categoria di arco e controlli metodologici

**Progetto:** GraphSAGETemporalLinkPrediction  
**Transizione:** `2024__to__Jan-Jul_25`  
**Fase:** solo validation (test `Jan-Jul_25__to__Jul_25` non consultato)  
**Data di analisi:** 2026-12-05  
**Origine dei numeri:** file forniti dall'utente `category_metrics.csv`, `previous_global_top_mix.csv`, `diagnostic_manifest.json`, grafici `category_map_comparison.webp` e `score_by_category.webp`.

## 1. Protocollo e limiti

- Per questa diagnostica sono state selezionate **240 sorgenti**, con campionamento **120 storiche + 120 nuove**, indipendente dalle etichette; **NON** si tratta di un campione proporzionale alla popolazione totale.
- Per ciascuna sorgente selezionata e categoria con almeno un positivo, vengono ordinati **tutti** i destinatari ammissibili. La media delle AP comprende **soltanto le sorgenti con almeno un positivo nella categoria**; P@K include anche le sorgenti senza positivi e Recall@K considera le sorgenti con positivi.
- I valori MAP delle tre categorie non vanno sommati né confrontati direttamente con la MAP full-destinations: cambiano spazio candidato e denominatore macro.
- I punteggi sono logit non calibrati. La distribuzione dei logit è stimata con **5.000 coppie uniformi per categoria**, non con campioni dalla coda estrema dei top rank.
- La baseline di popolarità utilizza **soltanto l'in-degree storico dei destinatari**; per nuovi destinatari il grado storico è zero e i pari merito sono risolti casualmente con seed fissato.

## 2. MAP per categoria (coorte di 240 sorgenti)

| Modello | old→new | new→old | new→new |
|---|---:|---:|---:|
| GraphSAGE + MLP | **0,007921** | 0,021835 | 0,010213 |
| Feature-only + MLP | 0,007529 | 0,017023 | **0,012999** |
| Casuale (realizzazione) | 0,006318 | 0,003162 | 0,008088 |
| Popolarità storica | 0,006040 | **0,042634** | 0,007372 |
| Atteso casuale (condizionato ai positivi per sorgente) | 0,006323 | 0,003275 | 0,008531 |

**Risultati:**

- `old→new`: GraphSAGE è poco sopra il caso (circa **1,25×** l'AP casuale attesa).
- `new→old`: GraphSAGE è circa **6,67×** il caso atteso, ma il ranking per popolarità storica raggiunge MAP **0,042634**, circa **1,95×** GraphSAGE. La popolarità è quindi una baseline essenziale.
- `new→new`: GraphSAGE migliora modestamente il caso (circa **1,20×**); la baseline feature-only è migliore in questa coorte.

Questi risultati sono **esplorativi** finché non vengono ripetuti su tutte le 23.512 sorgenti della validation.

## 3. Diagnostica della Top-100.000 globale precedente

| Modello | old→new selezionati | new→old selezionati | new→new selezionati | Totale positivi selezionati |
|---|---:|---:|---:|---:|
| GraphSAGE | 52.396 | 47.604 | **0** | **2.126** |
| Feature-only | 46.372 | 44.732 | 8.896 | **2.129** |

La categoria `new→new` ha in GraphSAGE logit **mediano superiore** (`−0,6535`) rispetto a `old→new` (`−1,0526`) e `new→old` (`−1,1524`) nel campione uniforme. Di conseguenza, l'assenza di `new→new` nella Top-100.000 **non si spiega con una mediana più bassa**. È plausibile che siano differenti le **code superiori** delle distribuzioni e/o la concentrazione delle coppie con punteggi massimi; i 5.000 campioni uniformi per categoria non bastano a dimostrarlo. È necessario un audit degli estremi e della comparabilità degli score.

Nelle Top-100.000 GraphSAGE coinvolge **1.302 sorgenti uniche e 1.020 destinazioni uniche**, mentre la baseline ne coinvolge rispettivamente **3.533 e 2.313**. Questi conteggi indicano una differenza nella copertura delle predizioni, ma non vanno interpretati da soli come concentrazione statistica (HHI e quota dei top-10 raccontano anche altri aspetti).

## 4. Correttezza tecnica: cosa sappiamo e cosa no

**Verificato dai log e dai manifest:** gli split e i checkpoint della validation sono espliciti, i dati dei modelli hanno hash fissati, il ranking per categoria usa destinazioni ammissibili ed etichette di validation, le baseline sono riproducibili, e il test finale non è stato letto. I self-test dei moduli metriche/training sono passati.

**Non dimostrato da questi test:** correttezza scientifica di ogni scelta, comparabilità dei punteggi estremi tra categorie, calibrazione delle probabilità, robustezza a seed diversi, né aderenza all'eventuale requisito di **riaddestramento da zero a ogni snapshot** (il trainer corrente usa un modello condiviso su tre transizioni).

**Semantica temporale:** le feature testuali dello snapshot di arrivo sono osservate prima di predire i collegamenti, mentre gli archi dello snapshot di arrivo restano nascosti. I file non possiedono timestamp reali per ciascun follow: si predice la **prima osservazione** del collegamento, non la data certa di creazione.

## 5. Prossimo esperimento consigliato (nessun nuovo training)

Eseguire la **diagnostica completa su tutte le sorgenti**, con file e directory nuovi, lasciando intatti quelli già ottenuti:

```powershell
python -m graphsage.metrics --diagnose-validation --device cuda --max-sources 0 --score-samples 20000 --ranking-report ".\reports\ranking_validation_full\experiment.json" --output-dir ".\reports\validation_category_full"
```

L'output `category_metrics.csv` fornirà MAP e P@K delle tre categorie **per l'intera popolazione di sorgenti**, permettendo di verificare se i risultati della coorte stratificata sono rappresentativi.

**Da esaminare dopo:** `category_metrics.csv`, `score_distributions.csv`, `previous_global_top_mix.csv`, `diagnostic_manifest.json`. Il ranking full precedente e le proprietà topologiche già calcolate non devono essere rigenerati.

## 6. Decisioni prima del test finale

1. Valutare la robustezza della baseline di popolarità sulla popolazione completa.
2. Verificare la coda superiore degli score per categoria e, solo se motivato, una regola di ranking/calibrazione per categoria definita **esclusivamente sulla validation**.
3. Definire un criterio di scelta del numero di nuovi archi (budget) non basato sulla ground truth del test; mantenere il confronto topologico con storico, reale e reti predette, dichiarando le differenze di densità.
4. Allineare il protocollo di training al requisito accademico su eventuale retraining da zero per snapshot; valutare se serva una seconda procedura temporale da documentare come esperimento separato.
5. Congelare criteri, codice, checkpoint e seed; eseguire il test finale una sola volta.

**Nota per il report:** non chiamare `0,021835` la precisione del modello in produzione; è MAP condizionata alla sorgente positiva e alla categoria su una coorte diagnostica.
