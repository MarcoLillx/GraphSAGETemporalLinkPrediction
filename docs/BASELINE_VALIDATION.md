# Esperimento B1 — Baseline DistilBERT + MLP (validation-only)

**Stato:** implementazione verificata su grafi di prova; risultati sui sei snapshot reali da calcolare sul computer del progetto.

## Obiettivo

Misurare il valore aggiunto dell'aggregazione strutturale rispetto a un modello che usa **soltanto le stesse feature testuali degli utenti**. Il punto di riferimento e' il checkpoint GraphSAGE `reports/training_full/graphsage_mean_temporal.pt`, selezionato sulla validation con ROC-AUC campionata **0,8255** (epoca 12), secondo il log del progetto. Non e' un risultato sul test finale.

Questa baseline e' un'**ablazione feature-only**: **non** e' un metodo presentato come parte dell'implementazione originale GraphSAGE. Non modifica `graphsage_legacy/`, i Dockerfile storici o il dataset.

## Architetture

| Aspetto | GraphSAGE (riferimento) | Baseline feature-only |
|---|---|---|
| Input | Embedding DistilBERT per utente, 768 | Identico |
| Normalizzazione | z-score per feature, fit solo su train | Identica |
| Encoder livello 1 | Linear([self, mean(in), mean(out)], 128) + ReLU + L2 | Linear(self, 128) + ReLU + L2 |
| Encoder livello 2 | Come sopra, input 128 -> 128 | Linear(self, 128) + ReLU + L2 |
| Dropout | 0,1 prima di ogni livello | Identico |
| Output nodi | 128 | 128 |
| Decoder | MLP di coppia ordinata su `[src, dst, abs(src-dst), src*dst]` | Stesso `DirectedMLPDecoder` |
| Archi nel forward | Solo grafo storico | Nessuno: `neighborhoods=None` |
| Parametri trainabili, default | 410.113 (encoder 344.320; decoder 65.793) | 180.737 (encoder 114.944; decoder 65.793) |

**Limite del confronto:** i parametri degli encoder *non sono pareggiati*. L'esperimento valuta se la configurazione GraphSAGE ottenga risultati migliori della baseline testuale proposta, non isola causalmente l'effetto dei vicini da quello della capacita' del modello. Per un'ablazione ancora piu' rigorosa si potra' aggiungere in seguito un controllo a budget parametrico comparabile, senza usare il test finale per scegliere il modello.

## Split e protocollo bloccati

- **Train:** `2016-2021__to__2022`, `2022__to__2023`, `2023__to__2024`.
- **Validation:** `2024__to__Jan-Jul_25`.
- **Test finale riservato:** `Jan-Jul_25__to__Jul_25`, **mai letto da questo esperimento**.
- Feature disponibili nello snapshot di **arrivo**, archi del solo snapshot **precedente** (per GraphSAGE); i post dei nuovi utenti si intendono disponibili prima di rivelare le loro connessioni.
- Negativi campionati da coppie orientate tra utenti vecchi/nuovi, in rapporto **1:1**, stratificati `old->new`, `new->old`, `new->new`, escludendo tutti gli archi osservati nello snapshot di arrivo.
- Sampling di train e validation, seed e criteri di early stopping uguali ai risultati di riferimento (`seed=42`, `epochs=20`, `patience=5`, `validation_max_positives=10000`, tutti i positivi di train).
- La soglia per F1 e' ottimizzata sulla **stessa validation**, quindi F1 e precision campionate sono diagnostiche e non stime indipendenti di generalizzazione.
- `ROC-AUC`, `AP` e `sampled MAP` riportati sono **metriche sui candidati campionati**, non MAP/MAP@K sull'insieme candidato completo.
- Le connessioni hanno come tempo la **prima osservazione nello snapshot**, non un timestamp verificato di creazione del follow.

## File sostituiti

1. `graphsage/models.py`: aggiunge `FeatureOnlyMLPEncoder` e `FeatureOnlyLinkPredictor`, preservando `DirectedGraphSAGELinkPredictor` e la compatibilita' con i checkpoint GraphSAGE esistenti.
2. `graphsage/supervised_train.py`: aggiunge `--model-type {graphsage,features_only}` e `--compare-report`, senza duplicare sampler, scaler, decoder, metriche o loop di training.

Nessun nuovo `.py`. `metrics.py`, `minibatch.py`, `aggregators.py`, `prediction.py`, Dockerfile e dati rimangono invariati.

## Procedura PowerShell

Dalla radice del progetto con `.venv` attivo:

```powershell
python -m graphsage.models --self-test
python -m graphsage.supervised_train --self-test
```

Per la prova breve senza leggere il test finale:

```powershell
python -m graphsage.supervised_train --model-type features_only --smoke-test --device cuda
```

Per il confronto effettivo con `reports/training_full/metrics.json`:

```powershell
New-Item -ItemType Directory -Force ".\reports\baseline_features_only" | Out-Null
python -m graphsage.supervised_train --model-type features_only --validation-only --device cuda --epochs 20 --patience 5 --validation-max-positives 10000 --output-dir ".\reports\baseline_features_only" --compare-report ".\reports\training_full\metrics.json" 2>&1 | Tee-Object -FilePath ".\reports\baseline_features_only\console.log"
```

Lo script **rifiuta il confronto** se seed, rapporto negativi, campioni, dimensioni, dropout, learning rate, batch size, epoche, patience o gli split differiscono dal report di riferimento. Se il riferimento manca o non e' validation-only, **non** inizia il training.

Il `| Tee-Object` salva il log testuale PowerShell nel file `console.log`; non crea script Python e permette di riprendere i risultati nel report.

## Output nel percorso scelto

- `features_only_temporal.pt` — pesi migliori, normalizzatore train-only, iperparametri e soglia validation; non contiene i dati grezzi.
- `metrics.json` — protocollo, epoca migliore, metriche e storico per epoca, numero di parametri; `test: null`.
- `history.csv` — una riga per epoca, immediatamente importabile in Excel/R/Python.
- `run_manifest.json` — CLI, versioni Python/PyTorch/CUDA, seed, SHA-256 dei moduli, dei **soli** input train/validation e di tutti gli output di training. Nessun input del test viene aperto per calcolarne l'hash.
- `comparison_validation.csv` e `comparison_validation.json` — metriche di validation GraphSAGE e baseline, e differenza `baseline - GraphSAGE`.
- `console.log` — traccia del terminale, se lanciato con `Tee-Object`.

Gli output gia' presenti non vengono sovrascritti per impostazione predefinita. **Non usare `--overwrite`** per esperimenti che devono rimanere tracciabili: scegli una directory nuova.

## Interpretazione del confronto

Una differenza di ROC-AUC positiva in `baseline - GraphSAGE` indica baseline migliore sul **campione di validation**; negativa indica GraphSAGE migliore. Una singola seed non consente conclusioni statistiche forti. Evitare affermazioni sulla capacita' di raccomandare connessioni sull'intero insieme dei candidati finche' non sara' implementata la valutazione completa del ranking.

## Riferimenti e trasparenza rispetto agli autori

- Hamilton, Ying, Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS 2017.
- `README.md` originale: modelli `graphsage_mean` e formato `G.json` / `id_map.json` / `feats.npy`.
- `graphsage_legacy/`: codice TF1 conservato senza modifiche.
- `graphsage/`: **adattamento PyTorch** con aggregazione entrante/uscente orientata, full-neighbor aggregation, decoder MLP e split temporali. Questi elementi sono **estensioni del progetto**, non funzionalita' attribuibili al codice originale.
- `Dockerfile` / `Dockerfile.gpu`: originali non modificati. La documentazione dell'ambiente PyTorch/CUDA moderno sara' separata dal Docker storico.
