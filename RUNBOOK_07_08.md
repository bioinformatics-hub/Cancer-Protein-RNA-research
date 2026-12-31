# pRNA · 07 Benchmarks e 08 Expansion

**Versione di lavoro del 31 dicembre 2026 per revision/prna-v2.** I nuovi comandi partono dalla root della repo. Le prove sono indipendenti dai modelli XGB v2. La guida separa ciò che puoi eseguire subito, il rientro di 868190 e gli esperimenti che richiedono metadati verificati. Non pubblicare dati, identificativi, modelli o pacchetti HPC su GitHub.

## 1 · Installazione senza sovrascritture

In PowerShell, salva lo ZIP in Downloads e usa una cartella nuova. Se la tua repo è altrove cambia solo il percorso. L'installer verifica l'integrità dei file, segnala conflitti prima della copia e lascia evidence nella cartella estratta. Se un file locale ha lo stesso nome e contenuto diverso, confronta le versioni prima di decidere quale conservare.

```powershell
Set-Location C:\Users\hp\Desktop\CPPR\Cancer-Protein-RNA-research
git branch --show-current
git status --short
$kit = "$HOME\Downloads\pRNA_07_08"
Expand-Archive "$kit.zip" -DestinationPath $kit
conda activate prna-v2
python "$kit\install_pn.py" .
```

Per evitare di modificare prna-v2, crea un ambiente dedicato la prima volta. Su Windows usa Python 3.11. Le istruzioni presuppongono che ogni comando finisca senza errori prima di eseguire il successivo.

```powershell
conda create -n prna-exp python=3.11 -y
conda activate prna-exp
python -m pip install -r requirements-pn.txt
python -m pip check
python -m pytest -q tests/test_pn.py
```

La cartella estratta contiene gli esempi reali. Con Invoca elemento puoi aprire le figure e il foglio di calcolo anche senza installare nulla.

```powershell
Invoke-Item "$kit\evidence\audit\figures"
Invoke-Item "$kit\evidence\pilot\source_data.xlsx"
Invoke-Item "$kit\evidence\pilot\executed"
```

## 2 · Esecuzione immediata sul PC con i tuoi file CCLE

Usa i due joblib di 04. Se prna.local.json definisce rna, prot, out, raw o patients, i percorsi corrispondenti hanno priorità. Se esiste split.json di v2 vengono controllati SHA-256 e ordine del 295/74. Caricare joblib, pesi e codice esterno solo da fonti fidate.

```powershell
conda activate prna-exp
$d = "revision_runs/pn/ccle"
$o = "revision_runs/pn/pilot"
python pn.py prepare --kind ccle --data $d
python pn.py plan --data $d --out $o --config configs/pilot.json
python pn.py run --data $d --out $o
python pn.py check --data $d --out $o
python pn.py score --data $d --out $o
python pn.py export --out $o
python pn.py notebooks --data $d --out $o --topics ccle normalization ranking batch coverage cascade constant timing
python pn.py boxes --out $o --norm z
Invoke-Item "$o/executed"
Invoke-Item "$o/figures"
```

prepare scrive le matrici e l'audit. plan congela input, codice di fit e scoring, fold e task. run allena e salva predizioni e diagnostica per blocco, senza conservare tutti gli stimatori. Dopo un'interruzione ripeti solo run con gli stessi argomenti. check deve indicare 0 missing or invalid. score rifiuta blocchi mancanti, alterati o ambienti discordanti per la stessa classe di dispositivi. export scrive source_data.xlsx. notebooks riesegue solo i notebook selezionati e genera anche PNG, PDF, SVG e CSV. Se ometti --topics esegue tutte le viste, alcune segnaleranno che manca un esperimento. Usare soltanto notebook verificati perché le celle vengono eseguite nel processo locale.

Il pilota usa i primi 24 target nell'ordine del pannello, 128 geni selezionati per i modelli multivariati e 40 alberi. Non usarlo per scegliere la normalizzazione o stimare i risultati dell'intero pannello. Per un'esecuzione nuova usare nuovi percorsi dati e output. Lascia immutata la directory dati dopo plan, anche un file aggiunto dopo il congelamento non è garantito nel bundle.

## 3 · XGBoost corretto di 868190, percorso separato

Il resoconto sacct fornito contiene 29 righe COMPLETED con 0:0. L'integrità dei 5.113 file richiede il controllo seguente. Se il tuo stato attuale è diverso, attendi il completamento prima di archiviare.

Sul login HPC, usando Bash

```bash
cd ~/prna369_run/prna_xgb
conda activate prna369-cpu
squeue -j 868190
sacct -X -j 868190 --format=JobID%25,State%20,Elapsed,ExitCode
python check_results.py
quota -s
du -sh results
```

Dopo l'uscita dalla coda squeue potrebbe non trovare più il job. Usa sacct. Procedi con Missing count 0, un solo ambiente, nessun errore e spazio sufficiente per un'altra copia. Non ricreare l'archivio se già esistente e valido.

```bash
umask 077
python check_results.py && test ! -e ../prna_xgb_868190.tar && tar -cf ../prna_xgb_868190.tar manifest.json results/*.h5 && (cd .. && sha256sum prna_xgb_868190.tar > prna_xgb_868190.tar.sha256)
```

Sul PC, nella root originale che contiene full369.py, analysis369 e il manifest del pacchetto inviato. Lo script usa SCP verso l'host Bocconi indicato, controlla SHA-256, nomi, manifest e rifiuta di sovrascrivere returned. L'opzione pilot verifica il primo modello per famiglia. Rimangono necessarie le dipendenze e la cache della pipeline v2.

```powershell
conda activate prna-v2
python download_xgb_868190.py --pilot
```

Solo se il pilota riesce

```powershell
python full369.py predict --source corrected --threads 4
python full369.py score --source corrected
python full369.py figures --source corrected
python review369.py --source corrected
if (Test-Path ".\analysis369\notebooks\15_*.ipynb") { python review369.py 15 --source corrected }
conda activate prna-exp
python pn.py v2 --out revision_runs/pn/v2_comparison
```

v2 verifica i digest di archive e corrected e confronta i test CSV di XGB su 5.113 target, producendo CSV e grafici. Conserva entrambe le versioni. Non usare il modello rifittato sulle 369 linee per generare una nuova valutazione interna sulle 74.

## 4 · Dati clinici, audit, metadati

**Via consigliata con la tua cache**. Scarica le annotazioni di lineage. prepare legge native.joblib verificato con native.sha256 se disponibile, altrimenti usa Collection_A e il modulo della revisione 06. Se il download delle annotazioni non è disponibile puoi fornire manualmente i tessuti verificati nel file di revisione.

```powershell
conda activate prna-exp
python pn.py fetch --items ccle_meta
$d = "revision_runs/pn/input"
python pn.py prepare --kind local --data $d
python pn.py notebooks --data $d --out revision_runs/pn/audit --topics inventory genes proteins samples patients breadth
python pn.py split-figure --data $d --out revision_runs/pn/audit
Import-Csv "$d/audit/inventory.csv" | Format-Table -AutoSize
Copy-Item "$d/audit/patient_candidates.csv" "revision_runs/pn/reviewed.csv"
```

**Via alternativa per ricostruire da zero**. Richiede diversi GB liberi, una connessione stabile e 06. sctranslator/src/extval_core.py della revisione. Sul portatile usa preferibilmente la cache. La ricostruzione imita il pannello storico con filtri globali non supervisionati. Il test CCLE è retrospettivo.

```powershell
python pn.py fetch --items ccle_x ccle_meta ccle_y xu tables
python pn.py rebuild --data revision_runs/pn/rebuilt
python pn.py prepare --kind local --rebuilt revision_runs/pn/rebuilt --raw revision_runs/pn/public/upload_raw --data revision_runs/pn/public_input
```

**Revisione del file reviewed.csv**. Non modificare la matrice o immutable.csv. Mantieni gli ID come testo. Le colonne candidate_id, candidate_status e candidate_repeat sono indizi esclusi dal fit. Il codice non assegna arbitrariamente un paziente unico a ogni riga. Verifica le seguenti colonne con le tabelle dei centri.

| Colonna | Contenuto |
|---|---|
| cohort, sample_id | chiave immutabile che identifica la coppia |
| patient_id | pseudonimo globale coerente fra coorti e fra tumore, normale e repliche. Prevenire collisioni di codici locali |
| status | tumor, normal, healthy, other oppure cell per CCLE |
| tissue | codice anatomico maiuscolo armonizzato con CCLE, anche per sottotipi e sinonimi |
| unit | linear solo se confermato su scala lineare, log per dati già log, centered per dati già centrati |
| reviewed | yes dopo verifica di corrispondenza, soggetto, tessuto, tipo e unità |
| pretraining | mantieni l'informazione disponibile. cleared per una conferma solo con controllo documentato di esposizione |

Attenzione a RENAL_2019, BRAIN e LIVER label-free per la scala RNA. Gli estremi numerici sono indizi. Il braccio raw consente di quantificare la sensibilità. Non trasformare due volte. Il disallineamento di LUNG_2020_SMOKE merita un controllo separato. Per i dati pubblici le 2.560 righe comprendono campioni ripetuti e possibili normali. In BRAIN, per esempio, la regola sul prefisso suggerisce 15 chiavi per 71 righe. Verificare contro la fonte.

```powershell
python pn.py metadata --data revision_runs/pn/input --manifest revision_runs/pn/reviewed.csv --dest revision_runs/pn/verified
$d = "revision_runs/pn/verified"
python pn.py audit --data $d
Import-Csv "$d/audit/repeated_patients.csv" | Group-Object cohort | Select-Object Name,Count
python pn.py plan --data $d --out revision_runs/pn/transfer_pilot --config configs/08_transfer_pilot.json
Import-Csv revision_runs/pn/transfer_pilot/splits.csv | Format-Table -AutoSize
```

Verifica il numero di studi presenti dopo il filtro tumor. Se ne manca uno, documenta il motivo prima di procedere. Controlla purged, i conteggi finali, i profili duplicati e le eventuali collisioni. Il piano ridotto usa 6 target e serve a verificare tempi e memoria. Se mancano dati clinici confermati fermati qui per 08 e continua con 07 CCLE.

## 5 · Pacchetti per Bocconi HPC

Esempio completo per il benchmark CPU. Il piano 07_ccle include CORUM e STRING. Usa una cartella dati separata dal pilota. Il pacchetto è generato con i tuoi dati e contiene solo il codice necessario, le matrici preparate, la mappa dei campioni, il piano e i requisiti. Trattalo come riservato. Usa soltanto spazio e nodi autorizzati. Se hai preparato anche APOLLO, tienila in una cartella separata per la conferma.

```powershell
conda activate prna-exp
$d = "revision_runs/pn/bench_data"
$o = "revision_runs/pn/bench"
python pn.py prepare --kind ccle --data $d
python pn.py fetch --items string string_map corum
python pn.py partners --data $d
python pn.py plan --data $d --out $o --config configs/07_ccle.json
python pn.py pack --data $d --out $o --device cpu
$remote = "3159436@lnode01-da.hpc.unibocconi.it"
ssh $remote 'umask 077 && mkdir -p ~/pn_runs && mkdir ~/pn_runs/bench'
scp revision_runs/pn/bundles/bench_cpu.tar.gz revision_runs/pn/bundles/bench_cpu.tar.json "${remote}:pn_runs/bench/"
ssh $remote
```

Sul cluster crea l'ambiente una sola volta. Se conda è già disponibile salta il caricamento del modulo. I requisiti non includono un ambiente Windows. La verifica SHA legge il file prodotto accanto al tar. L'estrazione richiede una cartella nuova. Se la cartella è già presente, riprendi da cd prna_exp.

```bash
umask 077
cd ~/pn_runs/bench
quota -s
module load miniconda3
conda create -n pn-exp-cpu python=3.11 -y
conda activate pn-exp-cpu
python - <<'PY'
from pathlib import Path
import hashlib, json
p, = Path('.').glob('*.tar.gz')
with p.open('rb') as f:
    h = hashlib.file_digest(f,'sha256').hexdigest()
if h != json.loads(p.with_suffix('.json').read_text())['sha256']:
    raise SystemExit('SHA mismatch')
print('OK',p,h)
PY
test ! -e prna_exp && tar -xzf bench_cpu.tar.gz
cd prna_exp
sed -i 's/\r$//' hpc/*.sh
python -m pip install -r requirements-pn.txt
python -m pip check
export PARTITION=compute CPUS=4 MEM=16G WALLTIME=2-00:00:00 CHUNK=1
python pn.py submit --data data --out output --device cpu --mode pilot --dry
bash hpc/submit.sh cpu pilot
squeue -r -u "$USER"
```

Il pilot seleziona il primo task mancante. Per bench è un blocco Linear. La sua durata non stima XGB o Xu. Verifica logs e sacct prima di ampliare il lavoro. Esegui le righe seguenti a coda terminata, sostituendo il numero del job restituito da sbatch quando richiesto.

```bash
read -p "Job ID: " JOB
sacct -j "$JOB" --format=JobID%25,State,Elapsed,AllocCPUS,MaxRSS,ExitCode
python pn.py check --data data --out output
head output/tasks.csv
export PARTITION=compute CPUS=4 MEM=16G WALLTIME=2-00:00:00 CHUNK=2
bash hpc/submit.sh cpu full
squeue -r -u "$USER"
```

**full invia un'ondata per volta**. Ripeti check e full solo al termine dell'ondata precedente. Ogni elemento Slurm esegue CHUNK blocchi, ciascuno normalmente di 64 proteine, non 64 job. La QoS normal mostrata consente 30 job presentati e 10 attivi. Lo script legge squeue espanso e invia al massimo min(29, 30 meno quelli in coda), con concorrenza massima 10. Lo scheduler applica anche i vincoli globali. Non lanciare in parallelo due comandi submit. Il blocco completo già validato viene saltato. Aumenta CHUNK solo dopo aver misurato i modelli lenti. In caso di timeout riducilo. Misura il consumo disco e valuta la quota ad ogni piano.

Quando check riporta zero mancanti per il piano CPU, sempre da prna_exp

```bash
umask 077
test ! -e ../bench_parts.tar.gz && tar -czf ../bench_parts.tar.gz output/parts && (cd .. && sha256sum bench_parts.tar.gz > bench_parts.tar.gz.sha256)
```

Sul PC, riapri la root della repo. collect controlla firma del piano e digest di ogni blocco. Se i risultati esistono già, accetta solo quelli identici.

```powershell
conda activate prna-exp
$remote = "3159436@lnode01-da.hpc.unibocconi.it"
$r = "revision_runs/pn/return_bench"
$d = "revision_runs/pn/bench_data"
$o = "revision_runs/pn/bench"
New-Item -ItemType Directory -Path $r
scp "${remote}:pn_runs/bench/bench_parts.tar.gz" "${remote}:pn_runs/bench/bench_parts.tar.gz.sha256" "$r/"
$expected = ((Get-Content "$r/bench_parts.tar.gz.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash "$r/bench_parts.tar.gz" -Algorithm SHA256).Hash -ne $expected) { throw "SHA mismatch" }
tar -xzf "$r/bench_parts.tar.gz" -C $r
python pn.py collect --src "$r/output" --out $o
python pn.py check --data $d --out $o
python pn.py score --data $d --out $o
python pn.py export --out $o
python pn.py notebooks --data $d --out $o --topics ccle partners coverage constant timing cascade
```

### Riuso per 08 e GPU

Per il collaudo clinico del punto 4 crea il pacchetto con il primo comando. Dopo aver verificato gli output ridotti, crea il piano LOCO completo con le due righe successive. Usa una nuova directory per ciascun piano.

```powershell
$d = "revision_runs/pn/verified"
python pn.py pack --data $d --out revision_runs/pn/transfer_pilot --device cpu
python pn.py plan --data $d --out revision_runs/pn/loco --config configs/08_loco.json
python pn.py pack --data $d --out revision_runs/pn/loco --device cpu
```

Ripeti il trasferimento e ritorno del punto 5 sostituendo bench con il nome del piano, bench_data con verified. Per ogni piano differente cambia anche i nomi delle directory remote. Dopo collect e check per loco

```powershell
$d = "revision_runs/pn/verified"
$o = "revision_runs/pn/loco"
python pn.py score --data $d --out $o
python pn.py contrast --data $d --out $o --draws 500
python pn.py export --out $o
python pn.py notebooks --data $d --out $o --topics loco negative interactions normalization batch ranking coverage timing
```

Ripeti plan, pack, calcolo, collect, check, score, export e notebooks con 08_tissue e 08_platform, quindi con le sensibilità. contrast si applica al confronto appaiato ElasticNet bilanciato LOCO. Leggi i due README per la lista completa. Le curve e le cascate sono particolarmente onerose.

**Reti e scTranslator**. Per l'esempio CCLE usa lo stesso insieme di righe di bench. Il comando sct serve solo per i piani scTranslator e richiede il codice con code/model e i dizionari ID_dic. Controlla prima origine e compatibilità di checkpoint e codice. La copia si fa una volta sola. Per 07_sct_transfer o 08_sct usa una copia dei dati clinici verificati.

```powershell
$d = "revision_runs/pn/bench_data"
python pn.py plan --data $d --out revision_runs/pn/net --config configs/07_neural.json
python pn.py pack --data $d --out revision_runs/pn/net --device gpu
python pn.py sct --data $d --upstream "02. elasticNet/data/scTranslator" --checkpoint "02. elasticNet/data/scTranslator_10K.pt"
python pn.py plan --data $d --out revision_runs/pn/sct --config configs/07_sct.json
python pn.py pack --data $d --out revision_runs/pn/sct --device gpu
```

Dopo SCP, verifica ed estrazione del rispettivo archivio *_gpu.tar.gz nella sua cartella, da prna_exp

```bash
conda create -n pn-exp-gpu python=3.11 -y
conda activate pn-exp-gpu
python -m pip install -r requirements-neural.txt
python -m pip check
sinfo -p gpunew -o "%P %a %l %G"
export PARTITION=gpunew CPUS=4 MEM=32G WALLTIME=23:00:00 GRES=gpu:1 CHUNK=1
bash hpc/submit.sh gpu pilot
```

Controlla CUDA, driver, memoria, durata e log sul nodo di calcolo. Se il pilota riesce usa bash hpc/submit.sh gpu full. Nel piano misto 07_published crea entrambi i bundle, eseguili in cartelle distinte e raccogli le parti nello stesso output locale prima di score. check in ciascuna singola cartella mista elenca anche le parti dell'altro dispositivo. Non miscelare ambienti entro una classe di dispositivo.

Per confrontare run già completati con matrici, fold, stato, soglia e pannello identici

```powershell
python pn.py compare --items revision_runs/pn/bench revision_runs/pn/net revision_runs/pn/sct --out revision_runs/pn/ccle_compare
```

Il comando mantiene separati i denominatori su tutti i target eligibili e quelli con PCC definito per tutti i metodi. La seconda analisi può restringersi molto se si include una cascata con astensioni.

## 6 · Risorse aggiuntive e conferma

APOLLO usa RNA bulk GDC e proteomica TMT PDC. Le coppie sono a livello di caso. Verificare anche la corrispondenza di campione, porzione, tempo e stato prima della conferma. Per OV si tengono solo i campioni whole, evitando di contare le preparazioni arricchite come nuovi casi. Il comando successivo usa solo file pubblici e controlla i checksum ove disponibili.

```powershell
python pn.py fetch --items APOLLO-LUAD APOLLO-OV PDC000434 PDC000585 --download
python pn.py apollo --dest revision_runs/pn/paired --download
python pn.py prepare --kind local --extra revision_runs/pn/paired/cohorts.json --data revision_runs/pn/with_apollo
Import-Csv revision_runs/pn/paired/matching.csv | Format-Table
```

Per costruire la mappa completa, aggiungi le righe confirm del nuovo audit alla copia della mappa già verificata. Esegui lo script seguente solo se i percorsi corrispondono alla via consigliata.

```powershell
@'
import pandas as pd
from pathlib import Path
p=Path("revision_runs/pn")
old=pd.read_csv(p/"reviewed.csv",dtype=str,keep_default_na=False)
all_rows=pd.read_csv(p/"with_apollo/audit/patient_candidates.csv",dtype=str,keep_default_na=False)
assert not old.role.eq("confirm").any()
pd.concat([old,all_rows[all_rows.role=="confirm"]]).to_csv(p/"reviewed_confirmation.csv",index=False,mode="x")
'@ | python -
```

Completa le righe confirm solo sulla base di evidenza verificata. Controlla se i casi sono davvero nuovi, se il pretraining include queste coorti e se l'unità dichiarata corrisponde al dato. Fissa il piano di sviluppo completo, la popolazione e la data di chiusura prima di calcolare metriche. Il controllo SHA identifica il piano ed evita modifiche accidentali, da solo non dimostra l'avvenuta preregistrazione. Non sostituire i campioni di sviluppo, le unità o la loro annotazione.

```powershell
python pn.py metadata --data revision_runs/pn/with_apollo --manifest revision_runs/pn/reviewed_confirmation.csv --dest revision_runs/pn/confirmed_input
@'
from pathlib import Path
import hashlib,json
c=json.loads(Path("configs/08_confirm.json").read_text())
p=Path(c["development_plan"])
assert (p.parent/"summary.csv").exists()
c["frozen_protocol"]=hashlib.sha256(p.read_bytes()).hexdigest()
with open("revision_runs/pn/confirm_locked.json","x") as f:
    json.dump(c,f,indent=2)
'@ | python -
python pn.py plan --data revision_runs/pn/confirmed_input --out revision_runs/pn/confirmation --config revision_runs/pn/confirm_locked.json
```

Usa lo stesso flusso HPC del punto 5. Per la conferma il codice controlla anche che i pazienti siano disgiunti, che il piano precedente sia completo in ampiezza e che non siano cambiate le scelte di training. Qualunque esplorazione successiva dei risultati va identificata come tale.

### Fonti opzionali

```powershell
python pn.py fetch --items PDC000514 --download
python pn.py fetch --items PXD016999 TCGA-BRCA TCGA-OV
python pn.py fetch --items tables example_x example_y
```

PDC000514 fornisce la proteomica KNCC. TCGA con questa chiamata fornisce manifest RNA. PXD016999 interroga la prima pagina di metadati PRIDE. Per GTEx servono permessi e mappatura dei donatori ove applicabile. Una lista di file o una sola modalità non costituiscono un benchmark. Per Sanger, test DREAM, T2Pdecoder, DeepGxP e altri set esterni, usa solo file accessibili e verificati. Non attribuire a un test i numeri degli articoli fino alla replica del protocollo corrispondente.

Per scaricare URL HTTPS espliciti usa un CSV con intestazione name,url,sha256 e python pn.py fetch --manifest percorso.csv. Per importare coppie già ottenute prepara TSV o CSV anche gzip con campioni sulle righe e simboli sulle colonne, prima colonna ID. I percorsi sotto sono relativi al JSON. Le righe vengono riallineate per ID, gli identificatori duplicati o non appaiati bloccano l'importazione. Fornisci facoltativamente aliases con un CSV source,symbol o transpose true per entrambe le matrici.

```json
[
  {"name":"study_train","role":"reference_train","platform":"TMT","tissue":"BREAST","protocol":"dream_breast","unit":"log","rna":"train_rna.tsv","protein":"train_protein.tsv"},
  {"name":"study_test","role":"reference_test","platform":"TMT","tissue":"BREAST","protocol":"dream_breast","unit":"log","rna":"test_rna.tsv","protein":"test_protein.tsv"}
]
```

Per un dataset simile, usa prepare --kind extra --extra percorso.json --data cartella_nuova per il solo test storico oppure prepare --kind local --extra percorso.json --data cartella_nuova per includere CCLE e le coorti cliniche. Per un pannello pubblicato diverso da CCLE personalizza panel nel piano e verifica esattamente il denominatore. L'importatore non deduce i fold ufficiali dai soli conteggi. La funzione Xu usa KFold a cinque partizioni con seed 1 e richiede ordine verificato. Il controllo delle sovrapposizioni prevale sulla replica di uno split non indipendente.

## 7 · Cosa includere nel repository e nel paper

Porta sotto controllo versione pn.py, prna_shared, le due nuove cartelle, i JSON dei piani, i test, i requisiti e gli script Slurm. Usa git status e seleziona i file esplicitamente. Tieni privati revision_runs, le credenziali, download_xgb_868190.py con il tuo account, gli archivi e le matrici. Verifica prima di pubblicare gli output aggregati.

Le due cartelle hanno README separati. Methods deve distinguere test storico 295/74, refit su 369, provenienza, politica per i mancanti, unità, pannello, split per donatore, trasformazioni per fold, soglia e controllo del pretraining. Results deve presentare copertura e sufficienza, differenze appaiate per coorte, sensibilità a scala e normalizzazione, più eventuali trasferimenti negativi. Non sostituire i risultati storici prima della verifica sul PC. Usa PDF o SVG con CSV di supporto. Per le box di una singola coorte passa --index con l'id in splits.csv, --norm, --cohort e --status. La conta è per proteine nella singola coorte, non per soggetti.

Il software va validato nell'ambiente finale. I test qui eseguiti includono un ambiente CPU Python 3.12 con librerie diverse dai pin 3.11 previsti per Bocconi. Il file evidence/pilot/environment_task0.json documenta le versioni. Non aspettarti uguaglianza bit per bit tra sistemi. Non esiste una garanzia di assenza di errori o bias. Un controllo automatico non certifica identità, potenziali effetti di lotto o indipendenza dei pazienti.
