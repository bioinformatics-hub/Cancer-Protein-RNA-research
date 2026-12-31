# 08 · Expansion

## Domanda primaria

A parità di modello e coorte di test, quanto cambia la frazione di proteine con PCC almeno 0,50 se aggiungiamo CCLE ai dati TMT clinici? Tenere distinti tre bracci. Il contrasto principale è misto meno clinico. Il braccio CCLE da solo indica il livello di trasferibilità dalle linee cellulari. Usare prima il piano 08_loco. Riportare la differenza in punti percentuali con la stessa importanza per ogni studio e mostrare anche tutti i punti individuali.

| Piano | Train | Test e scopo |
|---|---|---|
| 08_transfer_pilot | tre bracci, 6 target | collaudo di LOCO, LOTO e cambio piattaforma |
| 08_loco | CCLE, altre 11 TMT o somma | una TMT per volta, 12 studi |
| 08_tissue | rimozione dell'intero tessuto anche in CCLE | tutte le TMT del tessuto, ciascuna valutata separatamente |
| 08_platform | CCLE, 12 TMT cliniche o entrambe | 3 iTRAQ e 5 label-free, separatamente |
| 08_all | CCLE, altre 19 coorti o entrambe | trasferimento tra studi includendo tutte le piattaforme |
| 08_sensitivity | altre TMT, CCLE o entrambe | raw, scala corretta, robust, 10 e 20 bin, due versioni storiche |
| 08_integration | come LOCO | pooling bilanciato, pooling per osservazione, media dei modelli per fonte |
| 08_curve | sottocampioni di donatori | 5 ripetizioni per dimensione disponibile, ordine bilanciato per coorte |
| 08_cascade | LOCO con scelta interna | Linear, EN, XGB, astensione |
| 08_neural e 08_sct | LOCO | estensioni GPU, da eseguire dopo i controlli CPU |
| 08_fewshot | CCLE ± 10 o 20 donatori per coorte | test solo sui rimanenti, EN rifittato congiuntamente, minimo 8 valori per fonte |
| 08_confirm | CCLE, TMT, misto o tutte le coorti cliniche con CCLE | conferma separata su coorti con ruolo confirm |

### Come leggere il polmone

LOCO esclude LUNG2021. Restano LUNG_VAL e LUNG_2020_SMOKE. LOTO esclude tutte e tre insieme e le 77 linee con lineage LUNG. La coorte LUNG label-free resta fuori da entrambi i piani TMT. I conteggi prima della selezione dei tumori e del controllo donatori non sono numerosità finali. I fold interni non acquisiscono mai esempi esterni. Per la cascata il codice usa esclusioni interne per coorte quando sono disponibili almeno tre studi clinici, altrimenti GroupKFold per donatore. Lo split per tessuto non può rimuovere esposizioni del pretraining di un modello pubblicato.

### Metriche

Il pannello di riferimento è fissato sulle 5.113 proteine storiche CCLE. La misura primaria usa i target con almeno 30 donatori di test e variabilità osservata. Si aggregano le repliche per donatore nella medesima coorte e stato. Predizioni costanti, astensioni o mancanti non producono un successo. Il PCC resta NaN. Riportare anche PCC sui target definiti, copertura e intersezione comune. Il sottoinsieme storico 4.100 è definito dalla disponibilità del PCC e non dalla variabilità. Non condizionare il denominatore primario al successo di un modello.

Le proteine in training sono centrate e scalate separatamente per studio, usando solo il training. Le osservazioni mancanti non vengono trasformate in etichette zero. Il fit bilanciato divide il peso tra repliche dello stesso donatore e normalizza per studio e target. Questo non elimina ogni possibile confondimento da laboratorio o composizione cellulare. I risultati indicano ordinamento relativo e associazione fra campioni. Non confrontare MSE di piattaforme eterogenee senza una scala commensurabile.

Z è il riferimento prespecificato. Il ranking per campione usa midrank e gestisce i pareggi. I bin 10/20/50 derivano dai ranghi. L'interazione misura quanto il guadagno del braccio misto cambia rispetto a z. Il bootstrap appaiato ricampiona donatori con modelli fissi e studi fissi. I suoi intervalli descrivono il test condizionato ai fit. Non includono incertezza della selezione, variabilità di riaddestramento o nuovi studi. Controllare le dipendenze tra coorti, preregistrare i contrasti, trattare le altre analisi come esplorative e fissare il protocollo prima della conferma.
