# 07 · Benchmarks

Comandi, percorsi e dipendenze in [RUNBOOK_07_08.md](../RUNBOOK_07_08.md). I notebook sono viste dei dati prodotti dal codice in prna_shared. Le celle non addestrano modelli. Usare le cartelle di esecuzione per tenere separati i risultati.

| Piano in configs | Confronto | Condizioni |
|---|---|---|
| pilot | Linear, ElasticNet, XGBoost e cascata | 24 proteine, k 128, 40 alberi, prova tecnica |
| 07_ccle | 13 metodi CPU, più cascata | 295/74, z, richiede edges.csv |
| 07_transfer | Linear, EN, XGB | 369 CCLE verso ogni coorte clinica, nessun esempio di destinazione |
| 07_neural | MLP, encoder accoppiati, CNN | GPU, da zero, tre rappresentazioni RNA |
| 07_sct e 07_sct_transfer | checkpoint 10K, fine-tuning con encoder congelato | GPU, ordine dei target CCLE, rispettivamente sviluppo o intera CCLE |
| 07_xu e 07_xu_grouped | 5 fold entro coorte, fonti aggiuntive, CCLE | il primo rifiuta pazienti condivisi, il secondo modifica lo split |
| 07_published | train originale o aumentato, identico test | richiede ID e protocollo ufficiali importati, CPU e GPU |

## Cosa si sta confrontando

Le 18 varianti comprendono proxy del gene corrispondente, regressione lineare sullo stesso gene, Ridge, ElasticNet, random forest, XGBoost, quattro varianti di partner, due varianti Xu, una variante DREAM, MLP, due reti adattate e due versioni scTranslator. La cascata standard seleziona solo Linear, EN o XGB. I modelli pRNA qui sono nuovi fit a parametri fissi. I numeri v2 rimangono in una valutazione separata.

- CORUM e STRING a soglia 200 o 800 aggiungono al trascritto cognato i partner disponibili. random800 rimpiazza i vicini con controlli di pari numerosità cercando grado e media simili. Il matching è approssimativo e la media dopo z è poco informativa. Senza vicini il modello può ridursi al cognato.
- Xu usa selezione ACS e media di sei regressori con o senza contributo aggiuntivo del proxy. DREAM usa alberi per fonte, modello congiunto e regressione cognata, con solo RNA. Sono adattamenti. I risultati S4 rimangono separati finché identità, ordine, fold e metrica non coincidono.
- t2p e deep sono baselines ispirate rispettivamente a T2Pdecoder e DeepGxP. Gli encoder con allineamento contrastivo e la CNN per spettrometria di massa non replicano i pacchetti originali. Per una replica servono codice, versioni, pannelli, endpoint, pesi e split dei rispettivi articoli.
- scTranslator usa oggetti e dizionari locali di provenienza verificata dal ricercatore. La compatibilità del checkpoint deve essere testata sulla GPU. Le 46 epoche sono fissate dalla precedente analisi, senza nuova ricerca sul test. L'ordine del decoder originale e l'esposizione al pretraining rimangono limiti. Conservare separatamente il protocollo di Florian in 06. Il coseno su un intero profilo non è il PCC di una proteina tra pazienti.
- I confronti Xu, DREAM, glioma e altri benchmark pubblicati hanno valore diretto solo dopo replica documentata. Il supporto per split esterni non garantisce l'equivalenza con lo scoring ufficiale. Nessuna classifica contro valori di letteratura non allineati.
