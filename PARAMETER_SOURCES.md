# Where every model number comes from (JIM revision, Option A)

Rule: every number is either (S) taken from a cited source, (D) SoliTek data as reported in the submitted paper,
(F) fitted by our own code from a cited source's data, or (X) a scenario value that is NOT known and is therefore
swept over a range in the experiments and labelled as such in the paper.

| Quantity | Value used | Type | Source / how obtained |
| --- | --- | --- | --- |
| Baseline recipe: 155 C set temperature, 15 min hold, 26 min cycle | 155 C, 15 min, 26 min | D | SoliTek production data in submitted paper (Sec. 1, Table 2) |
| Validated operating window | T 152-158 C, hold 13-17 min | D | Submitted paper Sec. 2.1 (SoliTek) |
| POE gelation times 125-150 C | 1559, 945, 582, 297, 177, 111 s | S | Wallner et al., Polymers 14(7):1441 (2022), Table 2, doi:10.3390/polym14071441 |
| POE time to 95% crosslinking progress, 125-150 C | 6320, 4120, 2975, 2040, 1240, 875 s | S | same, Table 2 |
| Activation energy from gelation times | 151.3 +/- 3.9 kJ/mol (R2 = 0.997) | F | our Arrhenius fit of Wallner Table 2; Wallner abstract reports about 155 kJ/mol |
| Activation energy for 95% crosslinking | 110.9 +/- 3.4 kJ/mol (R2 = 0.996) | F | our Arrhenius fit of Wallner Table 2 (t95 column) |
| Extrapolated POE t95 at 155 / 158 C | 616 s / 496 s | F | same fit, extrapolated 5-8 C beyond the data (stated as a limitation) |
| POE crosslinking offset temperature (DMA, 3 K/min) | 162 C | S | Wallner 2022, Table 1 |
| Typical peroxide lamination temperature | about 150 C | S | Wallner 2022, Introduction |
| Lot-to-lot variation of cure speed | swept 0-30% (coefficient of variation) | X | no published value found; to be calibrated with SoliTek data (requested from Tadas) |
| Temperature spread inside a module at end of heating | 2.2 C (max, 6 thermocouples) | S | Sraisth et al., EPJ Photovoltaics 16, 26 (2025), Sect. 3.3, doi:10.1051/epjpv/2025014 |
| Laminator temperature tolerance criterion | +/- 2 C | S | same (tolerance of +/-2 C used for plate/module uniformity) |
| Thermocouple accuracy (type K, class 1) | +/- 1.5 C (taken as 2 sigma) | S | IEC 60584-1 tolerance class 1 |
| Heating rate | 8 C/min | D | Submitted paper baseline |
| Platen drift step per batch | swept 0-0.2 C | X | not published; swept |
| Lot QC measurement error of cure speed | swept 0-10% | X | not published; swept |
