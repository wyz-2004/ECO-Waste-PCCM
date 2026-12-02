# External data inputs

The final source update contains no new raw-data copy. Obtain the original data from the publishers identified in the manuscript and follow their current access and reuse terms. The project MIT license covers project software, not these datasets.

The city workbook already present in the public repository at commit `51fdb706072ec72114d1143aa57e78cfd540712a` has Git blob SHA-1 `9b59d64e7f8726b1495f17f7605977dc6d32f505` and size 1,170,573 bytes. Independently hashing the local paper input with the Git blob header produces the same value; the two files are byte-identical. The code update leaves this pre-existing binary unchanged.

| Input | Expected path for archived runners | Notes |
|---|---|---|
| World Bank What a Waste 3.0 city workbook and codebook | `data/raw/What_a_Waste_3.0_CITY_Dataset_&_Codebook.xlsx` | The minimal wrapper also accepts a different location through `--input`. The archived local source SHA-256 is `e714edabb34808985539a368b30638216326a08ae211898a63f16614374e6fc9`. |
| Defra/WasteDataFlow publisher CSVs | `data/raw/defra_wastedataflow/*.csv` | The exact archival adapter expects the sealed 2019–2023 construction and its input hashes. |
| CEADs sectoral carbon workbook | `data/raw/ceads/ceads_sectoral_carbon_1997_2022.xlsx` | Original publisher data; final adapter aligns source sector labels and removes blank labels. |
| CEADs sectoral energy workbook | `data/raw/ceads/ceads_sectoral_energy_1997_2022.xlsx` | Original publisher data; carbon/energy quantities retain native physical units. |

Full fitted masks, per-split predictions, transforms and independent comparison exports are separate frozen research records. They are needed by the exact archival comparison and verification commands. The source update is not a substitute for those records.
