# Data

## `raw/freMTPL2freq.parquet`

French motor third-party liability portfolio `freMTPL2freq`: 678,007 policies, 14 columns
(`IDpol`, `Exposure`, `Area`, `VehPower`, `VehAge`, `DrivAge`, `BonusMalus`, `VehBrand`, `VehGas`,
`Density`, `Region`, `ClaimTotal`, `ClaimNb`, `LearnTest`).

- **Origin.** The data set is distributed with the R package CASdatasets (Dutang and Charpentier;
  version 1.2-1 read on 2026-11-22, DOI [10.57745/P0KHAG](https://doi.org/10.57745/P0KHAG)). The file
  used here is the parquet version of the *AI Tools for Actuaries* course material (Wüthrich et al.),
  which adds the column `LearnTest`: the fixed learn / test split of Wüthrich and Merz (2023,
  *Statistical Foundations of Actuarial Learning and its Applications*, Springer).
- **License.** CASdatasets is distributed under the GNU General Public License, version 2 or later
  (`GPL (>= 2)` in the package DESCRIPTION). The data file keeps this license; it is not covered by
  the MIT license of the code of this repository. If you use the data, cite CASdatasets:
  Dutang, C. and Charpentier, A. CASdatasets: Insurance datasets, R package version 1.2-1,
  doi:10.57745/P0KHAG.
- **Checksum.** SHA-256 `b8ddbfa264865593cb64a30316fa8a7d9e9883609fe21590ac172190c9d236ec`.
  `notebooks/00_data.ipynb` checks it before any preparation (`data.sha256` in `config.yaml`; set it
  to `null` to run the code on another version of the data, which gives other results).

The file is never modified: every transformation is done by `notebooks/00_data.ipynb`.

## `processed/`

Written by `notebooks/00_data.ipynb` (not versioned): `{train,val,test}.parquet` (common feature
set: GAM, FNN, CANN network, KANs), `{train,val,test}_glm.parquet` (actuarial feature set: GLMs) and
`metadata.json` (checksum of the raw file, feature columns, level order of the categorical codes,
scaler parameters, set sizes). Every file holds `IDpol`, the features, `ClaimNb` (target) and
`Exposure` (offset), with the same rows in the same order for both feature sets.

| Set | Policies | Exposure (years) | Claims | Frequency |
|---|---:|---:|---:|---:|
| train | 549,185 | 290,037 | 21,357 | 0.0736 |
| validation | 61,021 | 32,355 | 2,381 | 0.0736 |
| test | 67,801 | 35,967 | 2,645 | 0.0735 |
