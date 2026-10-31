# Dataset Provenance: LANL Comprehensive Multi-Source Cyber-Security Events

## 1. Source and Acquisition Information

- **Dataset Title**: Comprehensive, Multi-Source Cyber-Security Events
- **Source URL**: [https://csr.lanl.gov/data/cyber1/](https://csr.lanl.gov/data/cyber1/)
- **Publishing Institution**: Los Alamos National Laboratory (LANL), Cyber Security Research
- **Acquisition Date**: October 29, 2026 (timestamp of raw archive files in `data/raw/lanl/`)
- **Storage Location**: `data/raw/lanl/`
- **File Permissions**: Read-only (`chmod a-w *.gz`, mode `-r--r--r--`)

---

## 2. File Manifest, Sizes, and SHA-256 Checksums

The following values were read directly from [`data/raw/lanl/SHA256SUMS.txt`](<project-root>/data/raw/lanl/SHA256SUMS.txt) and filesystem metadata:

| Filename | Size (Bytes) | Size (Human) | SHA-256 Checksum |
| :--- | :--- | :--- | :--- |
| `auth.txt.gz` | `7,626,505,158` | ~7.10 GiB (7.63 GB) | `9c6b0cc261b0edd19324f6fd1839743224938a7f644ed202ca70bd70a89bf672` |
| `dns.txt.gz` | `185,104,940` | ~176.53 MiB (185.10 MB) | `3e1cb718baa6be7af7bd376324285be45d99ee2563d22bc4abf023572120cab9` |
| `flows.txt.gz` | `1,083,479,090` | ~1.01 GiB (1.08 GB) | `60e0cfeae74f820e7dad42a06291941bd329b547439f12705435927278082f98` |
| `proc.txt.gz` | `2,358,611,874` | ~2.20 GiB (2.36 GB) | `af82f47ebf3ffc6dc392a01f890caa6157a5c7581a2cf0b1821801347f293ae4` |
| `redteam.txt.gz` | `4,846` | ~4.73 KiB (4.85 KB) | `606635837c684ad11e464075ecf97bc5df325ff7d7f64614d2d8c8af18051669` |

**Total Compressed Archive Size**: `11,253,705,908` bytes (~11.25 GB / 10.48 GiB).

---

## 3. Archive Integrity Verification

During environment and dataset onboarding on October 29, 2026, all five compressed archives underwent non-destructive decompression integrity verification using `gzip -t`:

- `auth.txt.gz`: **OK**
- `dns.txt.gz`: **OK**
- `flows.txt.gz`: **OK**
- `proc.txt.gz`: **OK**
- `redteam.txt.gz`: **OK**

All archives are verified uncorrupted and intact.

---

## 4. Licensing and Citations

### License
As published by Los Alamos National Laboratory on the dataset portal ([CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/)):
> *"To the extent possible under law, Los Alamos National Laboratory has waived all copyright and related or neighboring rights to Comprehensive, Multi-Source Cyber-Security Events. This work is published from: United States."*

### Approvals
> *"This data set and associated research have been approved by the LANL Human Subject Research Review Board under approval LANL 14-07 X and has been approved for public release under approval LA-UR-15-23810."*

### Requested Citations
When utilizing this dataset in research publications, LANL requests citation of the companion paper and dataset DOI:

**Conference Publication Citation:**
```bibtex
@InProceedings{akent-2015-enterprise-data,
   author = {Alexander D. Kent},
   title = {{Cybersecurity Data Sources for Dynamic Network Research}},
   year = 2015,
   booktitle = {Dynamic Networks in Cybersecurity},
   month = jun,
   publisher = {Imperial College Press}
}
```
> A. D. Kent, *"Cybersecurity Data Sources for Dynamic Network Research,"* in Dynamic Networks in Cybersecurity, Imperial College Press, 2015.

**Dataset Citation:**
```bibtex
@Misc{kent-2015-cyberdata1,
  author = {Alexander D. Kent},
  title = {{Comprehensive, Multi-Source Cyber-Security Events}},
  year = {2015},
  howpublished = {Los Alamos National Laboratory},
  doi = {10.17021/1179829}
}
```
> A. D. Kent, *"Comprehensive, Multi-Source Cyber-Security Events,"* Los Alamos National Laboratory, http://dx.doi.org/10.17021/1179829, 2015.

---

## 5. Aggregate Statistics as Published by LANL

The LANL dataset documentation lists the following global network characteristics for the overall 58-day collection:
- **Duration**: 58 consecutive days
- **Compressed Storage**: Approximately 12 gigabytes across 5 data files
- **Total Network Events**: 1,648,275,307 events
- **Users**: 12,425 unique users
- **Computers**: 17,684 unique computers
- **Processes**: 62,974 unique processes
- **Red Team Events**: 749 events

---

## 6. Verified by Us (Full-File Pass)

Exhaustive streaming validation passes were executed across the entirety of all raw LANL files. Every single record was decoded, parsed, and checked for field counts, data types, and chronological sortedness.

### Per-Source Verification Summary

| Source File | Lines Read | Parsed Valid | Invalid | Time Range (seconds) | Day Span | Time-Sorted | Out-of-Order | Source Validation Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `auth.txt.gz` | 1,051,430,459 | 1,051,430,459 | 0 | [1, 5,011,199] | Days 0–57 | `True` | 0 | `artifacts/validation_full/auth_validation_report.json` |
| `flows.txt.gz` | 129,977,412 | 129,977,412 | 0 | [1, 3,126,928] | Days 0–36 | `True` | 0 | `artifacts/validation_full/flows_validation_report.json` |
| `proc.txt.gz` | 426,045,096 | 426,045,096 | 0 | [1, 5,011,199] | Days 0–57 | `True` | 0 | `artifacts/validation_full/proc_validation_report.json` |
| `dns.txt.gz` | 40,821,591 | 40,821,591 | 0 | [2, 5,011,199] | Days 0–57 | `True` | 0 | `artifacts/validation_full/dns_validation_report.json` |
| `redteam.txt.gz` | 749 | 749 | 0 | [150,885, 2,557,047] | Days 1–29 | `True` | 0 | local report (not tracked); regenerate with scripts/inspect_redteam.py |

### Reconciliation with Published LANL Total

The sum of all records across the four telemetry sources plus the 749 Red Team compromise events equals:
$$\text{Total} = 1{,}051{,}430{,}459 + 129{,}977{,}412 + 426{,}045{,}096 + 40{,}821{,}591 + 749 = 1{,}648{,}275{,}307$$
This matches LANL's published total network events count of **1,648,275,307** exactly (zero discrepancy).

### Per-Day Event Counts for Network Flows (`flows.txt.gz`)

The table below shows the complete per-day distribution for all 129,977,412 network flow events:

| Day Index | Time Range (seconds) | Event Count | Cumulative Count | Cumulative Share (%) |
| :--- | :--- | :--- | :--- | :--- |
| Day 0 | [0 - 86,399] | 8,366,186 | 8,366,186 | 6.44% |
| Day 1 | [86,400 - 172,799] | 10,189,306 | 18,555,492 | 14.28% |
| Day 2 | [172,800 - 259,199] | 8,418,328 | 26,973,820 | 20.75% |
| Day 3 | [259,200 - 345,599] | 6,471,309 | 33,445,129 | 25.73% |
| Day 4 | [345,600 - 431,999] | 7,198,198 | 40,643,327 | 31.27% |
| Day 5 | [432,000 - 518,399] | 11,143,780 | 51,787,107 | 39.84% |
| Day 6 | [518,400 - 604,799] | 11,160,203 | 62,947,310 | 48.43% |
| Day 7 | [604,800 - 691,199] | 7,714,775 | 70,662,085 | 54.36% |
| Day 8 | [691,200 - 777,599] | 7,854,993 | 78,517,078 | 60.41% |
| Day 9 | [777,600 - 863,999] | 7,727,302 | 86,244,380 | 66.35% |
| Day 10 | [864,000 - 950,399] | 5,392,157 | 91,636,537 | 70.50% |
| Day 11 | [950,400 - 1,036,799] | 5,954,083 | 97,590,620 | 75.08% |
| Day 12 | [1,036,800 - 1,123,199] | 9,265,182 | 106,855,802 | 82.21% |
| Day 13 | [1,123,200 - 1,209,599] | 7,705,106 | 114,560,908 | 88.14% |
| Day 14 | [1,209,600 - 1,295,999] | 5,399,664 | 119,960,572 | 92.29% |
| Day 15 | [1,296,000 - 1,382,399] | 1,324,104 | 121,284,676 | 93.31% |
| Day 16 | [1,382,400 - 1,468,799] | 1,226,247 | 122,510,923 | 94.26% |
| Day 17 | [1,468,800 - 1,555,199] | 980,936 | 123,491,859 | 95.01% |
| Day 18 | [1,555,200 - 1,641,599] | 1,028,706 | 124,520,565 | 95.80% |
| Day 19 | [1,641,600 - 1,727,999] | 1,101,056 | 125,621,621 | 96.65% |
| Day 20 | [1,728,000 - 1,814,399] | 1,300,433 | 126,922,054 | 97.65% |
| Day 21 | [1,814,400 - 1,900,799] | 1,362,912 | 128,284,966 | 98.70% |
| Day 22 | [1,900,800 - 1,987,199] | 1,359,519 | 129,644,485 | 99.74% |
| Day 23 | [1,987,200 - 2,073,599] | 188,881 | 129,833,366 | 99.89% |
| Days 24–25 | [2,073,600 - 2,246,399] | 0 | 129,833,366 | 99.89% |
| Day 26 | [2,246,400 - 2,332,799] | 34,917 | 129,868,283 | 99.92% |
| Day 27 | [2,332,800 - 2,419,199] | 55,875 | 129,924,158 | 99.96% |
| Day 28 | [2,419,200 - 2,505,599] | 44,102 | 129,968,260 | 99.99% |
| Day 29 | [2,505,600 - 2,591,999] | 9,150 | 129,977,410 | 100.00% |
| Days 30–35 | [2,592,000 - 3,110,399] | 0 | 129,977,410 | 100.00% |
| Day 36 | [3,110,400 - 3,196,799] | 2 | 129,977,412 | 100.00% |
| Days 37–57 | [3,196,800 - 5,011,199] | 0 | 129,977,412 | 100.00% |

*(Note: Complete per-day event count arrays for `auth` and `proc` across all 58 days are stored in `artifacts/validation_full/auth_validation_report.json` and `artifacts/validation_full/proc_validation_report.json`).*

### Flow Availability

From the flows per-day counts:
- **Dense Days (Days 0 to 14)**: Flow volume ranges from 5,392,157 to 11,160,203 events per day, accounting for **119,960,572 events (92.29%)** of all flows in the dataset.
- **Sparse Days (Days 15 to 29)**: Flow volume drops to between 9,150 and 1,362,912 events per day (with Days 24 and 25 recording zero flow events), accounting for **10,016,838 events (7.71%)** of all flows.
- **Effectively None Afterward (Days 30 to 57)**: Zero flow events occur across Days 30 through 57, with the exception of exactly **2 stray records** on Day 36 at timestamp $t = 3{,}126{,}928$ seconds.

---

## 7. Not Yet Verified

The following global aspect has not yet been verified through exhaustive pipeline ingestion and remains open:
- **Global Distinct Entity Counts**: LANL documentation lists 12,425 unique users, 17,684 unique computers, and 62,974 unique processes across the combined dataset. Deduplicating and counting distinct entity sets globally across all 1.65 billion uncompressed lines requires a dedicated indexing pass.
