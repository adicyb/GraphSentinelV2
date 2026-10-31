# Data Dictionary

**Status**: Verified / Authoritative  
**Purpose**: Document the field schemas, record structures, data types, and semantics for raw telemetry and ground truth streams (auth, flows, proc, dns, redteam) from the Los Alamos National Laboratory (LANL) dataset, incorporating empirical facts verified across the full dataset passes.

---

## 1. Overview and Temporal Semantics

All record formats represent comma-delimited text streams.

- **Time Semantics**: All timestamps represent dataset-relative elapsed seconds from the start of data collection ($t \ge 0$), **not Unix epoch timestamps**.
- **Day Indexing**: The day index is computed as $\text{floor}(t / 86400)$, 0-based. The 58 collection days span day indices **0 to 57** ($t \in [1, 5011199]$).
- **Port Semantics**: Port fields in network flow records must be preserved strictly as strings (e.g., `"389"`, `"N10451"`), never coerced to integers.
- **Missing Value Indicator**: The token `"?"` is a legitimate, explicit missing/unknown value indicator in LANL telemetry. It is preserved verbatim and never converted to null, empty string, or an error.

---

## 2. Authentication Events (`auth`)

**Record Format** (9 fields):  
`time,source_user,destination_user,source_computer,destination_computer,authentication_type,logon_type,orientation,result`

**Telemetry Scale**: 1,051,430,459 lines read, 1,051,430,459 parsed, 0 invalid (verified in `artifacts/validation_full/auth_validation_report.json`).

| Field Name | Type | Description | Verified Fact & Citation |
| :--- | :--- | :--- | :--- |
| `time` | Integer | Elapsed seconds from start of dataset collection. | Range $[1, 5011199]$ seconds (day indices 0 to 57). Monotonically non-decreasing; 0 out-of-order records. (`auth_validation_report.json`) |
| `source_user` | String | User identity account initiating authentication (e.g., `U123@DOM1`). | Preserved verbatim without lowercasing or whitespace stripping. (`auth_validation_report.json`) |
| `destination_user` | String | User identity account targeted on the destination machine. | Preserved verbatim without lowercasing or whitespace stripping. (`auth_validation_report.json`) |
| `source_computer` | String | Host machine initiating the authentication request (e.g., `C1234`). | Preserved verbatim. (`auth_validation_report.json`) |
| `destination_computer` | String | Host machine receiving the authentication request (e.g., `C5678`). | Preserved verbatim. (`auth_validation_report.json`) |
| `authentication_type` | String | Authentication package or protocol used. | 29 observed string values. `"?"` is a real value (583,350,819 occurrences) preserved verbatim. Top packages: `?` (583,350,819), `Kerberos` (362,830,725), `Negotiate` (55,047,638), `NTLM` (49,341,300), `MICROSOFT_AUTHENTICATION_PACKAGE_V1_0` (746,676). Contains truncated variants (e.g., `MICROSOFT_AUTHENTICATION_PACKAG`: 22,483; `MICROSOFT_AUTHENTICATION_PACKAGE_V1_`: 20,747; `MICROSOFT_AUTHENTICATION_PACKAGE`: 17,198; etc.) kept verbatim. (`auth_validation_report.json`) |
| `logon_type` | String | Windows logon type numeric code or string representation. | 10 observed string values. `"?"` is a real value (147,250,039 occurrences) preserved verbatim. Observed values: `Network` (845,706,092), `?` (147,250,039), `Service` (48,894,653), `Unlock` (3,969,891), `Interactive` (2,052,831), `Batch` (1,789,374), `NewCredentials` (1,113,888), `NetworkCleartext` (391,055), `RemoteInteractive` (153,611), `CachedInteractive` (109,025). (`auth_validation_report.json`) |
| `orientation` | String | Authentication direction or mechanism. | Exactly 7 observed values: `LogOn` (468,170,253), `LogOff` (436,100,783), `TGS` (99,003,278), `TGT` (38,390,589), `AuthMap` (9,571,401), `ScreenLock` (99,556), `ScreenUnlock` (94,599). (`auth_validation_report.json`) |
| `result` | String | Outcome of the authentication attempt. | Exactly 2 observed values: `Success` (1,038,590,151), `Fail` (12,840,308). (`auth_validation_report.json`) |

---

## 3. Network Flow Records (`flows`)

**Record Format** (9 fields):  
`time,duration,source_computer,source_port,destination_computer,destination_port,protocol,packet_count,byte_count`

**Telemetry Scale**: 129,977,412 lines read, 129,977,412 parsed, 0 invalid (verified in `artifacts/validation_full/flows_validation_report.json`).

| Field Name | Type | Description | Verified Fact & Citation |
| :--- | :--- | :--- | :--- |
| `time` | Integer | Elapsed seconds marking start of flow session. | Range $[1, 3126928]$ seconds (Day 0 to Day 36). Monotonically non-decreasing; 0 out-of-order records. (`flows_validation_report.json`) |
| `duration` | Integer | Duration of the network connection session in seconds. | Base-10 non-negative integer. (`flows_validation_report.json`) |
| `source_computer` | String | Originating host machine identifier (e.g., `C1000`). | Preserved verbatim. (`flows_validation_report.json`) |
| `source_port` | String | Source port identifier. | Preserved strictly as string (e.g., `"389"`, `"N10451"`). May contain non-numeric prefixed tokens. (`flows_validation_report.json`) |
| `destination_computer` | String | Destination host machine identifier (e.g., `C2000`). | Preserved verbatim. (`flows_validation_report.json`) |
| `destination_port` | String | Destination port identifier. | Preserved strictly as string (e.g., `"389"`, `"N10451"`). (`flows_validation_report.json`) |
| `protocol` | Integer | Transport protocol number. | Exactly 4 distinct protocol values observed: `6` (TCP, 116,550,579), `17` (UDP, 10,104,702), `1` (ICMP, 3,321,625), `41` (IPv6 encapsulation, 506). (`flows_validation_report.json`) |
| `packet_count` | Integer | Total count of network packets transmitted during flow session. | Base-10 non-negative integer. (`flows_validation_report.json`) |
| `byte_count` | Integer | Total count of raw data bytes transmitted during flow session. | Base-10 non-negative integer. (`flows_validation_report.json`) |

---

## 4. Process Events (`proc`)

**Record Format** (5 fields):  
`time,user,computer,process,event_type`

**Telemetry Scale**: 426,045,096 lines read, 426,045,096 parsed, 0 invalid (verified in `artifacts/validation_full/proc_validation_report.json`).

| Field Name | Type | Description | Verified Fact & Citation |
| :--- | :--- | :--- | :--- |
| `time` | Integer | Elapsed seconds marking occurrence of process event. | Range $[1, 5011199]$ seconds (day indices 0 to 57). Monotonically non-decreasing; 0 out-of-order records. (`proc_validation_report.json`) |
| `user` | String | User identity account executing or owning the process. | Preserved verbatim. (`proc_validation_report.json`) |
| `computer` | String | Host endpoint machine on which the process was executed (e.g., `C1000`). | Preserved verbatim. (`proc_validation_report.json`) |
| `process` | String | Process name / executable token (e.g., `P16`). | Process NAME, not a numeric PID. **Note**: There is NO parent process field in LANL telemetry; therefore `SPAWNED` edges cannot be constructed. (`proc_validation_report.json`) |
| `event_type` | String | Process lifecycle event type. | Exactly 2 distinct observed values: `Start` (335,842,571) and `End` (90,202,525). Kept distinct, never merged or normalized. (`proc_validation_report.json`) |

---

## 5. DNS Resolution Events (`dns`)

**Record Format** (3 fields):  
`time,source_computer,resolved_computer`

**Telemetry Scale**: 40,821,591 lines read, 40,821,591 parsed, 0 invalid (verified in `artifacts/validation_full/dns_validation_report.json`).

| Field Name | Type | Description | Verified Fact & Citation |
| :--- | :--- | :--- | :--- |
| `time` | Integer | Elapsed seconds marking DNS lookup event. | Range $[2, 5011199]$ seconds (day indices 0 to 57). Monotonically non-decreasing; 0 out-of-order records. (`dns_validation_report.json`) |
| `source_computer` | String | Host machine issuing the DNS resolution request. | Preserved verbatim. (`dns_validation_report.json`) |
| `resolved_computer` | String | Target computer host resolved by DNS. | Preserved verbatim. (`dns_validation_report.json`) |

---

## 6. Red Team Ground Truth Events (`redteam`)

**Record Format** (4 fields):  
`time,user,source_computer,destination_computer`

**Ground Truth Scale**: 749 total lines read, 0 malformed, 34 exact duplicate rows, 715 unique keys (verified in local report (not tracked); regenerate with scripts/inspect_redteam.py).

| Field Name | Type | Description | Verified Fact & Citation |
| :--- | :--- | :--- | :--- |
| `time` | Integer | Elapsed seconds marking known Red Team lateral compromise activity. | Range $[150885, 2557047]$ seconds (Day 1.75 to Day 29.60). Monotonically non-decreasing; 0 out-of-order records. (local report (not tracked); regenerate with scripts/inspect_redteam.py) |
| `user` | String | Compromised or utilized account identity during compromise. | 104 distinct user accounts. (local report (not tracked); regenerate with scripts/inspect_redteam.py) |
| `source_computer` | String | Originating host machine used by the Red Team. | Exactly 4 distinct source hosts (`C17693`: 683, `C19932`: 19, `C22409`: 10, `C18025`: 3). `C17693` accounts for 95.52% of events. (local report (not tracked); regenerate with scripts/inspect_redteam.py) |
| `destination_computer` | String | Target host machine compromised or accessed during traversal. | 301 distinct destination computers; 0 self-loops (`src == dst`). (local report (not tracked); regenerate with scripts/inspect_redteam.py) |

> [!IMPORTANT]
> **Ground Truth Usage Policy**: Red Team annotations represent sparse, partial ground truth and are strictly isolated to the evaluation tier. They are **never** used during preprocessing, tabular feature extraction, dynamic graph construction, or model training.
