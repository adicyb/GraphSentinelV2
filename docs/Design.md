# System Design Specification

**Status**: Historical Phase 0–1 Data & Schema Design (Annotated for Phase 9.4 Alignment)  
**Purpose**: Preserve foundational data modeling rules (`EntityRef`, canonical events, dataset-relative timestamps, string-preserved ports) while clearly separating implemented authentication A10 mechanics from deferred multimodal design sections.

> [!IMPORTANT]
> **Implemented vs. Deferred Design Reality**
> - **Implemented:** Canonical `AuthEvent` (`src/graphsentinel/schema/events.py`), dataset-relative integer timestamps, string-preserved port handling, streaming `.txt.gz` parsers (`auth` active downstream; `flows`/`proc`/`dns` validation-only), and the A10 cumulative causal `USER`/`HOST` temporal graph (`R1`, `R2`, `R3`, and reverse relations) with pre-update `G_<t` queries (`src/graphsentinel/graph/`).
> - **Deferred / Superseded:** `PROCESS` and `SERVICE` graph nodes (Sections 1.1, 3.1–3.2), sliding-window `[t, t+W)` snapshot `[TBD]` parameters in Section 4 (superseded by cumulative pre-update causal state `G_<t` under `Decision_Log.md` `A10`), and Section 5 `S_hybrid` multimodal late fusion (`src/graphsentinel/fusion/__init__.py` remains a stub).

---

## 1. Unified Event and Entity Concepts

To bridge enterprise log structures cleanly without semantic distortion, GraphSentinel establishes canonical schemas centered on `EntityRef` and event models in `src/graphsentinel/schema/`.

### 1.1 Canonical Entity References (`EntityRef`)
- **Implemented in A10 Graphs:**
  - `USER`: Identity principals executing authentication events (e.g., `U1234@DOM1`).
  - `HOST`: Workstations, servers, and endpoints referenced in `src_computer` / `dst_computer` (e.g., `C1000`).
- **Deferred (Schema-Only / Not Integrated into GNN Graphs):**
  - `PROCESS`: Process execution identifiers (`proc` ingestion validated only).
  - `SERVICE`: Network service / destination port entities (`flows` ingestion validated only).

### 1.2 Canonical Event Model (`AuthEvent` Implemented; Generalized `SecurityEvent` Partially Deferred)
The implemented detection, graph, inference, and dashboard stack processes normalized authentication events (`AuthEvent`, plus generalized ingestion schema types) encapsulating:
```text
AuthEvent / Canonical Authentication Tuple:
  time: int               # Dataset-relative elapsed seconds (integer)
  src_user: str           # Source user identity
  dst_user: str           # Destination user identity
  src_computer: str       # Source host
  dst_computer: str       # Destination host
  auth_type: str          # Authentication package token (excluded from primary A10 inputs)
  logon_type: str         # Logon type token
  orientation: str        # LogOn, LogOff, TGS, TGT, etc. (LogOn scored by GNN)
  result: str             # Success / Fail
```

---

## 2. Core Telemetry Policies *(Implemented)*

### 2.1 Timestamp Policy: Dataset-Relative Seconds (NOT Unix Epoch)
- Telemetry timestamps in enterprise benchmark datasets (such as LANL) represent relative offsets in seconds from an arbitrary start point ($T_0 \ge 0$).
- **Rule**: Timestamps are preserved and processed strictly as dataset-relative integers/floats (`src/graphsentinel/utils/chronological.py`).
- Coercing dataset timestamps into Unix epoch calendar timestamps is strictly prohibited.

### 2.2 Port-as-String Preservation Rule
- In raw network flow and authentication telemetry, port fields frequently contain alphanumeric identifiers, reserved tokens (e.g., `Port443`, `N443`, `?`), or anonymized string tags.
- **Rule**: Port fields are parsed and preserved strictly as strings (`src/graphsentinel/ingestion/lanl/`). Casting arbitrary port identifiers to native integers is prohibited.

### 2.3 Start and End Time Boundary Preservation
- Network flow parsers retain start timestamp and duration metadata in ingestion validation (`src/graphsentinel/ingestion/lanl/flows.py`); downstream behavioral and GNN detection pipelines operate on timestamped `auth` events only.

---

## 3. Dynamic Heterogeneous Graph Design

### Realized A10 Node & Edge Topology *(Implemented for Authentication)*
Per established Decision **A10** (`docs/Decision_Log.md` §4), implemented graph learning and inference use two node types (`USER`, `HOST`) and six directed relations:
1. `R1`: `("user", "logon_to", "host")` (`src_user -> dst_computer`) and `R1_rev`: `("host", "logged_on_from", "user")`
2. `R2`: `("user", "originates_at", "host")` (`src_user -> src_computer`) and `R2_rev`: `("host", "origin_of", "user")`
3. `R3`: `("host", "communicates_with", "host")` (`src_computer -> dst_computer`) and `R3_rev`: `("host", "received_from", "host")`

Each edge stores causal pre-update historical attributes `(recurrence_count, first_seen_time, last_seen_time, log_interval)` queried strictly as-of $t' < t$.

### Historical Draft Graph Extensions *(Deferred — Not Implemented)*
The initial Phase 0–1 draft also envisioned multi-stream edges incorporating process and flow entities:
- `(USER, EXECUTED, PROCESS)`, `(HOST, EXECUTED, PROCESS)`, `(HOST, CONNECTED_TO, SERVICE)`, `(PROCESS, SPAWNED, PROCESS)`.
These `PROCESS` and `SERVICE` graph extensions remain **deferred**.

---

## 4. Temporal Mechanics *(Historical Window Draft Superseded by A10 Cumulative Causality)*

- **Original Phase 0–1 Draft Concept:** Parameterized sliding-window snapshot duration $W$ and stride $\Delta W$ (formerly marked `[TBD]` pending validation).
- **Realized Implementation (Decision A10, `Decision_Log.md` §4.4):** Cumulative causal graph state $G_{<t}$ with **atomic timestamp-batch scoring**: all events at timestamp $t$ are scored simultaneously against $G_{<t}$, edge attributes are computed strictly from $t' < t$, and graph updates commit only post-scoring (`TemporalGraphTracker`, `HeteroNeighborSampler`). Separate sliding-window truncation sensitivity was deferred.

---

## 5. Missing-Modality Policy & Late Fusion *(Deferred Historical Design — Not Implemented)*

> **Status:** `src/graphsentinel/fusion/__init__.py` is an unimplemented stub. None of the evaluated detectors use `flows` or `proc` streams or compute $S_{\text{hybrid}}$ fusion scores.

The initial Phase 0 design specified that if future multimodal extensions ingest intermittent `flows` and `proc` streams alongside `auth`, missing channels should never be zero-filled; instead an availability mask $\mathbf{m} = [m_{\text{auth}}, m_{\text{flows}}, m_{\text{proc}}] \in \{0, 1\}^3$ would re-normalize multimodal weights:
$$S_{\text{hybrid}} = \frac{\sum_{k} m_k w_k S_k}{\sum_{k} m_k}.$$
This fusion formulation remains preserved strictly as a **historical / deferred design reference**.
