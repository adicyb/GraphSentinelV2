# System Design Specification

**Status**: DRAFT v0.1  
**Purpose**: Detail data modeling, representation standards, graph construction, temporal window mechanics, and missing-modality handling policies.

---

## 1. Unified Event and Entity Concepts

To bridge diverse enterprise log structures without semantic distortion, GraphSentinel establishes canonical schemas centered on `EntityRef` and `SecurityEvent`.

### 1.1 Canonical Entity References (`EntityRef`)
Entities represent identifiable computational actors and endpoints:
- `USER`: Identity principals executing actions or authenticating across systems (e.g., `U1234@DOM1`).
- `HOST`: Computational machines, endpoints, or network nodes (e.g., `C1000`).
- `PROCESS`: Executable processes initiated on a host (e.g., `P123` or `powershell.exe`).
- `SERVICE`: Network listener, application service, or target port instance (e.g., `SERVICE_PORT_88` [where supported by data]).

### 1.2 Canonical `SecurityEvent` Model
A normalized record capturing interaction between entities across time:
```
SecurityEvent:
  event_id: str                 # Unique event identifier generated during ingestion
  timestamp: int                # Dataset-relative elapsed seconds
  modality: EventModality       # AUTH, FLOWS, PROC, REDTEAM
  source_entity: EntityRef      # Subject entity initiating action
  destination_entity: EntityRef # Target entity receiving action
  action_type: str              # Logged action (e.g., Logon, Connect, Start)
  attributes: dict[str, Any]    # Modality-specific metadata dictionary
  duration: int | None          # Session or flow duration in seconds
```

---

## 2. Core Telemetry Policies

### 2.1 Timestamp Policy: Dataset-Relative Seconds (NOT Unix Epoch)
- Telemetry timestamps in enterprise benchmark datasets (such as LANL) represent relative offsets in seconds from an arbitrary start point ($T_0 = 1$ or $0$).
- **Rule**: Timestamps must be preserved and parsed strictly as dataset-relative integers/floats.
- Coercing dataset timestamps into standard Unix epoch datetime objects (e.g., mapping $t=1$ to `1970-01-01 00:00:01 UTC`) is strictly forbidden, as it introduces false timezone offsets, daylight savings distortions, and invalid calendar assumptions.

### 2.2 Port-as-String Preservation Rule
- In raw network flow and authentication telemetry, port fields frequently contain alphanumeric identifiers, reserved tokens (e.g., `Port443`, `N443`, `?`), or anonymized string tags.
- **Rule**: Port numbers must always be stored, processed, and embedded as strings (e.g., `"443"`, `"N1024"`, `"DYNAMIC"`).
- Attempting to cast port fields to native integers is strictly prohibited. Non-numeric or missing port tokens must be preserved in their raw string form.

### 2.3 Start and End Time Boundary Preservation
- Network flow and remote desktop sessions span continuous time intervals characterized by a start time and duration.
- **Rule**: Both the initiation timestamp ($T_{start}$) and the active duration ($\Delta t$) must be explicitly tracked, defining the closed interval $[T_{start}, T_{start} + \Delta t]$.
- Collapsing extended flow sessions into single point-in-time instantaneous events causes artificial temporal clumping and obscures active concurrent network traversal.

---

## 3. Dynamic Heterogeneous Graph Design

GraphSentinel models network operations as an evolving heterogeneous graph $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$ parameterized by time window $t$:

### 3.1 Node Types ($\mathcal{V}$)
1. `USER`: Account identifiers with historical activity profiles and domain associations.
2. `HOST`: Workstations, servers, domain controllers, and gateway nodes.
3. `PROCESS`: Active process instances observed in endpoint process monitoring.
4. `SERVICE`: Target network services and ports (populated where telemetry supports).

### 3.2 Edge Types ($\mathcal{E}$)
1. `(USER, AUTHENTICATED_TO, HOST)`: Authentication sessions capturing logon type, authentication package, and success/failure orientation.
2. `(HOST, CONNECTED_TO, HOST)`: Network flow sessions capturing packet counts, byte volumes, and destination ports.
3. `(USER, EXECUTED, PROCESS)`: Process execution invocations tied to a specific user context.
4. `(HOST, EXECUTED, PROCESS)`: Process executions bound to a specific host machine.
5. `(HOST, CONNECTED_TO, SERVICE)`: Host connection to a designated service or listening port (where supported by data).
6. `(PROCESS, SPAWNED, PROCESS)`: Parent-child process execution hierarchy (only if source data supports parent-child relationships; not populated by default).

---

## 4. Temporal Windowing Mechanics

Dynamic graphs and behavioral feature aggregates are computed over sliding temporal windows:
- **Observation Window Duration ($W$)**: Configurable temporal span [TBD: selected by validation experiments].
- **Slide Step Size ($\Delta W$)**: Temporal stride for incremental window progression [TBD: selected by validation experiments].
- **Temporal Snapshot Construction**: For each snapshot interval $[t, t + W)$, all events occurring within the interval are aggregated into an active edge index with associated interaction counts and recency weights.

---

## 5. Missing-Modality Policy: Explicit Availability Masking

In realistic enterprise environments, telemetry streams are non-uniform: some hosts lack process execution logging, certain subnets lack network flow sensors, and transient network glitches cause dropped log batches.

### 5.1 Prohibition of Zero-Filling
- **Rule**: Never substitute zero vectors, synthetic default strings, or mean-imputed values for missing telemetry streams. Zero-filling falsely presents an unmonitored system as an inactive benign system, severely biasing model weights and distorting relational embeddings.

### 5.2 Explicit Mask Vector Specification
The framework enforces an explicit binary availability mask vector $\mathbf{m} \in \{0, 1\}^K$ across the $K$ telemetry modalities (e.g., $K=3$ for `[auth, flows, proc]`):
$$\mathbf{m} = [m_{auth}, m_{flows}, m_{proc}]$$
where $m_k = 1$ if modality $k$ was active and monitored during the observation window, and $m_k = 0$ otherwise.

Downstream fusion and graph layers incorporate $\mathbf{m}$ to dynamically re-normalize fusion weights across observed modalities:
$$S_{hybrid} = \frac{\sum_{k} m_k w_k S_k}{\sum_{k} m_k}$$
ensuring inference proceeds gracefully over available evidence without generating false anomalies from sensor absence.
