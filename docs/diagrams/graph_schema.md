# Graph Schema Diagram

This diagram illustrates GraphSentinel's **implemented Decision A10 authentication graph schema** (`USER` and `HOST` node types with six directed relation-specific channels `R1`, `R2`, `R3`, `R1_rev`, `R2_rev`, `R3_rev` and 4D causal edge attributes `(recurrence_count, first_seen_time, last_seen_time, log_interval)` queried strictly pre-update at $t' < t$). Historical Phase 0–1 `PROCESS` and `SERVICE` entities and edges remain **deferred and unimplemented**.

```mermaid
classDiagram
    class USER["USER (Active A10)"] {
        +string entity_id
        +float4 structural_features
    }
    class HOST["HOST (Active A10)"] {
        +string entity_id
        +float4 structural_features
    }
    class PROCESS["PROCESS (Deferred - Not Implemented)"] {
        +string process_name
    }
    class SERVICE["SERVICE (Deferred - Not Implemented)"] {
        +string service_name
        +string port_id
    }

    USER --> HOST : R1 logon_to (dst_computer) / R2 originates_at (src_computer)
    HOST --> USER : R1_rev logged_on_from / R2_rev origin_of
    HOST --> HOST : R3 communicates_with / R3_rev received_from
    USER ..> PROCESS : EXECUTED (deferred)
    HOST ..> PROCESS : EXECUTED (deferred)
    HOST ..> SERVICE : CONNECTED_TO (deferred)
```
