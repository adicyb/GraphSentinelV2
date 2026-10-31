# Graph Schema Diagram

This diagram defines the heterogeneous entity and relation graph schema utilized by GraphSentinel. Nodes represent computational and identity entities, while directed edges represent security interactions observed across authentication, network flows, and process telemetry streams. Note that `SPAWNED` edges are populated only if source data explicitly supports parent-child process relationships (not populated by default), and `SERVICE` nodes are included only where supported by telemetry data.

```mermaid
classDiagram
    class USER {
        +string user_id
        +string domain
    }
    class HOST {
        +string host_id
        +string ip_address
    }
    class PROCESS {
        +string process_name
        +int process_id
    }
    class SERVICE["SERVICE (where supported by data)"] {
        +string service_name
        +string port_id
    }

    USER --> HOST : AUTHENTICATED_TO
    HOST --> HOST : CONNECTED_TO
    USER --> PROCESS : EXECUTED
    HOST --> PROCESS : EXECUTED
    HOST --> SERVICE : CONNECTED_TO
    PROCESS --> PROCESS : SPAWNED (only if parent-child supported; not default)
```
