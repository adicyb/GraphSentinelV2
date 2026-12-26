# GraphSentinel — Phase 3.3: GNN Architecture and Implementation Design Specification

**Document Version**: 1.0.0  
**Phase**: Phase 3, Step 3.3.0 (Historical Architecture Design Specification — Realized Under A10/D4)  
**Status**: Historical Specification (Implemented in `models/{graphsage,gat,gnn_base}.py`; Training Paused After GATv2 Epoch 2)  
**Realization Notes**: Preserves the original Phase 3.3 mathematical design. Production runs configured in `configs/{graphsage,gat}_train.yaml` use `batch_size=128`, `gradient_accumulation_steps=4`, `use_amp=false`, and evaluate Validation checkpoints on **`Recall@K` (`50, 100, 500, 1000`) + `MRR` selected by `recall_at_100`** (PR-AUC is **not** evaluated per `docs/Evaluation_Protocol.md` §7.1).  
**Authoritative Baselines**:
- Architectural Decision A10 (`docs/Decision_Log.md`)
- Methodological Decision D4 (`docs/Evaluation_Protocol.md`)
- Technical Specification Revision 10
- Accepted Step 3.1, Step 3.2.0, Step 3.2.1, Step 3.2.2, Step 3.2.3 Foundations

---

## 1. Executive Summary & Objective

This document defines the formal technical architecture for two comparable heterogeneous Graph Neural Network (GNN) encoders in GraphSentinel:
1. **Relation-Aware GraphSAGE** (`HeteroGraphSAGE`)
2. **Relation-Aware Graph Attention Network** (`HeteroGAT`)

Both models consume the accepted temporal heterogeneous graph foundation and deterministic temporal neighborhood sampler (`HeteroNeighborSampler`), producing inductive node representations for:
- `USER` nodes ($h_{\text{user}}$)
- `HOST` nodes representing source workstations ($h_{\text{src\_host}}$)
- `HOST` nodes representing destination servers ($h_{\text{dst\_host}}$)

An event-conditioned tripartite scoring head ($R_1S$) computes link compatibility:
$$S(e) = f\left(h_{\text{user}}, h_{\text{src\_host}}, h_{\text{dst\_host}}\right)$$

### Core Invariants Maintained
- **Decision A10 Invariance**: The scoring head receives exclusively the three entity embeddings. Dynamic edge attributes participate strictly within GNN message-passing layers and are **never** directly injected into the event-scoring context.
- **Decision D4 Invariance**: Strict chronological partitions (Train Days 0–7, Val Days 8–11, Test Days 12–14) and the authoritative partition-specific methodology (Train: 50 matched positives; Validation: 266 matched positives; Test: 307 matched positives; D4 total: 623 matched positives across Days 0–14) remain immutable.
- **Hardware Budget Target**: Mini-batch training, bounded fanouts, and mixed-precision operations are targeted to execute comfortably within the **3.5 GB safety threshold** of the NVIDIA GeForce RTX 3050 (4 GB physical VRAM). These memory figures represent analytical design targets, not yet measured runtime profiles.

---

## 2. Module Structure & Package Organization

All Phase 3.3 model implementations will reside in `src/graphsentinel/models/` alongside existing baseline models:

```
src/graphsentinel/models/
├── __init__.py                     # Model exports (HeteroGraphSAGE, HeteroGAT, EventScoringHead)
├── base.py                         # Existing BaseModel abstraction
├── first_seen_edge.py              # Existing First-Seen-Edge baseline
├── isolation_forest.py             # Existing Isolation Forest baseline
├── one_class_svm.py                # Existing One-Class SVM baseline
├── gnn_base.py                     # [NEW] Common GNN encoder interface & scoring head
├── graphsage.py                    # [NEW] Relation-aware HeteroGraphSAGE encoder
├── gat.py                          # [NEW] Relation-aware HeteroGAT encoder
└── loss.py                         # [NEW] MarginRankingLoss and contrastive objectives
```

### Supporting Training Pipeline Structure (Phase 4):
```
scripts/
├── train_gnn.py                    # Mini-batch temporal GNN training script
├── evaluate_gnn.py                 # Streaming evaluation (Recall@K & MRR; historical draft noted PR-AUC)
configs/
├── graphsage_train.yaml            # Realized hyperparameters for GraphSAGE (historical draft: configs/model/)
└── gat_train.yaml                  # Realized hyperparameters for GATv2
```

---

## 3. The 15 Required Design Decisions

### Decision 1: Relation-Specific Message-Passing Operators
- **Graph Topology**: Heterogeneous graph $\mathcal{G} = (\mathcal{V}_{\text{user}} \cup \mathcal{V}_{\text{host}}, \mathcal{E})$ spanning 6 directed relation types:
  - Forward: $R_1 (\text{user} \xrightarrow{\text{logon\_to}} \text{host})$, $R_2 (\text{user} \xrightarrow{\text{originates\_at}} \text{host})$, $R_3 (\text{host} \xrightarrow{\text{communicates\_with}} \text{host})$.
  - Reverse: $R_{1\text{rev}} (\text{host} \xrightarrow{\text{logged\_on\_from}} \text{user})$, $R_{2\text{rev}} (\text{host} \xrightarrow{\text{origin\_of}} \text{user})$, $R_{3\text{rev}} (\text{host} \xrightarrow{\text{received\_from}} \text{host})$.
- **Operator Abstraction**:
  - Encapsulated via `torch_geometric.nn.HeteroConv` with `aggr='sum'` across relation channels.
  - **GraphSAGE**: Standard PyG `SAGEConv` does not directly consume edge attributes. GraphSentinel will implement a custom relation-aware, edge-conditioned message-passing operator (`EdgeConditionedSAGEConv`) inheriting from PyG's `MessagePassing`:
    - Bipartite relations ($R_1, R_{1\text{rev}}, R_2, R_{2\text{rev}}$): `EdgeConditionedSAGEConv((d_src, d_dst), d_out, edge_dim=d_edge, aggr='mean')`.
    - Host-Host communications ($R_3, R_{3\text{rev}}$): `EdgeConditionedSAGEConv((d_host, d_host), d_out, edge_dim=d_edge, aggr='mean')`.
    - Edge attributes are explicitly integrated into neighbor messages rather than silently dropped.
  - **GAT**: Relation-specific `GATv2Conv` instances with explicit edge conditioning:
    - Bipartite relations: `GATv2Conv((d_src, d_dst), d_out // H, heads=H, edge_dim=d_edge, add_self_loops=False)`.
    - Host-Host communications: `GATv2Conv((d_host, d_host), d_out // H, heads=H, edge_dim=d_edge, add_self_loops=False)`.
    - *Critical Safeguard*: `add_self_loops=False` is strictly enforced across all relation convolutions. In bipartite graphs (USER $\leftrightarrow$ HOST), self-loops are topologically invalid and induce runtime dimension crashes in PyG. Self-representation is preserved via explicit residual skip connections.

### Decision 2: USER and HOST Input Feature Dimensions
- **Schema Alignment**: Features are drawn strictly from `src/graphsentinel/graph/schema.py`:
  - `USER_FEATURE_NAMES`: `("in_degree", "out_degree", "total_events", "distinct_hosts_contacted")` $\implies d_{\text{user\_in}} = 4$.
  - `HOST_FEATURE_NAMES`: `("in_degree", "out_degree", "total_events", "distinct_users_contacted")` $\implies d_{\text{host\_in}} = 4$.
- **Shortcut Quarantine (Decision A3 / A10)**: Account class (`USER`, `MACHINE`, `ANONYMOUS`) and authentication type (`auth_type`, e.g. `NTLM`, `Kerberos`) are strictly excluded from node and edge features in primary models.

### Decision 3: Feature Projection into Common Hidden Dimension
- USER and HOST feature spaces represent distinct structural metrics. Before message passing, entity features are mapped through type-specific linear projections:
  $$h_{\text{user}}^{(0)} = \text{LayerNorm}\left(\text{ReLU}\left(W_{\text{proj\_user}} x_{\text{user}} + b_{\text{proj\_user}}\right)\right) \in \mathbb{R}^{N_u \times d}$$
  $$h_{\text{host}}^{(0)} = \text{LayerNorm}\left(\text{ReLU}\left(W_{\text{proj\_host}} x_{\text{host}} + b_{\text{proj\_host}}\right)\right) \in \mathbb{R}^{N_h \times d}$$
  where unified hidden dimension $d = 64$.

### Decision 4: GraphSAGE Aggregation Strategy
- **Edge-Conditioned Message Formulation**:
  For relation $r = (s, rel, d)$, neighbor $u \in \mathcal{N}_r(v)$ with edge representation $e_{uv}^{(r)}$:
  $$m_{u \to v}^{(r)} = W_{\text{neigh}}^{(r)} h_u^{(l-1)} + W_{\text{edge}}^{(r)} e_{uv}^{(r)}$$
- **Intra-Relation Aggregation**: Mean-pooling over sampled incoming neighbors:
  $$\tilde{h}_{\mathcal{N}_r(v)} = \frac{1}{|\mathcal{N}_r(v)|} \sum_{u \in \mathcal{N}_r(v)} m_{u \to v}^{(r)}$$
- **Inter-Relation Aggregation**:
  Aggregated messages across incoming relations incident to node $v$ are summed:
  $$m_v^{(l)} = \sum_{r \in \mathcal{R}_{\text{in}}(v)} \tilde{h}_{\mathcal{N}_r(v)}$$
- **Self-Update with Residual Skip Connection**:
  $$h_v^{(l)} = \text{LayerNorm}\left(\text{ReLU}\left(W_{\text{self}}^{(l)} h_v^{(l-1)} + m_v^{(l)}\right)\right)$$

### Decision 5: GAT Attention Heads and Head-Combination Strategy
- **Multi-Head Configuration**: $H = 4$ attention heads, with head dimension $d_{\text{head}} = d / H = 64 / 4 = 16$.
- **Attention Coefficient Formulation ($GATv2Conv$)**:
  For relation $r = (s, rel, d)$, target node $i$, neighbor $j$, and edge representation $e_{ij}^{(r)}$:
  $$e_{ij, k}^{(r)} = \mathbf{a}_{r, k}^T \text{LeakyReLU}\left( W_{r, k}^{\text{tgt}} h_i^{(l-1)} + W_{r, k}^{\text{src}} h_j^{(l-1)} + W_{e, k}^{(r)} e_{ij}^{(r)} \right)$$
  $$\alpha_{ij, k}^{(r)} = \frac{\exp\left(e_{ij, k}^{(r)}\right)}{\sum_{j' \in \mathcal{N}_r(i)} \exp\left(e_{ij', k}^{(r)}\right)}$$
- **Attention and Value/Message Influence**:
  - *Attention Influence*: Dynamic edge attributes enter the unnormalized attention scoring vector through linear projection $W_{e, k}^{(r)} e_{ij}^{(r)}$, enabling the model to dynamically upweight or suppress edges based on recency, recurrence, and interval patterns.
  - *Value/Message Influence*: Standard PyG `GATv2Conv` weights the transformed source node features $W_{r, k} h_j^{(l-1)}$ using attention weights $\alpha_{ij, k}^{(r)}$; edge attributes modulate routing coefficients without inflating message dimensionality.
- **Head Combination**:
  - *Layer 1 (Intermediate)*: Concatenation across heads $\implies \bigoplus_{k=1}^H h_{i, k}^{(1)} \in \mathbb{R}^d$.
  - *Layer 2 (Final)*: Mean-pooling across heads with residual skip connection:
    $$h_i^{(2)} = \text{LayerNorm}\left(\frac{1}{H} \sum_{k=1}^H \sum_{r \in \mathcal{R}_{\text{in}}(i)} \sum_{j \in \mathcal{N}_r(i)} \alpha_{ij, k}^{(r)} W_{r, k} h_j^{(1)} + W_{\text{self}} h_i^{(1)}\right) \in \mathbb{R}^d$$
- **Bipartite Self-Loop Behavior**: `add_self_loops=False` is enforced strictly. PyG's self-loop insertion requires matching source and target node spaces, which is topologically invalid for bipartite relations ($R_1, R_{1\text{rev}}, R_2, R_{2\text{rev}}$). The explicit residual skip connection $W_{\text{self}} h_i$ preserves node identity safely.

### Decision 6: Edge-Attribute Encoding for Message Passing
- **Dynamic Causal Edge Attributes**:
  Every edge provides 4 dynamic features queried strictly as-of $t' < t$:
  `[recurrence_count, first_seen_time, last_seen_time, log_interval]`.
- **Pre-Processing Transformations**:
  1. $\tilde{a}_0 = \log(1 + \text{recurrence\_count})$
  2. $\tilde{a}_1 = (t_{\text{query}} - \text{last\_seen\_time}) / 86{,}400.0$ (recency in elapsed days)
  3. $\tilde{a}_2 = (\text{last\_seen\_time} - \text{first\_seen\_time}) / 86{,}400.0$ (lifespan in elapsed days)
  4. $\tilde{a}_3 = \text{log\_interval}$
- **Edge Encoder Architecture**:
  - *Shared Base Encoder*: A shared 2-layer MLP (`MLP_edge`) encodes raw transformed dynamic attributes into a unified embedding $e_{ij} \in \mathbb{R}^{d_{\text{edge}}}$ ($d_{\text{edge}} = 16$).
  - *Relation Adaptation*: Relation-specific projection matrices ($W_{\text{edge}}^{(r)}$ in SAGE, $W_{e, k}^{(r)}$ in GAT) adapt the shared edge embedding to the directional semantics of each relation channel ($R_1, R_{1\text{rev}}, R_2, R_{2\text{rev}}, R_3, R_{3\text{rev}}$).
- **Strict A10 Invariance**: $e_{ij}$ participates exclusively inside GNN message passing and attention weighting. It is **never** provided to the event-scoring head $S(e)$.

### Decision 7: Multi-Hop Representation Construction
- **Depth**: $L = 2$ GNN layers, strictly aligned with neighborhood sampler fanout $[K_1 = 15, K_2 = 10]$.
- **Layer 1**: Aggregates 2-hop neighbor representations into 1-hop context.
- **Layer 2**: Aggregates 1-hop representations into final target seed node representations.
- **Regularization**: Dropout ($p = 0.1$) and LayerNorm applied after each layer prevent co-adaptation and vanishing gradients.

### Decision 8: Cold-Start and Unseen-Entity Behavior
- Unseen entities receive unique integer IDs via chronological interning upon first observation.
- Cold-start entities receive zero input feature vectors: $x_{\text{cold}} = [0, 0, 0, 0]^T$.
- Initial projected representation:
  $$h_{\text{cold}}^{(0)} = \text{LayerNorm}(\text{ReLU}(b_{\text{proj}}))$$
- Isolated Nodes (zero incident edges in sampled subgraph):
  Residual skip connections ($W_{\text{self}} h_v$) ensure isolated nodes compute representations purely from their self-projections without generating NaNs or zero-division errors.

### Decision 9: Event-Conditioned Embedding Extraction
- Target batch consists of $B$ authentication events $e_i = (t_i, u_i, s_i, d_i)$.
- Sliced `HeteroData` produced by `HeteroNeighborSampler` provides:
  - `subgraph_data`: Message-passing graph containing only sampled $k$-hop nodes.
  - `seed_node_dict`: Tensor mapping batch event entities to their local remapped index in `subgraph_data`.
- After Layer 2 convolution produces node embedding matrices $H_{\text{user}} \in \mathbb{R}^{N_u \times d}$ and $H_{\text{host}} \in \mathbb{R}^{N_h \times d}$:
  $$h_u = H_{\text{user}}[\text{seed\_node\_dict}[\text{"user"}]] \in \mathbb{R}^{B \times d}$$
  $$h_s = H_{\text{host}}[\text{seed\_node\_dict}[\text{"src\_host"}]] \in \mathbb{R}^{B \times d}$$
  $$h_d = H_{\text{host}}[\text{seed\_node\_dict}[\text{"dst\_host"}]] \in \mathbb{R}^{B \times d}$$
- All three vectors are extracted with zero lookahead leakage.

### Decision 10: Event Scoring Head Architecture
- **Tripartite MLP Head**:
  Input: Exactly $(h_u, h_s, h_d) \in \mathbb{R}^{B \times d} \times \mathbb{R}^{B \times d} \times \mathbb{R}^{B \times d}$.
  Concatenation:
  $$z = [h_u \,\|\, h_s \,\|\, h_d] \in \mathbb{R}^{B \times 3d}$$
  Scoring Network:
  $$z_1 = \text{LeakyReLU}\left(\text{Linear}(3d, d)(z)\right)$$
  $$S(e) = \text{Linear}(d, 1)(z_1) \in \mathbb{R}^{B \times 1}$$
- **Score Direction & Anomaly Mapping**:
  - $S(e) \in (-\infty, +\infty)$: Higher score denotes stronger compatibility with observed historical authentication patterns (not "verified benign").
  - Operational Anomaly Score: $A(e) = -S(e)$ (or $1 - \sigma(S(e))$). Higher $A(e)$ indicates higher anomalousness relative to observed historical activity.

### Decision 11: Negative-Sampling Integration
- For each observed positive batch $B_{\text{pos}} = \{(u_i, s_i, d_i)\}_{i=1}^B$, `NegativeSampler` generates:
  $$B_{\text{neg}} = \{(u_i', s_i', d_i')\}_{i=1}^B$$
  using `mixed` corruption ($d_i \to d_i'$ or $s_i \to s_i'$) evaluated against historical triples $\mathcal{T}_{<t}$.
- **Sampled-Unobserved Semantics**:
  - Sampled negatives are *sampled-unobserved candidate events* that have not been historically witnessed in the causal graph prior to $t$.
  - They are **not** verified benign, and no claim of "true-negative" ground truth labels is made.
- **Joint Subgraph Sampling**:
  The union of positive and negative seed entities is gathered:
  $$\mathcal{U}_{\text{seeds}} = \{u_i\} \cup \{u_i'\}, \quad \mathcal{H}_{\text{seeds}} = \{s_i, d_i\} \cup \{s_i', d_i'\}$$
  A single call to `HeteroNeighborSampler` samples the joint neighborhood.
  A single forward pass computes embeddings for all positive and negative entities simultaneously, maximizing GPU efficiency.

### Decision 12: Loss Function & Training Objective
- **Contrasting Observed Against Sampled-Unobserved**:
  - The training split ($t < 691{,}200$s) contains observed enterprise authentication events, including **50 low-incidence matched Red Team positive events** ($8.88 \times 10^{-7}$ incidence in `LOGON`). It is **not** a clean or verified benign dataset.
  - The training objective is strictly formulated as link-prediction contrast: optimizing the model to score observed authentication events higher than sampled-unobserved candidate events.
- **Margin Ranking Loss (Primary Objective)**:
  $$\mathcal{L}_{\text{margin}} = \frac{1}{B} \sum_{i=1}^B \max\left(0,\, \gamma - S(e_i^{\text{pos}}) + S(e_i^{\text{neg}})\right)$$
  where $\gamma = 1.0$ is the contrastive margin.
- **Binary Cross-Entropy (BCE) with Logits (Configurable Alternative)**:
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{B} \sum_{i=1}^B \left[\log \sigma(S(e_i^{\text{pos}})) + \log(1 - \sigma(S(e_i^{\text{neg}})))\right]$$
- Margin Ranking Loss is selected as primary because it avoids sigmoid saturation in early training and enforces sharp separation between observed logons and unobserved contrastive candidates.

### Decision 13: Training Memory Strategy for the RTX 3050 (4 GB VRAM)
- **Hard Limit**: Physical VRAM is 4.0 GB; safety threshold is **3.5 GB**.
- **Memory Management Architecture (Design Targets)**:
  1. *Host-Side Graph Storage*: Complete historical graph $\mathcal{G}_{\le t}$ remains in host system RAM (~14 GB available).
  2. *Bounded Mini-Batch Subgraphs*: Mini-batch size $B = 256$, `max_nodes = 8,000`, `max_edges = 24,000`. A sampled batch subgraph is budgeted to consume $< 150\text{ MB}$ of VRAM.
  3. *Gradient Accumulation*: Mini-batch size $B = 256$ with accumulation steps $N_{\text{accum}} = 4$ yields an effective batch size of $1,024$ events with zero additional VRAM consumption.
  4. *Automatic Mixed Precision (AMP)*: PyTorch `torch.amp.autocast('cuda')` (FP16) reduces activation memory by ~50%.
  5. *Peak VRAM Target*: Designed to stay $< 1.2\text{ GB}$ (leaving $> 2.3\text{ GB}$ safety margin below 3.5 GB). These figures represent analytical design targets, not yet measured empirical results.

### Decision 14: Deterministic Seed and Checkpoint Management
- Seeding: Explicit initialization of `torch.manual_seed(seed)`, `torch.cuda.manual_seed_all(seed)`, `np.random.seed(seed)`.
- Checkpoint Format:
  ```python
  @dataclass
  class GNNCheckpoint:
      model_type: str                   # 'graphsage' or 'gat'
      model_state_dict: dict[str, Any]  # Weights of encoder + scoring head
      optimizer_state_dict: dict[str, Any]
      scheduler_state_dict: dict[str, Any]
      config: dict[str, Any]            # Hyperparameters dataclass dict
      epoch: int
      global_step: int
      best_val_pr_auc: float            # Historical Phase 3.3 field name; realized runs select best checkpoints on Validation recall_at_100 (`v1.4` schema)
      tracker_generation: int           # Watermark of training data state
      seed: int
  ```

### Decision 15: Model Ablation Configuration
- Strict comparability requirements:
  - Identical D4 split partitions (Train Days 0–7, Val Days 8–11, Test Days 12–14).
  - Identical structural input features (4D USER, 4D HOST).
  - Identical temporal neighborhood sampling rules ($K_1=15, K_2=10$).
  - Identical negative sampling distribution and retry limit ($K=5$).
  - Comparable hidden dimension ($d = 64$) and training step budgets.
  - Identical evaluation metrics (`Recall@K` at `K in {50, 100, 500, 1000}` alerts/day and `MRR`, per `Evaluation_Protocol.md` §7.1 where PR-AUC is prohibited; historical Phase 3.3 draft listed PR-AUC and `10/100/1000` prior to D4 metric finalization) against the authoritative D4 partition-specific methodology (Train: 50, Validation: 266, Test: 307 [unevaluated]; D4 total: 623 matched positives across Days 0–14).
- Planned Ablation Matrix:
  1. `R3_only`: Homogeneous Host-Host communication graph.
  2. `R1_only`: Bipartite User-Host authentication graph.
  3. `Full_Hetero_No_Attr`: Full tripartite graph without dynamic edge attributes.
  4. `Full_Hetero_With_Attr`: Full tripartite graph with dynamic edge attributes.
  5. `GraphSAGE` vs. `GAT`: Architectural comparison under identical features.
  6. `Uniform_Neg` vs. `Degree_Aware_Neg`: Contrastive distribution sensitivity.
  7. Classical baselines kept strictly separate: `FirstSeenEdge`, `IsolationForest`, `OneClassSVM`.

---

## 4. Tensor Dimensions & Forward-Pass Flow

### 4.1 Tensor Shapes Through Network Pipeline

| Processing Stage | Tensor Name | Dimensions | Description |
|---|---|---|---|
| **Raw Subgraph Input** | `data['user'].x` | $(N_u, 4)$ | 4D structural features for sampled users |
| | `data['host'].x` | $(N_h, 4)$ | 4D structural features for sampled hosts |
| | `data[r].edge_index` | $(2, E_r)$ | Local remapped directed edge indices |
| | `data[r].edge_attr` | $(E_r, 4)$ | 4D dynamic edge attributes |
| **Initial Projection** | $h_{\text{user}}^{(0)}$ | $(N_u, 64)$ | Projected user feature representations |
| | $h_{\text{host}}^{(0)}$ | $(N_h, 64)$ | Projected host feature representations |
| **Edge Encoding** | $e_{ij}^{(r)}$ | $(E_r, 16)$ | Sliced edge attribute encodings |
| **GNN Layer 1 Output** | $h_{\text{user}}^{(1)}$ | $(N_u, 64)$ | Hop 1 user representations |
| | $h_{\text{host}}^{(1)}$ | $(N_h, 64)$ | Hop 1 host representations |
| **GNN Layer 2 Output** | $h_{\text{user}}^{(2)}$ | $(N_u, 64)$ | Final user node embeddings |
| | $h_{\text{host}}^{(2)}$ | $(N_h, 64)$ | Final host node embeddings |
| **Event Extraction** | $h_u$ | $(B, 64)$ | Gathered embeddings for event users |
| | $h_s$ | $(B, 64)$ | Gathered embeddings for event source hosts |
| | $h_d$ | $(B, 64)$ | Gathered embeddings for event destination hosts |
| **Scoring Head Input** | $z$ | $(B, 192)$ | Concatenated tripartite event representation |
| **Scoring Output** | $S(e)$ | $(B, 1)$ | Event compatibility scores |

### 4.2 Forward-Pass Flow Diagram

```mermaid
flowchart TD
    subgraph Subgraph_Inputs["Input Sliced Subgraph (CausalNeighborSubgraph)"]
        U_IN["User Features: (N_u, 4)"]
        H_IN["Host Features: (N_h, 4)"]
        E_IN["Edge Attributes: (E_r, 4)"]
        IDX_IN["Edge Indices: (2, E_r) across 6 relations"]
        SEEDS["Seed Node Remappings: seed_node_dict"]
    end

    subgraph Feature_Encoding["Initial Projection & Edge Encoding"]
        U_PROJ["Linear + LayerNorm -> h_u^(0): (N_u, 64)"]
        H_PROJ["Linear + LayerNorm -> h_h^(0): (N_h, 64)"]
        E_PROJ["MLP_edge -> e_r: (E_r, 16)"]
        U_IN --> U_PROJ
        H_IN --> H_PROJ
        E_IN --> E_PROJ
    end

    subgraph GNN_Message_Passing["2-Hop Relational Message Passing (HeteroConv)"]
        L1["Layer 1 (SAGEConv / GATv2Conv per relation) + LayerNorm"]
        L2["Layer 2 (SAGEConv / GATv2Conv per relation) + LayerNorm"]
        U_PROJ --> L1
        H_PROJ --> L1
        E_PROJ --> L1
        IDX_IN --> L1
        L1 --> L2
        E_PROJ --> L2
        IDX_IN --> L2
    end

    subgraph Event_Extraction["A10 Tripartite Embedding Extraction"]
        EMB_U["H_user: (N_u, 64)"]
        EMB_H["H_host: (N_h, 64)"]
        L2 --> EMB_U
        L2 --> EMB_H
        GATHER["Gather by seed_node_dict -> h_u, h_s, h_d: each (B, 64)"]
        EMB_U --> GATHER
        EMB_H --> GATHER
        SEEDS --> GATHER
    end

    subgraph Scoring_Head["Decision A10 Event Scoring Head"]
        CONCAT["Concatenate [h_u || h_s || h_d] -> z: (B, 192)"]
        MLP["2-Layer MLP + LeakyReLU"]
        SCORE["Compatibility Score S(e): (B, 1)"]
        GATHER --> CONCAT
        CONCAT --> MLP
        MLP --> SCORE
    end

    subgraph Objective["Margin Ranking Loss"]
        POS_S["S(e_pos): (B, 1)"]
        NEG_S["S(e_neg): (B, 1)"]
        SCORE --> POS_S
        SCORE --> NEG_S
        LOSS["Loss = max(0, gamma - S_pos + S_neg)"]
        POS_S --> LOSS
        NEG_S --> LOSS
    end
```

---

## 5. Model Interface Signatures

### 5.1 Base Heterogeneous GNN Interface (`gnn_base.py`)

```python
class BaseHeteroGNN(nn.Module, ABC):
    """Abstract base class for relation-aware heterogeneous GNN encoders."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 2,
        user_feat_dim: int = 4,
        host_feat_dim: int = 4,
        edge_attr_dim: int = 4,
        edge_embed_dim: int = 16,
        dropout: float = 0.1,
    ) -> None: ...

    @abstractmethod
    def forward(
        self,
        subgraph: CausalNeighborSubgraph,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute final tripartite entity embeddings for batch events.

        Returns:
            Tuple of (h_user, h_src_host, h_dst_host), each of shape (B, hidden_dim).
        """
        ...
```

### 5.2 Event Scoring Head Interface (`gnn_base.py`)

```python
class TripartiteEventScoringHead(nn.Module):
    """Decision A10 event-conditioned scoring head: S(e) = f(h_user, h_src_host, h_dst_host)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None: ...

    def forward(
        self,
        h_user: torch.Tensor,       # Shape: (B, hidden_dim)
        h_src_host: torch.Tensor,   # Shape: (B, hidden_dim)
        h_dst_host: torch.Tensor,   # Shape: (B, hidden_dim)
    ) -> torch.Tensor:              # Shape: (B, 1)
        """Compute event compatibility score S(e)."""
        ...
```

### 5.3 Complete GNN Model Wrapper (`gnn_base.py`)

```python
class HeteroGNNEventScorer(nn.Module):
    """End-to-end event scoring model coupling heterogeneous encoder with A10 scoring head."""

    def __init__(
        self,
        encoder: BaseHeteroGNN,
        scoring_head: TripartiteEventScoringHead,
    ) -> None: ...

    def score_events(
        self,
        subgraph: CausalNeighborSubgraph,
    ) -> torch.Tensor:
        """Compute event compatibility scores S(e) for batch events."""
        h_u, h_s, h_d = self.encoder(subgraph)
        return self.scoring_head(h_u, h_s, h_d)
```

---

## 6. Training & Validation Execution Pipeline

### 6.1 Mini-Batch Streaming Training Flow

```
For each training day in Days 0..7:
    Load chronological authentication event stream
    Group events into atomic timestamp batches B_t at second t
    For each mini-batch B_k in B_t:
        1. Generate contrastive negatives B_neg via NegativeSampler (mixed mode)
        2. Combine positive and negative target entities into unique seed sets
        3. Sample causal neighborhood G_<t via HeteroNeighborSampler
        4. Transfer subgraph to GPU (device='cuda')
        5. Forward pass: compute S(e_pos) and S(e_neg) via HeteroGNNEventScorer
        6. Compute MarginRankingLoss(S_pos, S_neg, gamma=1.0)
        7. Backward pass with AMP autocast and gradient accumulation
        8. Step optimizer every N_accum steps
    Commit batch B_t to TemporalGraphTracker post-scoring (score-before-update)
```

### 6.2 Validation Operating-Point Selection Flow
- In Validation (`Days 8–11`, `[691200, 1036800)` s), models are evaluated in streaming causal mode without parameter updates.
- Anomaly scores $A(e) = -S(e)$ are ranked across validation `LogOn` events (`27,936,638` candidates, `266` matched positives).
- Realized runs evaluate predefined daily alert budgets $K \in \{50, 100, 500, 1000\}$ alerts/day and `MRR`; best checkpoint selection used **Validation `recall_at_100`** (`Evaluation_Protocol.md` §7.1 prohibits PR-AUC; original Phase 3.3 draft listed `10/100/1000` and `PR-AUC` prior to protocol refinement).

---

## 7. Required Unit & Integration Tests

The Phase 3.3 implementation includes unit and integration coverage in `tests/models/` (`test_gnn_base.py`, `test_graphsage.py`, `test_gat.py`, `test_loss.py`) covering:

1. `test_graphsage_forward_shape`: Verifies output dimensions $(B, 64)$ for $h_u, h_s, h_d$ on sliced subgraph.
2. `test_gat_forward_shape`: Verifies multi-head concatenation and output dimensions $(B, 64)$.
3. `test_scoring_head_a10_decoupling`: Asserts scoring head accepts exactly 3 input tensors; rejects edge attribute tensors.
4. `test_bipartite_no_self_loops`: Verifies `add_self_loops=False` on $R_1, R_{1\text{rev}}, R_2, R_{2\text{rev}}$.
5. `test_edge_attribute_gradient_propagation`: Asserts gradients flow into edge attribute encoder during backprop.
6. `test_cold_start_isolated_node_forward`: Evaluates isolated cold-start node without incident edges; verifies zero NaNs.
7. `test_empty_batch_handling`: Verifies graceful handling of empty batch without crash.
8. `test_margin_ranking_loss_direction`: Asserts loss is zero when $S(e_{\text{pos}}) \ge S(e_{\text{neg}}) + \gamma$.
9. `test_joint_pos_neg_sampling_execution`: Verifies seed alignment, causality, and valid shared-subgraph execution across positive and negative seed entities without requiring identical embeddings when sampled computational graphs differ.
10. `test_deterministic_reproducibility`: Two runs with identical seed and weights produce bitwise identical scores.
11. `test_gradient_checkpointing_vram`: Validates execution within the 3.5 GB VRAM safety threshold on RTX 3050 during backward pass.
12. `test_checkpoint_serialization_roundtrip`: Verifies complete save/load cycle of weights, config, and generation.

---

## 8. Hardware Risks & Mitigation Strategy

| Risk Factor | Failure Mode | Mitigation Strategy in Design |
|---|---|---|
| **GPU VRAM Overflow (RTX 3050 4GB)** | PyTorch CUDA OOM during multi-hop attention computation. | Subgraph capping (`max_nodes=8,000`, `max_edges=24,000`); original design $B=256$ realized in production configs as `batch_size=128`, `gradient_accumulation_steps=4`, `e_subbatch_target=90,000`. |
| **Bipartite Self-Loop Crash** | PyG `GATConv` crashes when attempting to add self-loops across bipartite `(USER, HOST)` relations. | Strictly set `add_self_loops=False` across all relations. Self-representation is preserved via explicit residual skip connections. |
| **Cold-Start NaN Induction** | Softmax over zero attention neighbors produces NaNs for isolated nodes in GAT. | GAT implementation uses default attention prior for un-connected nodes; residual linear skip guarantees valid output tensor. |
| **Edge-Attribute Leakage** | Edge attributes accidentally concatenated into scoring head inputs, violating Decision A10. | Strict type-enforced interface on `TripartiteEventScoringHead` accepting only 3 entity vectors. Zero edge attribute arguments. |
| **Temporal Lookahead Leakage** | Target event edges included in neighborhood message passing before score calculation. | Sampler filters $t_{\text{edge}} < t_{\text{query}}$ strictly; tracker commits events strictly post-scoring. |

---

## 9. Historical Note & Realized Status

The original Phase 3.3 architecture proposal above was subsequently implemented in `src/graphsentinel/models/` and trained on D4 `LogOn` telemetry (`HeteroGraphSAGE` Ep1 and `HeteroGAT` Ep1–Ep2), using Validation `recall_at_100` for checkpoint selection. Training is currently paused after GATv2 Epoch 2, and D4 Test remains unevaluated.
