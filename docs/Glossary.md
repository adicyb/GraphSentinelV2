# Glossary of Terms and Concepts

**Status**: DRAFT v0.1  
**Purpose**: Provide clear, plain-language definitions of key cybersecurity, machine learning, and graph concepts utilized throughout GraphSentinel for non-expert readers.

---

### Lateral Movement
The phase of a cyberattack where an adversary, having already gained initial access to a single computer, navigates across the enterprise network to access other hosts, servers, or sensitive data repositories. Attackers typically use legitimate credentials, administrative tools, and normal network protocols to blend in with everyday traffic.

### Heterogeneous Graph
A network or graph representation that contains multiple different kinds of objects (nodes) and multiple different kinds of connections (edges). In GraphSentinel, nodes include users, computers, and processes, while edges include "authenticated to", "connected to", and "executed".

### GraphSAGE (Sample and Aggregate)
A machine learning algorithm for graphs that learns how to represent nodes by looking at and summarizing information from their immediate neighbors. Unlike older graph algorithms that must memorize every computer in the network, GraphSAGE can generate representations for newly discovered computers and users without retraining the entire system from scratch.

### Graph Attention Network (GAT)
A graph neural network algorithm that uses an "attention" mechanism to decide which connected neighbors are most important. Rather than treating all network connections equally, GAT assigns higher weights to suspicious or unusual relationships when creating node representations.

### Isolation Forest
An unsupervised machine learning algorithm designed to identify anomalies. It works by randomly choosing features and splitting data points; abnormal points require far fewer random splits to isolate from the crowd than normal points, making them stand out quickly as outliers.

### One-Class Support Vector Machine (One-Class SVM)
An unsupervised machine learning technique that learns the boundary of normal behavior using exclusively benign training data. When evaluated on new data, any observation that falls outside this learned boundary is flagged as an anomaly.

### Link Prediction
The task of predicting whether a connection (edge) should exist between two nodes in a graph. In cybersecurity intrusion detection, link prediction is used to evaluate how surprising or anomalous a new connection is—such as a user authenticating to a computer they have never accessed before.

### Precision-Recall Area Under the Curve (PR-AUC)
A statistical evaluation metric that measures the quality of a detection system under extreme class imbalance (where intrusions are extremely rare compared to normal traffic). It evaluates the trade-off between precision (the fraction of alerted events that are actual attacks) and recall (the fraction of actual attacks that were successfully caught).

### Hop Index
A proposed metric that measures the specific step or "hop" in an attacker's movement chain at which a security system first detects the intrusion. For example, a system that detects an attacker on their 1st or 2nd hop is far more effective at preventing damage than one that only alarms on the 8th hop.

### Detection Latency
The elapsed time (measured in seconds) between when an attacker makes their very first recorded compromise in the network and when the detection system raises its first high-confidence alert. Lower detection latency enables security teams to respond before significant harm occurs.

### Data Leakage
A critical flaw in machine learning experiments where information from the future, or answers from the test set, inadvertently leak into the training process. Leakage causes models to perform unrealistically well during testing, only to fail completely when deployed in the real world.

### Calibration
The process of adjusting a model's raw numerical anomaly scores so that they represent meaningful, comparable probabilities. Calibration ensures that a score of 0.9 from one detector means the same level of confidence as a 0.9 from a different detector.

### Chronological Split
A data partitioning technique where historical records are divided strictly in order of time (for example, using Month 1 for training, Month 2 for tuning thresholds, and Month 3 for final testing). This guarantees that the model only learns from the past, exactly mimicking real-world operations.

### Red Team
A group of authorized security specialists who simulate real-world cyber adversaries by attacking an enterprise organization's digital infrastructure. Their logged actions provide ground truth examples of actual attacks that researchers use to evaluate how well detection tools work.
