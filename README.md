# QuantAV

> **Hybrid Quantum-Classical Convolutional Neural Networks (QCNNs)**  
> for Autonomous Vehicle Perception and Scene Understanding

QuantAV explores **quantum-enhanced perception** by combining  
classical CNN architectures with **PennyLane-based QCNN layers**  
for small-scale visual classification tasks (e.g., lighting, scene type, weather)  
relevant to autonomous driving.


---

## What It Does
- **CNN baseline:** Lightweight ResNet18 classifier.
- **QCNN:** Patch-wise quantum feature extractor using 4–8 qubits.  
  Each patch passes through a variational quantum circuit, then  
  features are aggregated by a classical head.
- **Plug-and-play datasets:** Start with folder-style custom data,  
  expand to BDD100K or KITTI classification subsets.

---

## Setup
```bash
# 1️ Environment
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

# 2️ Load environment variables
source command.env

# 3️ (Optional) Download small sample dataset
python scripts/download_sample.py

