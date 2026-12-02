# lit-review of possible models we could use (but they're trained on nanobodies) (from Thanika!)

### NanoMelt

[https://gitlab.doc.ic.ac.uk/sormanni-lab/nanomelt](https://gitlab.doc.ic.ac.uk/sormanni-lab/nanomelt)

paper doi: 10.1080/19420862.2024.2442750

ensemble model predicting nanobody thermostability

---

### Baysian Neural network

[https://github.com/FairuzShadmaniShishir/NbBayesLM](https://github.com/FairuzShadmaniShishir/NbBayesLM)

paper doi: 10.3389/fbinf.2026.1832968

takes protein language model embeddings and chemical property features to predict nanobody thermostability

---

### Ensemble of NNs

[https://github.com/Lailabcode/DeepViscosity](https://github.com/Lailabcode/DeepViscosity)

paper doi: 10.1080/19420862.2025.2483944

measures the viscosity of monoclonal anitbodies. Does pretty wellon unseen data (not victim to overfitting wow)

---

### In silico framework for predicting monoclonal antibody developability

[https://github.com/regeneron-mpds/propermab](https://github.com/regeneron-mpds/propermab)

paper doi: 10.1080/19420862.2025.2474521

turns an antibody sequence into a few dozen molecular features, then hands them to scikit-learn so we can train a model for whatever developability property we have assay data for. In their paper they used their pipeline then sent the output to train on ElasticNet and RandomForestRegressor

---
