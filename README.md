# FewShot Learning for Fencing Movement Classification Using PointTracking Data

> Bachelor's thesis project — Vilnius University, Faculty of Mathematics and Informatics
> **Daumantas Malinauskas**, supervised by Lekt. Boleslovas Dapkūnas

---


## Summary

This paper presents a fencing movement classification system based on fewshot learning. The system integrates fencer body keypoint tracking, sword tip detection, and a Spatial Temporal Graph Convolutional Network combined with Prototypical Networks and Relation Networks architectures, enabling classification of movement classes and additional attributes, arm position and target zone, using only standard camera footage. A dataset of 130 annotated video clips from worldlevel competitions was collected, covering 7 movement classes. A sword tip tracking architecture was reconstructed using the ”YOLOv8seg” model (mAP50 = 0.858). Two body keypoint extraction methods were compared: ”MediaPipe Pose Landmarker” and ”YOLOv8pose”. Models were trained using episodic training with unseen test classes. Best test accuracy across all models: Relation Network with ”YOLOv8pose” 71.5% (5shot), Prototypical Network with ”MediaPipe” 66.4% (5shot). Arm position attribute was recognised reliably (76-90% depending on the model), target zone reached ≈40-43% due to frequent tip detection failures. The Prototypical Network with ”MediaPipe” showed the moststable generalisation behaviour, while the Relation Network with ”YOLOv8pose” achieved the highest test accuracy consistently improving with increasing shot count.

**Keywords:** fewshot learning, skeleton keypoint tracking, graph convolutional networks, action classification, sword tip detection, attribute classification, prototypical networks, relation networks
