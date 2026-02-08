# Head Microphone Awaking
The code about “Head Microphone Awaking for Geometry-Agnostic Speech Enhancement Using Distributed Microphone Arrays”


## Abstract
The widespread use of smart devices facilitates the emergence of distributed microphone arrays (DMAs), which are promising for speech processing tasks including speech enhancement (SE). For the use of DMAs, an informative device has to be activated before speech processing. This can be interpreted as head microphone awaking (HMA) or reference microphone selection. Such a head microphone is the guarantee on continuous acquisition of the target speech, and the enhanced target signal of SE models is reconstructed on this device as well. However, this choice is usually made arbitrarily. For large-spacing DMAs, the head-microphone choice can have a much larger impact than the conventional compact array case. In this work, we propose a supervised lightweight HMA module that automatically activates a suitable head microphone by directly optimizing task-oriented metrics (e.g., PESQ). The module serves as a plug-and-play front-end compatible with a variety of DMA-based SE backends. Numerical results show that HMA consistently outperforms conventional selection heuristics and approaches an upper bound obtained by exhaustive search, validating its necessity and usefulness.
## Attention
Before you use this model,you should use some pre-trained SE models to generate labels (e.g.,LABNet,McNet,FaSNet).Then you can get the best channel index. 

## our Model
### train
```bash
python train_sim.py
```


## Contact
If you have any questions, please feel free to contact us at:  **cqjiang@mail.ustc.edu.cn**
