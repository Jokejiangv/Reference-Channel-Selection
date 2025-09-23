# Reference-Channel-Selection
The code about “Reference Microphone Selection for Microphone-Invariant Speech Enhancement Using Distributed Microphone Arrays”


## Abstract
The widespread use of smart devices facilitates the emergence of distributed microphone array (DMA), which is promising for speech processing tasks, including speech enhancement(SE). For multichannel SE, a reference microphone is often required, on which the target signal component is estimated;
however this is usually arbitrarily chosen. For large-spacing DMAs, reference microphone may have a more obvious impact on performance than the conventional compact array case. In this work, we thus propose a supervised lightweight reference microphone selection (RMS) module that optimizes the reference based on performance metrics (e.g., PESQ). This module serves as a plug-and-play component compatible with various DMA-based SE models. Numerical
results show that our RMS model consistently outperforms conventional RMS strategies, validating its necessity and usefulness.

## Attention
Before you use this model,you should use some pre-trained SE models to generate labels (e.g.,LABNet,McNet,FaSNet).Then you can get the best channel index. 

## our LABNet
### train
```bash
python train_sim.py
```


## Contact
If you have any questions, please feel free to contact us at:  **cqjiang@mail.ustc.edu.cn**
