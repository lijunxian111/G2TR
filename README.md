# [🏆NeurIPS'26] G²TR: Generation-Guided Visual Token Reduction for Separate-Encoder Unified Multimodal Models  

<strong>[Junxian Li](https://lijunxian111.github.io)</strong>, [Kai Liu](https://kai-liu.cn), [Zizhong Ding](https://openreview.net/profile?id=~Zizhong_Ding1), [Zhixin Wang](https://scholar.google.com/citations?user=tZS6bPMAAAAJ&hl=en&oi=sra), [Zhikai Chen](https://scholar.google.com/citations?hl=en&user=6EW56pIAAAAJ), [Renjing Pei](https://scholar.google.com/citations?hl=en&user=zEEMPUUAAAAJ&view_op=list_works&sortby=pubdate), and [Yulun Zhang](https://yulunzhang.com)

"G²TR: Generation-Guided Visual Token Reduction for Separate-Encoder Unified Multimodal Models", NeurIPS 2026  

<div>
<a href="https://openreview.net/forum?id=4BxXFxlAW1"><img src="https://img.shields.io/badge/Paper-NeurIPS%202026-B09AD9" alt="NeurIPS 2026"></a>
<a href="https://arxiv.org/abs/2605.12309"><img src="https://img.shields.io/badge/Paper-arXiv-red?logo=arxiv&logoSvg"></a>
<a href="https://github.com/lijunxian111/G2TR/releases" target='_blank' style="text-decoration: none;"><img src="https://img.shields.io/github/downloads/lijunxian111/G2TR/total?color=green"></a>
<a href="https://github.com/lijunxian111/G2TR" target='_blank' style="text-decoration: none;"><img src="https://visitor-badge.laobi.icu/badge?page_id=lijunxian111/G2TR"></a>
<a href="https://github.com/lijunxian111/PlanViz/stargazers" target='_blank' style="text-decoration: none;"><img src="https://img.shields.io/github/stars/lijunxian111/G2TR"></a>
</div>  


[project] [[supplementary material](https://github.com/lijunxian111/G2TR/releases/tag/v1/supple.pdf)] [[implementation](/src)]  

#### 🔥🔥🔥 News

- **2026-09-26:** The codes for token selection and merging are released.  
- **2026-05-13:** This repo is released.


---

> **Abstract:** The development of separate-encoder Unified multimodal models (UMMs) comes with a rapidly growing inference cost due to dense visual token processing. In this paper, we focus on understanding-side visual token reduction for improving the efficiency of separate-encoder UMMs. While this topic has been widely studied for MLLMs, existing methods typically rely on attention scores, text-image similarity and so on, implicitly assuming that the final objective is discriminative reasoning. This assumption does not hold for UMMs, where understanding-side visual tokens must also preserve the model's capabilities for editing images.
> We propose G²TR, a generation-guided visual token reduction framework for separate-encoder UMMs. Our key insight is that the generation branch provides a task-agnostic signal for identifying understanding-side visual tokens that are not only semantically relevant but also important for latent-space image reconstruction and generation. G²TR estimates token importance from consistency with VAE latent, performs balanced token selection, and merges redundant tokens into retained representatives to reduce information loss. The method is training-free, plug-and-play, and applied only after the understanding encoding stage, making it compatible with existing UMM inference pipelines. Experiments on image understanding and editing benchmarks show that G²TR substantially reduces visual tokens and prefill computation by 1.94x while maintaining both reasoning accuracy and editing quality, outperforming baselines on almost all benchmarks.

![](figs/example.png)

---

### Pipeline

![](figs/pipeline.png)

---

## 🔖 TODO

TBD

## 🔗 Contents
1. [Codes](/src)
2. [Testing](#testing)
3. [Results](#results)
4. [Acknowledgements](#acknowledgements)

### Codes  

<h3>📂 Code Structure</h3>

<pre>
src/
│
├── BAGEL-7B-MoT
│   ├── <a href="./src/bagel_new_prune.py">bagel_new_prune.py</a>          G²TR-enabled BAGEL model
│   ├── <a href="./src/inferencer_new.py">inferencer_new.py</a>           Inference with latent-guided reduction
│   └── <a href="./src/siglip_navit_new_prune.py">siglip_navit_new_prune.py</a>   Modified vision encoder
│
├── InternVL-U
│   ├── <a href="./src/configuration_internvlu_chat_prune.py">configuration_internvlu_chat_prune.py</a>   Model configuration
│   ├── <a href="./src/modeling_internvlu_chat_prune.py">modeling_internvlu_chat_prune.py</a>        G²TR-enabled InternVLU
│   └── <a href="./src/pipeline_internvlu_prune.py">pipeline_internvlu_prune.py</a>             Inference pipeline
│
└── Shared
    └── <a href="./src/token_merge_new.py">token_merge_new.py</a>         Token selection & merging
</pre>  


## <a name="testing"></a>📄 Testing  

We use the official evaluation methods of the benchmarks mentioned.  

## <a name="results"></a>🔎 Results

We present the performance of G²TR compared with previous SOTA methods.

<details open>
<summary>Main Results (click to expand)</summary>

- Results in Fig. 4 of the main paper

<p align="center">
  <img width="900" src="figs/editing.png">
</p>

- Results in Tab. 2 of the main paper

<p align="center">
  <img width="900" src="figs/understanding.png">
</p>
</details>

<details open>
<summary>Comparison of Reduced Tokens (click to expand)</summary>

- Results in Fig. 5 of the main paper

<p align="center">
  <img width="900" src="figs/reduction.png">
</p>
</details>

## <a name="citation"></a>📎 Citation

If you find our code or idea helpful in your research or work, please kindly cite the following paper. We really appreciate that.  

```
@article{li2026g2tr,
      title={G$²$TR: Generation-Guided Visual Token Reduction for Separate-Encoder Unified Multimodal Models}, 
      author={Junxian Li and Kai Liu and Zizhong Ding and Zhixin Wang and Zhikai Chen and Renjing Pei and Yulun Zhang},
      journal={arXiv preprint arXiv:2605.12309},
      year={2026}
}
```

## <a name="acknowledgements"></a>💡 Acknowledgements
This project is built based on numerous model repositories. Thanks [Bagel-7B-MoT](https://github.com/ByteDance-Seed/Bagel) and [InternVL-U](https://github.com/OpenGVLab/InternVL-U).
