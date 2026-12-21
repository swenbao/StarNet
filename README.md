# StarNet · 電腦視覺期末專題

重跑 CVPR 2024 《Rewrite the Stars》的官方 2D 邊界程式，使用官方 StarNet-S1/S2 權重完成推論與模型度量，並做三個種子的 CIFAR-10 加法／乘法對照。繁體中文展示包含五個可操作的區段與離線實測備份。

```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

開啟 <http://127.0.0.1:8765/>。上游 commit 為 `c999eb50840a44f9f1d92e8f7d2c22cd645a6d5e`，期末展示分支為 `cv-final-demo`。

- [安裝、啟動、離線模式與重跑指令](docs/start.md)
- [模型架構、方法、實測與來源](docs/method.md)
- [4 分鐘報告操作稿](docs/demo.md)
- [CIFAR-10 訓練曲線](results/cifar10-curves.png)

---

<div align="center">

<a href="https://arxiv.org/abs/2403.19967">
<img width="450" alt="image" src="images/title.png">
</a>


by [Xu Ma](https://ma-xu.github.io/), [Xiyang Dai](https://sites.google.com/site/xiyangdai/), 
[Yue Bai](https://yueb17.github.io/), [Yizhou Wang](https://wyzjack.github.io/), [Yun Fu](http://www1.ece.neu.edu/~yunfu/). 

</div>

Recent studies have drawn attention to the untapped potential of the **star operation** (element-wise multiplication) in network design. 
While intuitive explanations abound, the foundational rationale behind its application remains largely unexplored. 
Our study attempts to reveal the star operation’s ability of mapping inputs into high-dimensional, non-linear feature spaces — **akin to kernel tricks** — without widening the network. 
We further introduce StarNet, a simple yet powerful prototype, demonstrating impressive performance and low latency under compact network structure and efficient budget. 
Like stars in the sky, the star operation appears unremarkable but holds a vast universe of potential.


<div align="center">
  <img src="images/teaser.png" width="600px">
</div>


## Contents:

### [Folder: ImageNet Training (& Benchmark)](imagenet/)

- Model files of DemoNet and StarNet
- Checkpoints of StarNet
- Benchmark script to benchmark  ONNX latency
- Export pytorch models to CoreML models


### [Folder: Decision Boundary Visualization](2D_visual/)
- Visualization of decision boundary


## BibTeX

    @inproceedings{ma2024rewrite,
        title={Rewrite the Stars},
        author={Xu Ma and Xiyang Dai and Yue Bai and Yizhou Wang and Yun Fu},
        booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
        year={2024}
    }

## License
The majority of Rewrite the Stars is licensed under an [Apache License 2.0](https://github.com/ma-xu/Rewrite-the-Stars/blob/main/LICENSE)



