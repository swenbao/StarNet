# 實驗方法與結果

## 論文、作者權重與本機結果

Xu Ma、Xiyang Dai、Yue Bai、Yizhou Wang、Yun Fu，*Rewrite the Stars*，CVPR 2024。論文表 2 的 DemoNet 深度 12、寬度 96，ImageNet-1k 加法 51.1%，乘法 57.6%，相差 6.5 個百分點。表 6 的 StarNet-S1 為 2.9M 參數、425M FLOPs、73.5% Top-1。作者發布的重訓 S1 權重在官方 README 記為 73.6%，S2 為 74.7%。[論文表格](https://arxiv.org/html/2403.19967v1) · [官方 README](https://github.com/ma-xu/Rewrite-the-Stars/blob/c999eb50840a44f9f1d92e8f7d2c22cd645a6d5e/imagenet/README.md#4-pretrained-checkpoints)

本專案使用官方 S1/S2 checkpoint 做樣本推論與 benchmark，另執行官方 2D 腳本及 CIFAR-10 小模型對照。完整 ImageNet 訓練與驗證未執行。

## Star Operation 與實測形狀

`z = (aᵀx) ⊙ (bᵀx)`。單通道的乘積展開包含 `aᵢbⱼxᵢxⱼ`，因此線性投影可以透過乘法隱式表達二次交互作用。後續層再組合這些輸出可形成更高階的交互作用，實際 tensor 寬度由模型設定決定。

```text
[B,3,224,224] → Stem [B,32,112,112]
             → Stage 1 [B,24,56,56]  × 2 blocks after downsampling
             → Stage 2 [B,48,28,28]  × 2
             → Stage 3 [B,96,14,14]  × 8
             → Stage 4 [B,192,7,7]   × 3
             → BN → global average pooling [B,192,1,1]
             → Flatten → Linear [B,1000]

Star Block (S1 first block):
    input [B,24,56,56] → DWConv 7×7 + BN
              ├→ f₁ Conv 1×1 → ReLU6 [B,96,56,56]
              └→ f₂ Conv 1×1         [B,96,56,56]
    A ⊙ B [B,96,56,56] → Conv 1×1 + BN → DWConv 7×7 → residual add
```

Hooks 捕捉 stage 輸出、`act`、`f2` 和 `g` 的輸入，並逐元素核對 `act(f1) * f2`。展示各模型第一個 block 乘積空間標準差最高的三個通道，每通道保留三個 12×12 pooled maps 與原 tensor 中心點的三個值。官方原始模型直接匯入，較新的 timm 會回報相容匯入和 registry 名稱警告。推論使用官方 constructor，checksum 驗證後以 `weights_only=True` 和區域 allowlist `argparse.Namespace` 讀取官方 bundle，`load_state_dict(strict=True)` 檢查全部參數。

## 官方權重本機推論

前處理沿用上游訓練腳本與 timm 0.6.13 的評估預設值。RGB → Bicubic 將短邊 resize 至 256 → center crop 224×224 → ImageNet mean/std normalization。ImageNet-1k 類別順序採 torchvision bundled metadata，機率對全部 1000 類的 logits 做 Softmax。樣本來自 scikit-image v0.25.2，SHA-256 一併記於 `results/inference.json`。[前處理設定](https://github.com/huggingface/pytorch-image-models/blob/v0.6.13/timm/data/config.py) · [樣本出處與授權](https://scikit-image.org/docs/stable/api/skimage.data.html)

| 範例 | 授權 | S1 Top-1 | S2 Top-1 |
|---|---|---:|---:|
| Chelsea 貓，Stefan van der Walt | CC0 | Egyptian cat 51.85% | Egyptian cat 53.07% |
| 咖啡，Rachel Michetti | CC0 | espresso 43.17% | espresso 88.79% |
| Eileen Collins，NASA | 公有領域 | football helmet 21.78% | bobsled 6.65% |

太空人的 Top-1 可用於展示模型的類別限制與低信心輸出。

| 模型與裝置 | 參數 | 模型 p50 / p95 | 端到端 p50 / p95 | CUDA allocated peak |
|---|---:|---:|---:|---:|
| S1 RTX 4090 | 2,869,168 | 1.26 / 1.30 ms | 5.44 / 5.63 ms | 28.79 MiB |
| S2 RTX 4090 | 3,682,024 | 0.98 / 1.01 ms | 5.21 / 5.38 ms | 32.83 MiB |
| S1 CPU（4 threads） | 2,869,168 | 4.96 / 5.28 ms | 9.50 / 12.95 ms | — |

使用 Chelsea 貓，batch 1，FP32，GPU 關閉 TF32，PyTorch eager forward。GPU warm-up 20 次、量測 100 次。CPU warm-up 5 次、量測 30 次。模型計時使用已在目標裝置的 tensor，CUDA 於計時界線同步。端到端從已在記憶體的圖片 bytes 開始，包含解碼、前處理、資料傳送、forward、Top-5 與取回結果，排除 HTTP、讀檔和模型冷啟動。p95 採 nearest rank。記憶體是 PyTorch CUDA peak allocated，限該程序的 tensor allocation。這些數字受主機負載與執行方式影響。

## 2D 決策邊界

未修改上游 `2D_visual/`。直接使用官方入口，指定實際有註冊的 `demonet_2d_sum` 和 `demonet_2d_mul`。預設模型名稱未註冊。官方腳本 PNG 檔名包含訓練樣本上的歷史最高準確率（加法 91%、乘法 96%）。官方腳本的 `best_model = model` 是 reference，所以圖中的模型延續到最後一次更新。

互動圖由 `experiments/moons.py` 呼叫同一套官方模型和資料生成器另行訓練。100 個訓練點、noise 0.4、資料 random state 0、模型 seed 42，SGD、cosine、batch 32、30 epochs，使用最後一個 epoch 評估。另生成同 noise、random state 1 的 1000 個 holdout 點。訓練準確率為加法 83.0%、乘法 95.0%，holdout 為 82.4% 和 80.9%。在這組有限樣本和設定下，訓練準確率提升未延伸到 holdout。互動圖底色由模型在 100×90 網格上的 argmax 匯出。

## CIFAR-10 對照

三個降採樣 stage，寬度 16/32/64，各一個官方 Star Block，expansion 3。乘法使用原始 block，加法沿用所有層與殘差並只將融合式替換為 `ReLU6(f₁(x)) + f₂(x)`。每個 seed 的模型共享同一份初始 state_dict，並使用同樣的訓練和驗證切分、shuffle、augmentation 亂數序列、optimizer 與 scheduler。

每 seed 取每類 500 張作驗證，合計 45,000 訓練、5,000 驗證，最後評估原始 10,000 張 test。訓練增強是零填充 4 像素後隨機 crop 32×32、水平翻轉。兩組各 85,274 個參數。RTX 4090、BF16 autocast、20 epochs、batch 256、AdamW、起始 LR 0.003、weight decay 0.05、cosine annealing。保留最佳驗證 Top-1 checkpoint，同分取先到者，再對 test 評估一次。固定 PyTorch seeds 與 cuDNN determinism 設定，跨硬體與軟體版本可能有數值差異。每 epoch 的 wall time 含 train 與 validation，先跑加法，首個 epoch 包含 CUDA 暖機，適合追蹤實驗耗時。

| Seed | 加法 test | 乘法 test | 乘法 − 加法 |
|---|---:|---:|---:|
| 17 | 75.84% | 77.33% | +1.49 pp |
| 42 | 75.03% | 78.20% | +3.17 pp |
| 91 | 75.84% | 76.76% | +0.92 pp |
| 平均 ± 樣本 SD | 75.57 ± 0.47% | 77.43 ± 0.73% | +1.86 ± 1.17 pp |

這個差距是小型 CIFAR-10 網路在三個種子的觀察值。2D holdout 的方向相反，顯示結果會受資料分布、網路與訓練設定影響。ImageNet 的論文差距和本機結果涉及不同資料集與模型設定，適合各自解讀。

## 重跑核對

在同一台主機用相同環境獨立重跑 CIFAR-10 seed 42。兩組合計 40 個 epoch 的 loss、accuracy 與 LR、最佳 epoch、10,000 張測試指標與原始輸出完全相符。耗時另行量測。2D 互動版的重跑 JSON 與提交版逐位元組相符。
