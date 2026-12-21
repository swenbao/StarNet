# 啟動與重跑

請在本機的 StarNet 專案目錄操作。目前分支 `cv-final-demo` 以官方 `upstream/main` 的 `c999eb50840a44f9f1d92e8f7d2c22cd645a6d5e` 為基底。研究資料、模型權重、訓練 checkpoint 及虛擬環境留在本機。官方程式與引用在原位置。

## 啟動展示

從專案根目錄啟動服務。

```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

開啟 <http://127.0.0.1:8765/>。服務預設優先使用 CUDA，亦可設定 `STARNET_DEVICE=cpu` 用同一份官方權重做 CPU 推論。上傳圖片在服務端記憶體中解碼並推論，大小上限 8 MiB、2000 萬像素，支援單張 JPEG、PNG 和 WebP。

若從 Mac 瀏覽，使用既有的 labpc SSH 設定轉送連接埠，再開啟同一個本機網址。

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 labpc
```

## 離線備援

靜態包只含展示介面、授權範例圖片與已匯出的實驗結果，適合存到報告電腦。資料和字型皆無公網請求。預設輸出 `runs/offline-demo` 已建立。重新匯出時可使用另一個新目錄。

```bash
.venv/bin/python -m experiments.export_demo runs/offline-demo-v2
python3 -m http.server 8766 --bind 127.0.0.1 --directory runs/offline-demo
```

開啟 <http://127.0.0.1:8766/>。三張範例有 S1 與 S2 的實測 Top-5 備份。新上傳圖片需使用推論服務。原始碼採原生 HTML、CSS 與 JavaScript，圖表以 Canvas 呈現，靜態包可直接用 Python HTTP 服務啟動。

## 重建環境與資產

實驗使用 Linux x86_64，Intel Core Ultra 7 265K、122 GiB RAM、RTX 4090 24 GiB。測試使用 CPython 3.12.16、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128、cuDNN 9.10.2、驅動 595.112.07。鎖定檔包含傳遞依賴，供 Linux x86_64 的 Python 3.12 重建。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-linux-cu128.lock
.venv/bin/python -m pip check
nvidia-smi
.venv/bin/python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.ones(2, device="cuda") * 2)'
```

請使用 Python 3.12 建立隔離環境。若工作沙箱沒有映射 `/dev/nvidia*`，請在 labpc 主機的 Linux 終端執行 CUDA 命令。CPU 推論和靜態備援也可供報告使用。

```bash
mkdir -p checkpoints data/cifar10
for v in s1 s2; do
  curl -fL --retry 2 \
    "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_$v.pth.tar" \
    -o "checkpoints/starnet_$v.pth.tar"
done
sha256sum -c <<'SHA256'
4d00fd7acab420dfe93d443222ebf5e89fac5caa4c6d43ebf423fcd8957ed23b  checkpoints/starnet_s1.pth.tar
1e5c533826c4b0eb63d6815776daec7bf9bf960a48543eab8fdd279e3c9869f4  checkpoints/starnet_s2.pth.tar
SHA256

curl -fL --retry 2 \
  https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz \
  -o data/cifar10/cifar-10-python.tar.gz
printf '%s\n' '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce  data/cifar10/cifar-10-python.tar.gz' | sha256sum -c - &&
  tar -xzf data/cifar10/cifar-10-python.tar.gz -C data/cifar10
```

[CIFAR-10 原始發行頁](https://www.cs.toronto.edu/~kriz/cifar.html) 可直接下載同一個 archive。本機使用 [MIT Open Learning 鏡像](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) 加快下載，並通過 torchvision 預期的 archive MD5 `c58f30108f718f92721af3b95e74349a`。torchvision 讀取時會再次檢查各 batch 檔。推論服務會先核對官方權重的 SHA-256。

## 重跑實驗

先完成資料與權重下載。以下示例把新結果寫入獨立目錄，便於和本次提交的結果並存。

```bash
mkdir -p runs/repeat/upstream-2d

.venv/bin/python -m experiments.inference --device cuda --output runs/repeat/inference.json
.venv/bin/python -m experiments.inference --device cpu --variants s1 --warmup 5 --repeats 30 --output runs/repeat/inference-cpu.json

(
  cd runs/repeat/upstream-2d
  export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  for op in sum mul; do
    ../../../.venv/bin/python ../../../2D_visual/main.py \
      --model "demonet_2d_$op" --seed 42 --workers 0
  done
)
.venv/bin/python -m experiments.moons --output runs/repeat/moons.json

.venv/bin/python -m experiments.train --smoke --output runs/repeat/cifar10-smoke
for seed in 17 42 91; do
  .venv/bin/python -u -m experiments.train --seed "$seed" --output "runs/repeat/cifar10-seed$seed"
done
.venv/bin/python -m experiments.report runs/repeat/cifar10-seed{17,42,91} --output runs/repeat
```

每個訓練目錄保存有效設定、每 epoch 指標、最佳驗證 checkpoint 和最終測試結果。要更新展示時，將對應的小型匯出結果放入 `results/`。網頁的官方腳本 PNG 路徑對應本次 seed 42 產物。

## 驗證

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q backend experiments tests
node --check frontend/app.js
git diff --check
```

瀏覽器整合測試使用 Playwright Chromium。啟動即時服務與靜態服務後，即可執行測試。

```bash
python3.12 -m venv runs/browser-venv
runs/browser-venv/bin/python -m pip install playwright==1.57.0
export PLAYWRIGHT_BROWSERS_PATH="$PWD/runs/browsers"
# labpc 的 Ubuntu 26.04 使用 Playwright 的 Ubuntu 24.04 Chromium 套件。
export PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-x64
runs/browser-venv/bin/python -m playwright install chromium
runs/browser-venv/bin/python tests/browser_demo.py --screenshots runs/browser-check
```
