# foundation-model-head-training (`fmht`)

**基盤モデルを凍結し、特徴量を一度だけ抽出・キャッシュして、CPU でも数秒〜数分で下流タスクのヘッドを学習するフレームワーク**

[![Live demo](https://img.shields.io/badge/ライブデモ-スマホのカメラに教える-2f6fed)](https://rsasaki0109.github.io/foundation-model-head-training/cam.html)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rsasaki0109/foundation-model-head-training/blob/claude/fervent-knuth-yygoyp/notebooks/quickstart.ipynb)

<p align="center">
  <img src="docs/assets/hero.gif" width="792" alt="凍結 DINOv2-S 特徴量のヘッドで、指示されたボールに触れる MuJoCo のアーム">
</p>
<p align="center"><sub>MuJoCo での閉ループ実行。凍結 DINOv2-S の特徴量に小さな MLP ヘッドを載せ、CPU で学習しました。入力はカメラ画像・関節角・指示文です。
各行は学習に使っていない 1 つのシーンで、画像は同じでも指示によって目標が変わります。3 つの指示がすべて成功したシーンを 10 個中 2 個選んで表示しています。
50 個の未見シーンでの成功率は 58%（LoRA 段階 2 で 150 シーン中 64%）です（<a href="#3d-シミュレーションmujoco">数値</a>、<a href="examples/mujoco_reach3d.py">スクリプト</a>）。</sub></p>

[English README](README.md) · [設計・関連研究](docs/design.md) · [プロジェクトページ](https://rsasaki0109.github.io/foundation-model-head-training/)

> **インストール不要で試せます。**
> **スマホのカメラを向けるだけ:** [ライブカメラデモ](https://rsasaki0109.github.io/foundation-model-head-training/cam.html)をスマホで開くとカメラが起動し、映っているものを 1000 種類からリアルタイムに判定します（操作も学習も不要。凍結 DINOv2-S と公式 ImageNet 線形ヘッドをブラウザで実行）。自分の部品や製品を見分けたいときは「自分で教える」へ（検品 OK / NG とアラーム、自動カウントと CSV 書き出し、「不明」判定、端末への保存、ホーム画面に追加すればオフライン動作）。
>
> **すぐ遊べる:** [プロジェクトページ](https://rsasaki0109.github.io/foundation-model-head-training/#play)では、キャッシュ済みの CIFAR-10 特徴 500 枚でヘッドを数ミリ秒で学習でき、3D ロボット方策の実ロールアウトも再生できます（ダウンロードは約 2 MB のみ）。
> 自分の画像で試すなら、[ブラウザデモ](https://rsasaki0109.github.io/foundation-model-head-training/demo.html)では、凍結した DINOv2-S がブラウザ内（ONNX Runtime Web）で動きます。
> 特徴量をキャッシュし、ridge / NCM / ロジスティック回帰ヘッドをミリ秒で学習します。
> 学習したヘッドは fmht の run ディレクトリ形式でダウンロードでき、`fmht.Predictor.load()` でそのまま読み込めます。

## なぜ必要か

下流タスク（分類・回帰・セグメンテーション・ロボットの方策など）の多くは、凍結した基盤モデルの特徴量に小さなヘッドを載せるだけで十分な精度が出ます。
重いのはバックボーンの順伝播ですが、その結果はヘッドに依存しません。
それでも一般的な学習コードは、エポックごと・ハイパーパラメータ試行ごとにこの計算をやり直しています。
そのため GPU が前提になっています。

`fmht` はバックボーンを**一度だけ**実行し、特徴量をコンパクトな**特徴量ストア**に保存します。
ストアはコンテンツアドレス方式で、中断しても再開できます。
以降の学習はすべてこのキャッシュ上で行います。
安価な CPU マシンで数時間〜数日かけて特徴量を作れば、その後は新しいヘッドもタスクもハイパーパラメータ探索も、数秒〜数分で終わります。
作った特徴量ストアは Hugging Face Hub で共有できるので、他の人は一番重い工程を丸ごと省けます。

**GPU を持たない個人開発者でも、基盤モデルを使って実用的な学習ができる**ようにすることが目標です。

## 主な特徴

- **多様な基盤モデルを同じ API で扱える**
  - 対応モデル: DINOv2 / DINOv3、I-JEPA / V-JEPA 2、SigLIP 2 / CLIP、C-RADIO、timm / open_clip の任意のモデル、独自モデル
  - CLS トークンとレジスタトークンの数は自動で判定します
- **特徴量抽出と学習の分離**
  - 同じ設定での再実行はキャッシュヒットになり、計算をやり直しません
  - 設定を変えると別のキャッシュになるため、古い特徴量を誤って使うことはありません
  - 数日がかりの抽出を途中で止めても、続きから再開できます
- **省メモリなストレージ**
  - 保存形式は fp16 / bf16 / int8 から選べます
  - `.npy` の memmap なので、RAM に収まらない規模のデータでも学習できます
  - パッチトークンのグリッドプーリング、多層特徴量、データ拡張したビューのキャッシュに対応します
- **CPU 向けの学習エンジン**
  - Ridge 回帰は、1 回の固有値分解ですべての正則化係数の解を求めます
  - L-BFGS によるロジスティック回帰、NCM、k-NN も使えます
  - **並列ハイパーパラメータ探索**: バッチを 1 回取り出すだけで、全設定を同時に学習します
  - 特徴空間でのデータ拡張（LOFF-TA 風）を学習時に追加コストなしで適用します
- **多様なヘッドとタスク**
  - ヘッド: 線形、MLP、Attentive probe、Efficient probe (EP)、Dense、多層融合、**フローマッチング方策ヘッド**
  - タスク: 分類、マルチラベル、回帰、セグメンテーション、**深度推定**、**ロボット方策**
  - 複数バックボーンの特徴量融合（DINOv2 + SigLIP 2 など）
  - VLM のテキスト埋め込みによるゼロショット初期化
- **ロボティクス / Physical AI**
  - **LeRobot データセット**（v3.0 / v2.x）を Hub から直接読み込めます。シンプルな `.npz` エピソード形式にも対応します
  - 行動チャンク、フレーム履歴、エピソード単位の検証分割を扱えます
  - 閉ループ制御用の `PolicyRunner` があります
  - **言語条件付き方策**: 指示文（LeRobot の `task_index` や `.npz` の `task`）を `task_onehot` 入力として使います
  - **特徴空間の世界モデル**（`fmht world`、DINO-WM 風）と CEM による計画（実験的機能）
  - `fmht latency` でレイテンシを測り、制御周期に間に合うバックボーンを選べます
- **ベンチマーク**
  - 精度、学習時間、スループット、ストアサイズ、ピーク RAM、**金額コスト**を一覧で出力します
  - `fmht estimate` で、手元の CPU で N 枚の抽出に何時間かかるかを事前に見積もれます
- **GPU があれば自動で使用**（CUDA / MPS、fp16 / bf16 autocast）
- **パッチトークンの PCA 圧縮**（`fmht store compress`）。射影はヘッドと一緒に保存され、推論時に自動で適用されます
- **CLI と Python API**、YAML レシピ、ONNX エクスポート（`fmht export --full` で画像から出力までを 1 つのグラフに）

## インストールと使い方

```bash
pip install "foundation-model-head-training[hf] @ git+https://github.com/rsasaki0109/foundation-model-head-training"   # PyPI 公開前は GitHub から

fmht doctor                                       # ハードウェア情報と CPU チューニングのヒント
fmht estimate dinov2-s --images 100000            # 抽出にかかる時間の見積もり
fmht extract dinov2-s folder:data/pets --split train,val --out feats/pets
fmht train --train feats/pets/train --val feats/pets/val --head logreg --out runs/pets
fmht train --train feats/pets/train --val feats/pets/val --head linear --sweep "lr=1e-3,3e-3,1e-2"
fmht predict runs/pets cat.jpg
```

```python
import fmht
train = fmht.extract("dinov2-s", "tv:CIFAR10", split="train")
res = fmht.train(train, head="logreg", out_dir="runs/c10")
fmht.Predictor.load("runs/c10").predict(["img.jpg"])
```

## 良品の写真だけで外観検査

**[ブラウザで動きを見る](https://rsasaki0109.github.io/foundation-model-head-training/inspect.html)**（4 品種の実際の判定記録。見逃しと過検出も含みます）

**[自分のカメラで試す](https://rsasaki0109.github.io/foundation-model-head-training/live.html)**（良品を映すと自動で覚え、違うところが赤く光ります。判定が違ったら「これは良品」「これは不良」を押すと、その場で覚えます。端末の中だけで動きます）

不良品の写真は集まりにくいので、`fmht inspect` は良品の写真だけで動きます。良品の凍結パッチ特徴を記憶し、どの良品とも似ていない箇所を不良の疑いとして示します。学習も GPU も不要です。

```bash
fmht inspect fit  photos/good -o runs/part-a          # 良品の写真を50枚ほど
fmht inspect test runs/part-a holdout/good holdout/bad # 自社の部品で見逃しと過検出を確認
fmht inspect run  runs/part-a camera/ -o results --watch  # 新しい写真が届くたびに自動判定
```

`run` は `results.csv`、`report.html`、疑わしい箇所に印を付けた NG 画像を出力します。再起動すると続きから再開し、読み込めない写真は OK にせず ERROR として報告します。部品の位置は自動で見つけ、背景は無視します（`fit` 後に `area.jpg` で確認できます）。

<p align="center"><img src="docs/assets/inspect.jpg" width="720" alt="採点範囲、検出した不良 3 枚、OK の良品 1 枚、過検出 1 枚"></p>
<p align="center"><sub><a href="https://github.com/amazon-science/spot-diff">VisA</a>（CC BY 4.0）の pcb4 に判定結果を重ねたものです。</sub></p>

VisA での結果（品種ごとに良品 50 枚、DINOv2-S、448 px、4 コア CPU で 1 枚約 0.4 秒）:

| 品種 | 見逃し | 過検出 | AUROC |
|---|--:|--:|--:|
| pipe_fryum | 1% | 16% | 0.987 |
| pcb4 | 2% | 17% | 0.983 |
| chewinggum | 3% | 12% | 0.984 |
| fryum | 8% | 6% | 0.963 |
| candle | 9% | 8% | 0.957 |
| pcb1 | 9% | 13% | 0.970 |
| pcb3 | 9% | 23% | 0.948 |
| cashew | 14% | 4% | 0.955 |
| capsules | 15% | 8% | 0.963 |
| pcb2 | 17% | 19% | 0.897 |
| macaroni1 | 28% | 7% | 0.902 |
| macaroni2 | 43% | 16% | 0.794 |
| **平均** | **13%** | **12%** | **0.942** |

**検査員の代わりではなく、補助として使ってください。** この設定では不良のおよそ 8 個に 1 個を見逃します。1 枚に多数の部品が写る写真の小さな傷（macaroni）は、さらに見逃します。
1 枚に部品 1 個、照明とカメラを固定すると改善が見込めますが、実際の製造ラインでは試していません。`--sigma 0.5` や `0` にすると見逃しが減り、過検出が増えます。
初期設定（sigma、上位 0.5% のパッチ、背景の除外）はこのテスト画像を見て選んだため、新しい品種では少し悪くなると考えてください。導入前に必ず `fmht inspect test` で確認してください。
2×2 に分割して細かく見る方式も試しましたが、全体としては効果がありませんでした。
再現は [`scripts/bench_visa.py`](scripts/bench_visa.py)、生データは[こちら](docs/benchmarks/visa_good_only.json)です。

### 不良を見逃したら、写真をコピーするだけ

見逃した不良の元の写真を `results/confirmed_bad/` へコピーしてください（`ng/` の画像を移しても構いません）。不良の場所を囲む必要はありません。`--watch` で動作中ならその場で、そうでなければ次の `run` で学習します。不良の写真がすでにあれば、最初から渡せます。

```bash
fmht inspect fit photos/good --bad photos/bad -o runs/part-a
```

| 見逃し / 過検出 | 良品の写真だけ | ＋不良 1 枚 | ＋3 枚 | ＋10 枚 |
|---|--:|--:|--:|--:|
| VisA 12 品種の平均 | 13% / 13% | 12% / 13% | 9% / 12% | **8% / 12%** |
| うち macaroni1 | 31% / 8% | 21% / 10% | 14% / 10% | **13% / 10%** |
| うち macaroni2 | 42% / 12% | 41% / 13% | 32% / 10% | **28% / 9%** |
| 電線 | 7% / 17% | 7% / 17% | 5% / 15% | **3% / 12%** |
| コイン | 18% / 27% | 15% / 26% | 13% / 26% | **8% / 24%** |
| 板金 | 0% / 20% | 0% / 14% | 0% / 10% | **0% / 8%** |

凍結した特徴の上で、不良の部分と「良品の中で一番怪しい部分」を見分ける小さな線形ヘッドを、CPU で 1 秒もかからずに学習します。良品との違いに上乗せする形なので、教えていない種類の不良も引き続き探します。電線で片方の種類だけを教えたとき、もう片方の見逃しはほぼ変わりませんでした（10% → 8%、3% → 4%）。
不良の写真は無作為に選んで 4 回繰り返し、教えていない写真で判定しました。設定は VisA で選び、電線・コイン・板金は確認だけに使っています。良品を誤って不良として教えた場合、取り消すには `fit` のやり直しが必要です。[生データ](docs/benchmarks/known_defects.json)

### 大きいモデルにすれば見逃しは減るか：品種によります

```bash
fmht inspect fit photos/good -o runs/part-a-precise --backbone dinov2-b --image-size 672
```

| 見逃し / 過検出 | 標準（S、448 px） | S、672 px | B、672 px |
|---|--:|--:|--:|
| VisA 12 品種の平均 | 14% / 13% | 11% / 12% | **9% / 11%** |
| 電線の皮むき | **5% / 20%** | 5% / 18% | 20% / 15% |
| コイン | 22% / 28% | 18% / 35% | 32% / 18% |
| 板金 | 0% / 20% | 0% / 20% | 0% / 20% |
| 1 枚の時間（4 コア CPU） | 0.4 秒 | 未測定 | 2.8 秒 |

大きい設定は VisA で見つけたもので、VisA では効きます。特に小さい部品で効きました（macaroni2 の見逃しは 35% → 15%）。一方、設定選びに使っていない電線とコインでは、見逃しが**増えました**。そのため標準設定は変えていません。小さい部品では試す価値があるので、両方を `fit` し、自分の写真で `fmht inspect test` の結果を比べて選んでください。
品種ごとに良品・不良品 40 枚ずつの測定なので、1 品種での 10 ポイント程度の差は偶然でも起こります。途中の層の特徴を混ぜる方法や、採点の仕方を変える方法は効果がありませんでした。[生データ](docs/benchmarks/inspect_precise.json)

### 基盤モデルは必要か

どの部品にも必要なわけではありませんが、最初に選ぶなら一番無難です。同じ仕組みのまま、特徴を取り出すモデルだけを替えて比べました（AUROC × 100。100 が完璧、50 が当てずっぽう）。

| 特徴を取り出すモデル | 平均 | 基板 | カシューナッツ | ろうそく | マカロニ | 電線 |
|---|--:|--:|--:|--:|--:|--:|
| DINOv2-S（基盤モデル、標準設定） | **93** | 95 | 95 | 91 | 88 | 94 |
| DeiT-S（同じ大きさ、ImageNet の分類で学習） | **85** | 92 | 96 | 89 | 66 | 80 |
| WideResNet-50（ImageNet） | **84** | 83 | 94 | 77 | 90 | 78 |
| ResNet-18（ImageNet） | **79** | 90 | 88 | 79 | 69 | 71 |
| AI なし（画素の比較） | **75** | 85 | 95 | 70 | 62 | 62 |
| 学習していない DINOv2-S | **74** | 83 | 93 | 71 | 63 | 61 |

背景が一定で違いがはっきりしたカシューナッツなら、AI なしでも並びます。差が出るのは電線のような難しい物で、5 品種すべてで 88 以上だったのは DINOv2-S だけでした。効いているのは事前学習で、構造が同じでも学習していなければ AI なしと変わりません。

品種ごとに良品 25 枚を覚え、良品と不良品を 40 枚ずつ判定した小さな比較なので、数ポイントの差は誤差の範囲です。検査の仕組みは DINOv2 で調整しており、ResNet は一般的な設定の 256 px（他は 448〜512 px）で見ているため、どちらも DINOv2 に有利に働きます。1 種類の部品の不良写真を多数集めて専用モデルを学習させる方法は、測っていません。再現は [`scripts/bench_inspect_models.py`](scripts/bench_inspect_models.py)、生データは[こちら](docs/benchmarks/inspect_models.json)です。

### 良品なのに NG になったら、画像を移すだけ

`results/ng/` の画像を `results/confirmed_good/` へ移してください。`--watch` で動作中ならその場で（そうでなければ次の `run` で）元の写真を学習し、似た良品は OK になります。

| | 見逃し（取り込みなし） | 過検出（取り込みなし） | 見逃し（取り込みあり） | 過検出（取り込みあり） |
|---|--:|--:|--:|--:|
| 電線 | 7% | 23% | 7% | 16% |
| コイン | 21% | 26% | 20% | 18% |
| 板金 カメラ1 | 0% | 43% | 0% | 15% |
| 板金 カメラ2 | 0% | 40% | 0% | 7% |
| VisA 12 品種平均 | 13% | 13% | 13% | 13% |

写真が 1 枚ずつ届き、判定した後に、過検出をすべて人が確認したと仮定したシミュレーションです。見え方が時間とともに変わる現場で効き、変わらない場合（VisA）はほとんど効きません。
確認した写真でしきい値が上がることはありません。上げる方式では見逃しが明らかに増えました（コインで 21% → 36%）。
注意点が 2 つあります。不良を誤って確認すると良品として覚えてしまい、取り消すには `fit` のやり直しが必要です。また、確認が 200 枚に達したら、最近の良品で `fit` し直してください。[生データ](docs/benchmarks/confirmed_good.json)

### 調整に使っていない 3 つのデータでの結果

初期設定のまま、実物を撮影した CC BY 4.0 のデータで測りました。

| データ | 良品写真 | 見逃し | 過検出 | AUROC |
|---|--:|--:|--:|--:|
| [皮むき電線](https://zenodo.org/records/16686806)（複数の色が混在） | 50 枚 | 7% | 23% | 0.942 |
| | 200 枚 | 13% | 16% | 0.927 |
| [量産ラインのコイン](https://zenodo.org/records/18773634)（表裏が混在） | 50 枚 | 21% | 26% | 0.865 |
| | 200 枚 | 22% | 12% | 0.915 |
| [板金の割れ](https://zenodo.org/records/18731788)（カメラ 2 台、1 台ごとに学習） | 最初の 50 枚 | 0% | 41% | 0.998 以上 |
| | 時間全体から 50 枚 | 1% 未満 | 12% | 0.994 以上 |

- **良品は時間帯をまたいで撮ってください。** 板金で最初の 50 枚だけを使うと、後の写真の過検出は最初の 3 分の 1 で 41 枚中 6 枚、最後の 3 分の 1 で 40 枚中 21 枚に増えました。見え方が時間とともに変わるためです。「時間全体から」の行は、これに気づいた後で測りました。
- 板金とコインは良品と不良品の撮影時期が違うため、不良そのものではなく撮影条件の差を拾っている可能性があります。甘めの数字と考えてください。3 つの中では電線が最も素直なデータです。

[生データ](docs/benchmarks/public_good_only.json)

## ロボット方策（行動クローニング）

```bash
fmht demo-data reach data/reach
fmht extract dinov2-s episodes:data/reach --chunk 8 --out feats/reach
fmht train --train feats/reach/train --head mlp --history 2 --epochs 60 --out runs/reach
fmht latency runs/reach
```

### LeRobot データセット

Hub 上の LeRobot データセット（codebase v3.0 / v2.x、動画・画像どちらの形式も）をそのまま読み込めます。
`lerobot` パッケージ本体は不要です（pyarrow と PyAV で直接読みます）。

```bash
pip install "foundation-model-head-training[hf,lerobot]"
fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --out feats/pusht
fmht train --train feats/pusht/train --head mlp --history 2 --out runs/pusht
```

- 各フレームのターゲットは、そのフレームからの行動チャンク（`--chunk`）です。
- `observation.state` は `state` 入力になります。
- 検証データはエピソード単位で分割します。
- マルチカメラのデータセットは、`--camera` ごとに抽出してから融合して学習します。

### PushT シミュレータでの閉ループ評価

[`examples/pusht_closed_loop.py`](examples/pusht_closed_loop.py) で、Diffusion Policy と同じ流儀で評価しました。
- データ: `lerobot/pusht` の全 206 デモ
- 特徴量: 凍結 DINOv2-S
- 試行: 同じ初期状態 50 個から、最大 300 ステップ
- 行動: 16 ステップ先まで予測し、先頭 *n* ステップを実行

| 方策 | 平均最大カバレッジ（8 ステップ実行） | 同（16 ステップ実行） |
|---|---|---|
| 何もしない | 0.081 | - |
| 状態のみ `ridge` | 0.096 | - |
| DINOv2-S + `ridge` | 0.134 | 0.154 |
| DINOv2-S + `mlp` | 0.137 | 0.151 |
| DINOv2-S + `flow`（サンプリング） | 0.267 | 0.335 |
| 16×16 パッチ（PCA 64）+ spatial softmax 32 点 + `flow` | - | **0.424**（50 回中 2 回成功） |
| 同上 + LoRA 段階 2（ブロック 8〜11、2 エポック） | - | 0.418（50 回中 1 回） |
| 同上 + LoRA 段階 2（ブロック 8〜11、6 エポック、サンプリング、エポック 2〜6 の範囲） | - | 0.43〜0.53 |
| 同上 + LoRA 段階 2（ブロック **4〜11**、8 エポック、サンプリング、エポック 3〜7 の範囲） | - | 0.55〜0.61（最大 50 回中 5 回成功） |

上の表は同じ 50 個の初期状態でチェックポイントを選んでいるので楽観的です。150 個の初期状態（seed 0〜149）で確認すると次のとおりです。

| 方策（16 ステップ実行） | 平均最大カバレッジ | 成功 |
|---|---|---|
| キーポイント + `flow`、凍結 | 0.385 | 150 回中 5 回 |
| キーポイント + `flow`、凍結、サンプリング | 0.431 | 150 回中 3 回 |
| キーポイント + `flow` + LoRA ブロック 4〜11（8 エポック中 5 エポック目）、サンプリング | **0.527** | **150 回中 10 回** |

- **位置情報が最も効きます。** 全解像度のパッチトークンから spatial softmax で 32 個のキーポイントを取り出すと、flow ヘッドのカバレッジは 0.30 から 0.42 に上がり、初めて成功しました（50 回中 2 回）。
- **それでも成功はまれです（0〜2/50）。** End-to-end で学習する方策はこのタスクで 0.7〜0.9 程度に達します。凍結特徴量だけでは、接触を伴う押し操作に必要な精度が足りません。
- **デモは多峰的です。** 回帰ヘッドは複数の回り込み方を平均してしまい、T 字の前で迷います。フローマッチングヘッドのサンプリングは 1 つの方法に決めて動くので、カバレッジが約 2 倍になりました。
- **LoRA 段階 2 は、十分な数のブロックを適応させると効きます。** ブロック 8〜11 を 2 エポックでは変化がありませんでした。layer 3 のトークンをキャッシュしてブロック 4〜11 を適応させると、150 回の評価でサンプリング時のカバレッジが 0.43 → 0.53、成功が 3 回 → 10 回に増えました。学習は 8 エポックで 3.4 時間（4 vCPU）でしたが、改善は 3 エポック目（約 75 分）で出ていました。確かな改善ですが、end-to-end の方策（0.7〜0.9）にはまだ届きません。
- **チェックポイントは閉ループで選び、別の seed で確かめます。** 検証 flow loss はエポック 3 で最小になり、その後は上がりました。一方で chunk MAE は下がり続け、制御性能はエポック 4〜6 で最良でした。そのため `--save-epochs` で全エポックを保存できます。50 回の評価で多数のチェックポイントから最良を選ぶと過大評価になり、50 回で 0.61 だったものは 150 回では 0.53 でした。
- **オフラインの誤差は制御性能を予測しません。** 行動 MAE がほぼ同じ `mlp` と `flow` でも、閉ループでは大きな差が出ました。

### 段階 2: 上位ブロックの LoRA

凍結特徴量で頭打ちになったら、キャッシュ前提の流れのままバックボーンの上の方だけを微調整できます。途中の層のトークンを一度だけ保存し、その上のブロックに LoRA を付けて最良のヘッドと一緒に学習します。下のブロックは再計算しないので、1 ステップの計算量はモデル全体の順伝播 1 回程度で、CPU でも回せます。

```bash
fmht extract dinov2-s lerobot:lerobot/pusht --chunk 16 --pool tokens --layers 7 --out feats/tok7
fmht finetune runs/pusht/flow-kp feats/tok7 --out runs/pusht/flow-kp-lora --epochs 3 --save-epochs
fmht predict runs/pusht/flow-kp-lora frame.png    # LoRA はバックボーンに合成されます
```

出力は普通の run ディレクトリです。読み込み時に LoRA を重みへ合成するので、`Predictor`・`PolicyRunner`・`fmht export --full` はそのまま使え、推論も遅くなりません。エポック 0（出発点のヘッド）も含めて最良のエポックを残します。

### 3D シミュレーション（MuJoCo）

[`examples/mujoco_reach3d.py`](examples/mujoco_reach3d.py) は言語条件付きの小さな 3D タスクです。3 関節のアームの前に赤・緑・青のボールがランダムに置かれ、指示文がそのうち 1 つを指定します。デモはスクリプトのエキスパート（IK と速度制限付き関節制御、DART ノイズ付き）で作ります。方策の入力は 224 px のカメラ画像・関節角・指示文です。50 個の未見シーンでの結果（凍結 DINOv2-S、4 vCPU）:

| デモ数 | ヘッド | 成功率 | 最終距離の平均 |
|---|---|---|---|
| 200 | `ridge`（指示との交差項あり） | 52% | 0.144 m |
| 200 | spatial softmax 32 点 + `mlp` / `flow` | 16% / 28% | 0.35 / 0.29 m |
| 800 | `ridge`（学習 5 秒） | 50% | 0.141 m |
| 800 | cls + mean の `mlp`（学習 106 秒） | 58% | 0.132 m |
| 800 | 同上 + LoRA 段階 2（ブロック 4〜11、3 エポック、2.1 時間、全エポック） | **62%** | 0.111 m |

150 個の未見シーンでは、段階 2 で `mlp` 方策の成功率が 58% → **64%**、最終距離が 0.143 → 0.120 m になりました。どのエポックでも同じ方向に改善しましたが、150 シーンでは差は標準誤差 1 つ分ほどです。大きな飛躍ではなく、小さいが一貫した改善です。オフラインの検証誤差はほとんど変わりませんでした（行動 MAE 0.042 → 0.041）。layer 3 のトークンは 4 万フレームで 7.5 GB あるので、メモリマップで読みました（`--memmap`）。

**ここでは DAgger のほうが効き、凍結特徴量なら低コストです。** 各ラウンドで、現在の方策が 200 個の新しいシーンを動かします。エキスパートは、方策が訪れたすべての状態に、その状態からの 8 ステップのチャンクをラベルとして付けます（エピソードファイルの `action_chunks`）。特徴量を抽出するのは新しいフレームだけで、1 ラウンド約 8 分です。それをストアに結合し（`fmht store merge`）、ヘッドを約 3 分で再学習します。同じ 150 個の未見シーンでの結果:

| DAgger ラウンド | 0（デモ 800 本） | 1 | 2 | 3 |
|---|---|---|---|---|
| 成功率 | 58% | 53% | 63% | **66%** |
| 最終距離の平均 | 0.143 m | 0.143 m | 0.115 m | **0.096 m** |

ラベルは、各フレームでのエキスパート自身のチャンクにしてください。最初は方策が通った経路に沿って連続するラベルをつなげていましたが、方策が止まった場所ではそのチャンクが「止まれ」を教えてしまい、1 ラウンドで 52% に下がりました。

失敗のほとんどは正しいボールに向かって手前で止まるもので、別のボールに行く失敗はまれです。キーポイントのヘッドはオフライン誤差が最小なのに閉ループでは最悪で、情報不足ではなく誤差の蓄積が原因です。

両腕の ALOHA キューブ受け渡し（`gym-aloha`、スクリプトのデモ 50 本）も試しましたが、凍結特徴量では報酬 0 でした。上からのカメラではキューブが数ピクセルしかなく、224 px でも 448 px でも位置を捉えられません。end-to-end か段階 2 の学習が必要です。[`examples/aloha_closed_loop.py`](examples/aloha_closed_loop.py) は出発点として残してあります。

### 言語条件付き方策

データに複数の指示文があると、方策ヘッドに `task_onehot` 入力が自動で加わります。

- 線形系ヘッド（`ridge` / `logreg` / `linear`）は、特徴量と指示文の積を使います。共通の読み出しに加えて、指示文ごとの読み出しを持つ形です。
- `mlp` は FiLM で隠れ層を指示文に応じて変調します。

「**赤い**ゴールへ行け」という目標は、ゴール位置については線形です。
ただし、どのゴールを使うかは指示文で決まるため、単純な連結では表現できません。

```bash
fmht demo-data reach data/reach_lang --goals 2
fmht extract dinov2-s episodes:data/reach_lang --chunk 8 --out feats/reach_lang
fmht train --train feats/reach_lang/train --head ridge --out runs/reach_lang
```

[`examples/language_reach_policy.py`](examples/language_reach_policy.py) で閉ループ評価しました。
条件は、デモ 160 本、2 つのゴールが常に見えている環境、凍結した DINOv2-S と `ridge` です。
12 試行の結果、指示文がないと平均最終距離 0.278 で、指示されたゴールへの到達は 3 回、もう一方のゴールへの到達も 3 回でした。
指示文を与えると、最終距離は **0.086**、指示されたゴールへの到達は **7 回**、もう一方のゴールへの到達は 0 回でした。

### その他の機能

```bash
fmht train --train feats/pusht/train --head flow --out runs/pusht-flow   # 多峰的な行動をサンプリング
fmht store compress feats/x/train feats/x_pca/train --field patch=64       # パッチトークンの PCA 圧縮
fmht store compress feats/x/val   feats/x_pca/val   --like feats/x_pca/train
fmht export runs/pets pets_full.onnx --full                                 # 画像から出力までを 1 つの ONNX に
fmht world feats/reach --field mean --kind bilinear                         # 特徴空間の世界モデル（実験的）
```

DINOv2-S のパッチトークン（8×8 グリッド、ロボット画像 4,800 フレーム）を 64 次元に PCA 圧縮すると、分散の 98.4% が残りました。
ストアは 233 MB から 45 MB に縮み、`ep` ヘッドの学習は 9 倍速くなりました（25.6 秒から 2.8 秒）。
検証用の行動 MAE は 0.0140 から 0.0149 になりました。

## CPU で効率よく回すコツ

1. まず `fmht estimate` で所要時間を見積もる
2. 解像度が最大の調整ポイント（`--image-size 160` で 224 px の約 2 倍速）
3. AVX512-BF16 や AMX に対応した CPU では `--precision bf16`
4. パッチトークンを保存するときは `--storage int8 --patch-grid 8`
5. ヘッドは `ridge` / `logreg` から始め、次に `linear` / `mlp` を `--sweep` 付きで、最後に `ep` / `attentive`

詳しいベンチマーク結果は [README.md](README.md#benchmarks) を、設計と関連研究の調査は [docs/design.md](docs/design.md) を参照してください。
