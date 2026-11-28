# 3D_IMORI

4台のスマートフォンで撮ったシリケンイモリの動画から、体の外形を3次元復元し、腹部の黒斑候補の面積と配置を定量化する。慶良間諸島の阿嘉島・慶留間島・外地島で模様の島間差を調べるための計測手法を開発している。

2026年11月27日に解析した3匹は、腹部の切り出し、模様の計測、3次元復元の手法を確認するための予備データである。島間比較のコードは、撮影地と個体IDが確認された現地調査データを対象とする。

## 収録内容

| 場所 | 内容 |
|---|---|
| [source/](source/) | 打撃音による同期、校正、GrabCutによる輪郭抽出、腹部の正規化、黒斑候補と体の寸法の計測、Visual Hull |
| [results/](results/) | 個体別・フレーム別の集計、抽出位置、校正結果、3D復元の診断、4方向の代表画像 |
| [results/black_pattern_candidates/](results/black_pattern_candidates/) | フレームごとに抽出した黒斑候補の連結領域 |
| [results/repeatability/](results/repeatability/) | 同一個体の複数フレームでの計測値のばらつきとマスクの一致度 |
| [tools/](tools/) | 3匹を1枚に並べたSTL、イモリ２の4分割同期動画、ポスター画像の更新に使ったコード |
| [docs/analysis_20261127.md](docs/analysis_20261127.md) | 計測条件、結果表、参考値の扱い |
| [docs/artifacts.csv](docs/artifacts.csv) | 別保管する成果物の名前、サイズ、SHA-256 |

まず [3匹の集計表](results/summary_for_poster.csv) と [4方向の代表画像](results/four_views.jpg) を確認できる。撮影1は `22c47ee4`、イモリ２は `2f4ebdd1`、撮影3は `6f0b352f`。撮影IDと島の対応は確定していない。

## 解析を再実行する

Python 3.12を推奨。FFmpegとFFprobeをPATHに追加し、プロジェクトのルートで以下を実行する。仮想環境を使う場合は有効にしてから依存関係を入れる。OpenCVはArUcoを含む `opencv-contrib-python-headless` を使う。

```shell
python -m pip install -r requirements.txt
```

[元動画の一覧](results/source_frames.csv) にある撮影12本と校正4本を、元のファイル名のまま `videos/` に置く。撮影日時や現地の撮影場所を含む管理情報は、元動画と合わせて手元またはアクセスを限定した共有先に保存する。

```shell
python source/process_session.py videos results_new
python source/morphometry.py results_new
python source/four_masks.py results_new
python source/hull_trial.py results_new
```

`results_new/` には再計算値が入り、`results/` の保存済み集計と比較できる。ポスターに使用した一覧 `summary_for_poster.csv` は、複数の計測結果をまとめた保存済みの表。代表フレームの目視指定箇所と動画の対応は [source/session_config.json](source/session_config.json) にある。

[source/abdomen_geometry.py](source/abdomen_geometry.py) は、四肢の付け根を手がかりに腹部を切り出し、体軸に沿う共通座標を定義する。[source/abdomen_pattern_analysis.py](source/abdomen_pattern_analysis.py) は、腹部の黒斑候補を抽出し、面積率・位置・形状を計測する。同じ個体の複数フレームを比較する再現性確認と、現地調査用の島間比較も含む。

### STLと同期動画を再出力する

```shell
python tools/make_print_plate.py results_new/visual_hull newt_3_on_one_plate.stl
python tools/edit_capture2_video.py videos results_new newt_capture2_synchronized_4views.mp4
```

動画出力には日本語フォントが必要。LinuxではNoto Sans CJKとDejaVu Sans、WindowsではメイリオとConsolasを参照する。ポスターの更新スクリプトは元のPowerPointと解析の全出力が必要で、元スライドの図形構成に依存する。実行する場合は `requirements-poster.txt` を使う。
