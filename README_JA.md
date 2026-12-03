# uma-mlx

[English](README.md) | 日本語

uma-mlx は、Meta の機械学習ポテンシャル UMA を、MLX を使って Apple Silicon の GPU で動かします。検証には `uma-s-1p2p1` を使いました。分子や結晶の構造最適化が、CPU で動く公式の fairchem 実装の約 10 分の 1 の時間で終わります。エネルギーと力は公式実装と 3e-6 eV、1e-5 eV/Å 以内で一致します。詳しくは[検証](#検証)の節を見てください。

## 初回のセットアップ

```bash
git clone https://github.com/facebookresearch/fairchem third_party/fairchem
git -C third_party/fairchem checkout 1d408a1
uv sync
uv run uma-mlx setup
```

`setup` は、fairchem のチェックポイントを MLX 用に変換し、`~/.cache/uma-mlx/` に保存します。ファイルは約 1.2 GB で、変換は 10 秒ほどで終わります。fairchem を使うのはこの手順だけで、以降の計算に torch や fairchem は要りません。オフラインの場合や Hugging Face にログインしていない場合は、`uv run uma-mlx setup path/to/uma-s-1p2p1.pt` のように手元の `.pt` ファイルのパスを渡してください。

どのディレクトリからでも `uma-mlx` を使いたい場合は、ツールとしてインストールします。

```bash
uv tool install --editable .
```

## コマンドラインで構造最適化する

```bash
uma-mlx relax aspirin.xyz                   # 分子。aspirin_relaxed.xyz に書き出す
uma-mlx relax conformers/*.xyz -o relaxed/  # 複数ファイル。モデルの読み込みは 1 回
uma-mlx relax benzene.cif --task omc        # 分子結晶。セルも最適化する
uma-mlx relax radical.xyz --spin 2 -v       # 二重項。各ステップを表示する
uma-mlx info                                # モデルとタスクの一覧
uma-mlx relax --help                        # すべてのオプション
```

入力には、xyz、extxyz、cif、POSCAR など、ASE が読める形式なら何でも使えます。

分子には、uma-mlx は Sella を内部座標で使います。結晶には LBFGS を使い、セルも一緒に最適化します。`--fix-cell` を付けると原子だけを動かし、`--symmetry` を付けると空間群を保ちます。

周期系の入力には `--task` が必要です。分子結晶には `omc`、無機物には `omat` を使います。分子の既定は `omol` です。

電荷とスピン多重度は `--charge` と `--spin` で指定します。指定しないときは、extxyz ファイルに書かれた値か、0 と 1 を使います。

結果は stdout に 1 構造 1 行で出ます。`--json` を付けると 1 行に 1 つの JSON オブジェクトになります。進捗は stderr に出ます。終了コードは、成功が 0、エラーが 1、使い方の誤りが 2、収束しなかった構造があるときが 3 です。

## Python から使う

```python
from uma_mlx import UMACalculator, relax

atoms.info.update(charge=0, spin=1)
atoms.calc = UMACalculator("uma-s-1p2p1", task_name="omol")
relax(atoms)  # CLI と同じ設定
```

MD などには、この計算機を ASE でそのまま使えます。計算機は 1 つのプロセスの中で使い回してください。コンパイル済みの処理が残るので、2 回目以降の呼び出しが速くなります。

## 検証

uma-mlx を、CPU で fp32 の計算をする公式の fairchem 実装と比べました。fairchem は各辺のまわりの回転角を呼び出しのたびに乱数で決めるので、公式実装自身の結果も呼び出しごとに 1e-6 eV ほど変わります。比較では、両方の実装でこの角度を 0 に固定しました。下の 1 点計算の比較は、`uv run pytest` で再現できます（`tests/test_vs_official.py`）。

エネルギーと力の 1 点計算:

| 系 | タスク | 原子数 | 電荷、スピン | \|ΔE\| (eV) | max \|ΔF\| (eV/Å) |
|---|---|---|---|---|---|
| 少し歪めた H₂O | omol | 3 | 0, 1 | 2.1e-7 | 1.9e-6 |
| OH⁻ | omol | 2 | −1, 1 | 6.4e-7 | 8.6e-8 |
| 二重項の CH₃ | omol | 4 | 0, 2 | 6.6e-7 | 6.0e-6 |
| 三重項の O₂ | omol | 2 | 0, 3 | 0 | 6.2e-7 |
| 孤立した Na⁺ | omol | 1 | 1, 1 | 1.6e-6 | 0 |
| 20 Å 離れた Ne 原子と H₂O | omol | 4 | 0, 1 | 2.9e-7 | 1.3e-6 |
| アスピリン | omol | 21 | 0, 1 | 1.8e-6 | 3.1e-6 |
| (H₂O)₃₀ | omol | 90 | 0, 1 | 2.1e-7 | 8.6e-6 |
| 少し歪めた CO₂ 結晶 | omc | 12 | 0, 0 | 1.5e-6 | 2.9e-6 |
| 2 方向だけ周期的な Cu(111) スラブ | omat | 36 | 0, 0 | 2.7e-6 | 3.6e-6 |

CO₂ 結晶では、セルをせん断変形させた場合も含めて、応力の差が 5.9e-8 eV/Å³ 以下でした。

構造最適化と MD:

- 同じ最適化手法を使えば、uma-mlx と公式実装は同じ構造にたどり着きます。アスピリン、イブプロフェン、アトルバスタチンを BFGS、LBFGS、FIRE、Sella で最適化したところ、最終構造の RMSD は 0.003 Å 以下、最終エネルギーの差は 0.8 meV 以下でした。
- ベンゼン結晶とペンタセン結晶をセルごと最適化すると、体積は公式実装と 0.2 Å³ 以内で一致しました。ベンゼンの最適化後のセル 461 Å³ は、4 K の実験値である約 462 Å³ と合います。
- (H₂O)₃₀ を時間刻み 0.5 fs で 1 ps NVE MD すると、全エネルギーはドリフトせず、7〜16 meV の範囲で揺らぎます。最終フレームでは、公式実装とのエネルギーの差が 3.2e-6 eV、力の差が 3.8e-6 eV/Å 以下でした。

## 速度

M4 Pro、メモリ 64 GB で計測しました。どちらの列も同じ最適化手法を使い、fmax は 0.01 eV/Å です。

| 構造 | 最適化手法 | 公式実装、CPU | uma-mlx |
|---|---|---|---|
| アスピリン、21 原子 | Sella | 1.49 s | 0.17 s |
| イブプロフェン、33 原子 | Sella | 2.87 s | 0.33 s |
| アトルバスタチン、76 原子 | Sella | 4.36 s | 0.60 s |
| アスピリン | BFGS | 7.34 s | 0.58 s |
| ベンゼン結晶、48 原子、セルも最適化 | LBFGS | 37.7 s | 約 3 s |
| ペンタセン結晶、72 原子、セルも最適化 | LBFGS | 38.9 s | 約 4 s |

力の計算 1 回あたりでは 10〜14 倍速くなります。Sella では全体の倍率が下がります。Sella 自身の CPU 処理は両者で同じだからです。(H₂O)₃₀ の MD は 1 ステップ 31 ms で、時間刻み 0.5 fs なら 1 日に 1.4 ns 進みます。これらの数値は `bench/opt_versus.py`、`bench/cryst_opt.py`、`bench/md_nve.py` で再現できます。

## 開発

| パス | 中身 |
|---|---|
| `src/uma_mlx/model.py` | モデル |
| `src/uma_mlx/kernels.py` | Metal カーネル |
| `src/uma_mlx/calculator.py` | ASE calculator |
| `src/uma_mlx/relax.py` | 構造最適化の設定 |
| `src/uma_mlx/padding.py` | 辺の数のパディング |
| `src/uma_mlx/convert.py` | チェックポイントの変換 |
| `src/uma_mlx/cli.py` | コマンドライン |
| `tests/test_vs_official.py` | 公式実装との一致の確認 |
| `tests/test_kernels.py` | Metal カーネルとその VJP を、密な MLX の参照実装と比べるテスト |
| `bench/` | ベンチマーク。`official.py` が比較用に公式実装の計算機を作る |
| [bench/README.md](bench/README.md) | 既定値の根拠になった測定と、試して不採用にした高速化 |
| `verify/` | 辺のパディングの CrossHair 契約と、カーネルの添字表の Lean 4 による証明 |
| `third_party/` | fairchem の clone。git では管理しない |

- `uv run pytest` はすべてのテストを約 20 秒で実行します（`lean` が PATH に無い場合、Lean 検証はスキップされます）。Apple Silicon の GPU と、変換済みのモデル（`uma-mlx setup`）が必要です。
- `uv run pytest -m "not official"` はモデル不要のテスト（Metal カーネルの VJP 検証を含む）を数秒で実行します。commit のたびに pre-commit が ty・ruff とあわせて実行します。
- `uv run crosshair check --analysis_kind=asserts verify/crosshair_padding.py` は、辺のパディングの契約をすべての非負整数について証明します。
- `nix shell . -c uv run pytest tests/test_lean_tables.py` は、`verify/lean/` の Lean 4 の証明を検査し、`kernels.py` の表が証明した表と一致することを確かめます。Lean のバージョンは `flake.nix` で固定しています。

## License

MIT です。モデルの一部は、同じく MIT の fairchem から移植しています。詳しくは [LICENSE](LICENSE) を見てください。

UMA の重みはこのリポジトリに含まれていません。重みは FAIR Chemistry License で配布されていて、`uma-mlx setup` で取得する前に、Hugging Face の [facebook/UMA](https://huggingface.co/facebook/UMA) でアクセスを申請する必要があります。
