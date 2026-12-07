# ladder-qcd

Z₃ 格子ゲージ理論 + 2フレーバー staggered フェルミオン（2脚ラダー, 2+1 次元）で、
改良バリオンカレント（接合点密度）とフレーバー（I₃）密度を独立に追うためのコード。

単一バリオンの安定性、改良カレント、STAR 型の衝突観測量については [研究方針の監査](AUDIT.md) を参照。

## 模型（`z3ladder/ed.py` の docstring が正）

    H = - t Σ_{l,f} η_l (c†_{src,f} U_l c_{dst,f} + h.c.) + m Σ_{s,f} ε_s n_{s,f}
        + g_E Σ_l |E_l| - g_B Σ_p (U_p + U_p†) + U_dq Σ_s q_{s,u} q_{s,d}

- サイト s = 2i + a（i: 横木, a: 脚）、ε_s = (-1)^{i+a}、ε=+1 がクォークサイト
- E_l ∈ {-1, 0, +1}（Z₃ の対称な持ち上げ）、U_l は E を +1（mod 3）
- 電荷 q_{s,f} = n_{s,f} − (1−ε_s)/2、Gauss 則 (div E)_s ≡ q_s (mod 3)
- 改良バリオン密度 b̃_s = (q_s − (div E)_s)/3 ∈ ℤ（ノート式(28)のハミルトニアン版）
- naive バリオン密度 q_s/3、I₃ 密度 (q_u − q_d)/2、電荷 Q = (2q_u − q_d)/3 = N_u − B
- U_dq：オンサイト ud ダイクォーク（と反ダイクォーク）へのペナルティ（任意）

## 環境構築

```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## 使い方

```bash
.venv/bin/python -m pytest -q tests     # ブルートフォース比較・アイソスピン・整数性・DMRG と ED の照合
.venv/bin/python scripts/baryon_ground_state.py --L 4 --gE 1 --gB 0.5 --U 0 5 20       # ED
.venv/bin/python scripts/dmrg_baryon.py --L 7 --gE 1 --gB 0.5 --U 0 20 --chi 300       # DMRG
.venv/bin/python scripts/plot_profiles.py results/dmrg_L7_*.json -o results/dmrg_L7.png
```

結果は `results/` に PNG と JSON で出る（`results/logs/` は git 管理外）。
ED は L ≤ 4 が快適（L=4 の B=1 で 4.2万次元）。

DMRG（`z3ladder/dmrg.py`）は各サイトの Gauss 則を 2L 個の独立な Z₃ 保存量として持たせ、
ゲージ不変性を厳密に保つ（ペナルティ項なし）。L 偶数では B=1 基底状態が2重縮退するので奇数 L を使う。

## これまでの所見（2026-12-07, m=1, g_E=1, g_B=0.5）

- U_dq = 0：B=1 基底状態は「オンサイト ud ダイクォーク + クォーク」（P(q=2) ≈ 0.93）。
  b̃ はダイクォークのサイトに乗り（約86%）、I₃ は残りのクォークに乗る。
  接合点がアイソスカラー・ダイクォークに吸収された状態。
- U_dq ≫ 1：3クォークがばらけ、b̃=+1 の約40%が空サイト（Steiner 点）に出る。
  L=3 では (i,a)=(1,0) に b̃ ≈ 0.45、naive は各クォークサイトに 1/3 ずつ。I₃ は 1 個のクォークにほぼ完全に局在。
- L 偶数では B=1 基底状態が2重縮退（プロファイルは多重項で平均している）。

### DMRG, L=7（χ=300, m=1, g_B=0.5, `results/dmrg_L7_uud.png`）

- g_E=2, U_dq=20：3クォークが (0,0),(1,1),(2,0) に q/3 = 0.33 ずつ、接合点は空サイト (1,0) に
  P(b̃=+1)=0.73、I₃ は (1,1) に 0.49。接合点・クォーク・フレーバーの位置がすべて分かれた最もきれいな例。
  ただしバリオンが左端に局在しており、開放端に引き寄せられている可能性がある。
- g_E=1,2, U_dq=0：接合点の期待個数の大半（約1.0〜1.1）が q=2 サイト（ダイクォーク）に乗る。L=3,4 の ED と同じ傾向。
  g_E=2 では左右両端に分かれた重ね合わせ（端への束縛）。
- g_E=1, U_dq=20：未収束（正準形の誤差 1e-3、I₃ 分布が左右非対称）。χ を上げて再計算が必要。
