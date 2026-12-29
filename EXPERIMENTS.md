# Log de Experimentos — SpaniSLM Loop

Registro vivo de runs del equipo **Loop** sobre el dataset y examen oficial de [Parámetro Golfo](https://github.com/cervanteslabs/parametro-golfo) (`spanislm_bpb_heldout` v1.2, `prefix_token_id=1`, `0.40 ES + 0.20 CA + 0.20 GL + 0.20 EU`).

> **Regla:** un cambio cada vez, respetando el presupuesto de FLOPs (`6 × parámetros_ejecutados × tokens`) y reportando siempre **BPB vs FLOPs** y **BPB vs parámetros totales**.

---

## Minigolfo (`~3 × 10¹⁷` FLOPs)

| Run | Arquitectura | Params únicos | Capas ejec. | Tokens | 10 % | 25 % | 50 % | 75 % | **100 % (BPB ↓)** | Resumen |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`loop-modern-muon-wsd`** | `2+3×3+1` (`SwiGLU+QKNorm`, `r=0`, **Muon+WSD**) | **55.1 M (-44 %)** | 12 L | 500 M | **1.6093** | **1.3302** | **1.2399** | **1.1992** | **1.1253** | [json](results/minigolfo_loop_modern_muon_wsd.json) |
| `baseline` *(ref)* | Denso `12L` (`LN+GELU`, `K=1`, AdamW) | 97.6 M | 12 L | 500 M | 1.8543 | 1.4128 | 1.2650 | 1.1976 | **1.1688** | `parametro-golfo` |
| **`loop-recall-sandwich`** | `2+3×3+1` (`SwiGLU+QKNorm`, `r=0`, **RecallBridge+Sandwich**) | **56.2 M (-42 %)** | 12 L | 488 M | 1.7920 | 1.4012 | 1.2633 | 1.2013 | **1.1740** | [json](results/minigolfo_loop_recall_sandwich.json) |
| `loop-modern-rrt16` | `2+3×3+1` (`SwiGLU+QKNorm`, `r=16`, AdamW) | 57.2 M (-41 %) | 12 L | 490 M | 1.7944 | 1.3929 | 1.2635 | 1.2044 | 1.1790 | [json](results/minigolfo_loop_modern_rrt16_v2.json) |
| `loop-modern-puro` | `2+3×3+1` (`SwiGLU+QKNorm`, `r=0`, AdamW) | 55.1 M (-44 %) | 12 L | 500 M | 1.7907 | 1.3971 | 1.2660 | 1.2054 | 1.1793 | [json](results/minigolfo_loop_modern_puro.json) |
| `loop-puro-55m` | `2+3×3+1` (`LN+GELU`, `K=3, r=0`, AdamW) | 55.1 M (-44 %) | 12 L | 500 M | 1.8598 | 1.4205 | 1.2837 | 1.2198 | 1.1933 | [json](results/minigolfo_loop_puro_55m.json) |
| `loop-rrt16-v1` | `2+3×3+1` (`LN+GELU`, `K=3, r=16`, AdamW) | 56.9 M (-42 %) | 12 L | 491 M | 1.8641 | 1.4193 | 1.2899 | 1.2215 | 1.1943 | [json](results/minigolfo_loop_rrt16_v1.json) |
| `loop-recall-sandwich-vark` | `2+3×K+1` (**RecallBridge+Sandwich+VarK 1..5**, `E[K]=3.01`, eval `K=3`) | 56.2 M (-42 %) | 12 L *(media)* | 487 M | 1.9845 | 1.5603 | 1.3216 | 1.2449 | 1.2130 | [json](results/minigolfo_loop_recall_sandwich_vark.json) |
| `loop-puro-97m-k2` | `3+6×2+3` (`LN+GELU`, `K=2, r=0`) | 97.6 M | 18 L | 348 M | 2.0816 | 1.5725 | 1.3324 | 1.2475 | 1.2175 | [json](results/minigolfo_loop_puro_97m_k2.json) |
| `loop-puro-97m-k3` | `3+6×3+3` (`LN+GELU`, `K=3, r=0`) | 97.6 M | 24 L | 267 M | 2.2272 | 1.7943 | 1.4113 | 1.3102 | 1.2702 | [json](results/minigolfo_loop_puro_97m_k3.json) |

![Curvas y frontera de Pareto Minigolfo](docs/curva_minigolfo_v1_v2.png)

### Desglose por idioma (`ck_100`)

| Run | ES | CA | GL | EU | **Ponderado** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`loop-modern-muon-wsd`** *(55.1 M, Qwen3 HF)* | **1.0078** | **1.1262** | **1.1830** | **1.3017** | **1.1253** |
| `baseline` *(97.6 M)* | 1.0491 | 1.1735 | 1.2297 | 1.3424 | **1.1688** |
| **`loop-recall-sandwich`** *(56.2 M)* | **1.0532** | **1.1771** | **1.2334** | **1.3531** | **1.1740** |
| `loop-modern-rrt16` *(57.2 M)* | 1.0581 | 1.1817 | 1.2390 | 1.3581 | 1.1790 |
| `loop-modern-puro` *(55.1 M)* | 1.0579 | 1.1829 | 1.2394 | 1.3585 | 1.1793 |
| `loop-puro-55m` *(55.1 M)* | 1.0691 | 1.1988 | 1.2553 | 1.3743 | 1.1933 |
| `loop-rrt16-v1` *(56.9 M)* | 1.0703 | 1.1990 | 1.2573 | 1.3744 | 1.1943 |
| `loop-recall-sandwich-vark` *(56.2 M, eval K=3)* | 1.0883 | 1.2138 | 1.2749 | 1.3997 | 1.2130 |
| `loop-puro-97m-k2` *(97.6 M, 348 M tok)* | 1.0916 | 1.2218 | 1.2801 | 1.4022 | 1.2175 |
| `loop-puro-97m-k3` *(97.6 M, 267 M tok)* | 1.1379 | 1.2760 | 1.3352 | 1.4641 | 1.2702 |

---

## Extrapolación en profundidad (`K = 1..8`) y Halting Etapa 2 (BPB v1.2, 600 docs)

Evaluación con `src/eval_halting.py` (`prefix_token_id=1`, `bf16` sobre H200; JSONs en [halting_pareto_fixedk.json](results/halting_pareto_fixedk.json) y [halting_pareto_vark.json](results/halting_pareto_vark.json)):

| `K` | `loop-recall-sandwich` (`K=3` fijo) | Overthinking | `loop-recall-sandwich-vark` (`K ∈ [1..5]`) | Overthinking | FLOPs vs `K=3` |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.1344 | 0.0 % | **1.2511** | 0.0 % | 0.55× |
| 2 | 1.5568 | 17.7 % | **1.2253** | 29.2 % | 0.78× |
| 3 | **1.1834** | 24.0 % | 1.2220 | 38.6 % | 1.00× |
| 4 | 1.2887 | 59.8 % | **1.2216** | 41.7 % | 1.22× |
| 5 | 1.2626 | 69.8 % | **1.2216** | 43.3 % | 1.45× |
| 6 | 1.2931 | 74.0 % | **1.2216** | 44.2 % | 1.67× |
| 7 | 1.2878 | 75.5 % | **1.2216** | 44.7 % | 1.90× |
| 8 | 1.3219 | 77.5 % | **1.2216** | 45.1 % | 2.12× |

![Pareto BPB vs K medio — Variable K](docs/pareto_bpb_vs_k_vark.png)
![Extrapolación K=1..8 — K=3 fijo](docs/pareto_bpb_vs_k_fixedk.png)

---

## Conclusiones acumuladas

1. **Barrido de `K` a 97.6 M únicos (`K = 1 → 2 → 3`) bajo FLOPs fijos:** `1.1688` → `1.2175` → `1.2702`. Sacrificar tokens para meter más capas ejecutadas degrada el BPB de forma monótona.
2. **Loop puro (`r=0`) vs. RRT (`r=16`) a iguales FLOPs:** empate técnico tanto en `LN+GELU` (`1.1933` vs `1.1943`) como en `SwiGLU+QKNorm` (`1.1793` vs `1.1790`), con 2.1 M menos de parámetros únicos y +15 % de throughput.
3. **RecallBridge (`gated_concat`) + Sandwich Core Norm (Ablación A):** mejora **`-0.0053` BPB** sobre `loop-modern-puro` (`1.1793 → 1.1740`) en las cuatro lenguas, cerrando más de la mitad de la brecha frente al denso de 97.6 M todavía con `AdamW`.
4. **Entrenamiento con `K` variable (`1..5`, Ablación A+B) y Halting Etapa 2:**
   - El modelo `K=3` fijo colapsa fuera de su profundidad exacta (`2.1344` en `K=1`, `1.2887–1.3219` y hasta 77.5 % de *overthinking* en `K=4..8`).
   - El modelo `K` variable converge a un **punto fijo estable hasta `K=8`** (`1.2216` plano de `K=4` a `K=8`) y ya funciona a **`K=2` (`1.2253`, -22.4 % FLOPs)** y **`K=1` (`1.2511`, -44.9 % FLOPs)**.
   - El techo `Oracle BPB` (`1.1701` @ `K=3.29`, `1.1743` @ `K=2.01`) confirma que existe ~0.05 BPB de margen por token, pero el *halting* post-hoc (`KL`, `Latent Delta`, `Ouro`/`PonderNet` Etapa 2) sigue la envolvente de `fixed_k` → para capturar ese margen hace falta **enrutado por token en entrenamiento (*MoR*)**.
5. **Optimizador Muon + WSD (`1-sqrt`) sobre Loop puro (`55.1 M` únicos):** cae hasta **`1.1253` BPB** (`-0.0540` frente a `AdamW/Cosine` y **`-0.0435` por debajo del baseline denso de 97.6 M**), exportable nativamente a `Qwen3ForCausalLM` sin `trust_remote_code`.

## Próximos controles propuestos
- Combinar **RecallBridge + SandwichNorm + Muon + WSD** (y comparar frente a un denso moderno de 55 M y 98 M con Muon + WSD).
- *Layer-by-layer loop* (`1,1,1 → 2,2,2 → 3,3,3`) vs. *block loop* (`1,2,3 → 1,2,3 → 1,2,3`).
- Router de profundidad por token entrenado *end-to-end* (*Mixture-of-Recursions / MoR*) con KV compartido para capturar el hueco hacia el techo `Oracle BPB`.
