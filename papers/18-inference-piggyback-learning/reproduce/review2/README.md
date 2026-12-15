# review2 — v8 보강 실험

| 스크립트 | 원고 위치 | 결과 (`results/`) |
|---|---|---|
| `sketch_ghost.py`, `test_readout.py` | 명제 5 구현, 토이 코사인 | (화면 출력) |
| `e11_prop5.py` | §2.5 몬테카를로 검산, 그림 1a | `e11_prop5.json` |
| `run_readout_toys.py` | 표 4·5의 Read-out 행 | `toys_*_readout_*.json` |
| `equiv.py` | §5.1 쌍대 차이와 90% 구간 | `equiv.json` |
| `energy.py` | §2.5 작업집합, §5.4 실측 에너지 대조, 표 6 단위 | `energy.json` |
| `estimators_bench.c`, `tiled_bench.py` | 표 8, 그림 1b | `est_libm.json`, `est_fast.json`, `tiled.json` |
| `e9_ort.py` | §5.8 (수정 없는 onnxruntime 4비트 헤드) | `e9_ort.json` |
| `e8_gpt2.py`, `e8b_lr.py` | §5.9, 표 10 (파일 분리 평가) | `e8_gpt2.json`, `e8b_lr.json` |
| `e7_fresh.py`, `e10_lora.py` | §5.13, 표 13 | `e7_fresh.json`, `e10_lora.json` |
| `verify_v8.py` | 위 수치를 PDF와 위치 고정 대조 | — |

`estimators_bench.c`는 `../fused_bench.c`와 `../review/jvp_bench.c`가 필요합니다.

```sh
sed 's/int main(/int base_main(/' ../fused_bench.c > bench_base.c
sed 's/int main(/int jvp_main(/'  ../review/jvp_bench.c > jvp_base.c
gcc -O3 -march=native -mprefer-vector-width=128 estimators_bench.c -o est -lm && ./est 5 results/est_libm.json
python3 e7_fresh.py extract && python3 e7_fresh.py run && python3 e10_lora.py
python3 verify_v8.py ../../jair/paper18-jair-v8.pdf
```

알려진 문제(기존 코드): `../exp12_real_gpt2.py`의 자체 토크나이저 정규식은 `_`를 버립니다.
또 학습 300창과 평가 30창이 모두 `argparse.py` 한 파일에서 나옵니다. v8은 그 결과를 쓰지 않습니다.
`../../jair/verify_numbers.py`의 2단계(value space)는 무작위 수의 71–100%를 통과시키므로 검증 근거로 쓰지 마세요.
위치가 고정된 1단계 검사만 유효합니다.
