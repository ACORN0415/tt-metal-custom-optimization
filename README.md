# tt-opt — Blackhole(TensixNeo)용 tt-metal 최적화 브랜치

[tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal) 위에 YOLO 계열 비전 모델이 많이 쓰는 연산
(conv2d, concat, slice, max_pool2d, matmul)을 빠르게 만드는 패치 33개(+ 정확성 보완 1개)를 얹은 브랜치입니다.
원본 README 는 [README.upstream.md](README.upstream.md) 에 있습니다.

- 기준 커밋: `4c605266` (upstream main)
- 라이선스: 원본과 같은 Apache-2.0
- 바뀐 동작은 대부분 환경변수 하나로 끌 수 있어, 같은 빌드에서 원본 경로와 바로 비교(A/B)할 수 있습니다.

![항목별 속도 향상](docs/tt-opt/speedup.svg)

## 1. 한눈에 보기

| 대상 (20코어) | 원본 | tt-opt | 배수 |
|---|---:|---:|---:|
| **YOLOv8n 전체 forward @320 (호스트 입력)** | 1,626,112* | 86,934 | **18.7×** |
| **YOLOv8n C2f 블록 @80 전체** | 136,105 | 29,366 | **4.63×** |
| YOLOv8n conv 20개 레이어 @320 | 981,583 | 377,956 | 2.60× |
| 같은 것, 120코어 | 454,142 | 165,397 | 2.75× |

- \* 전체 모델의 기준값은 순수 원본이 아니라 "환경변수로 끌 수 있는 패치를 모두 끈" 같은 빌드입니다(1·2·10·11·15번은 켜진 채). 연산(프로그램) 수 375 → 23, 출력 PCC 0.99998 이상. 벤치: `bench/yolo.py`(무작위 가중치, 백본+SPPF+넥+검출 헤드).
- 단위는 모두 **시뮬레이터 클럭**입니다(2장 참고). 실제 칩의 시간과 같지 않습니다.
- 결과가 원본과 비트 단위로 같은 패치는 표에 "비트 동일"로 적었습니다. 나머지는 PCC(상관계수) 0.9998 이상입니다.

![C2f 블록 누적 개선](docs/tt-opt/c2f_progress.svg)

## 2. 측정 방법

1. 실제 칩 대신 Tenstorrent 공개 기능 시뮬레이터 **ttsim v1.18.0**(`libttsim_bh.so`, Blackhole)에서 실행했습니다.
2. 시뮬레이터 클럭 함수를 감싸는 작은 래퍼로 연산(프로그램 실행) 단위 클럭을 셌습니다. 같은 입력이면 매번 같은 값이 나옵니다.
3. 호스트→장치 PCIe 전송은 시뮬레이터가 모델링하지 않습니다(0 클럭).
4. 코어 격자는 20코어(`TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=4,3`)와 120코어(전체) 두 가지입니다.
5. 정확도는 원래 경로 출력과의 비트 비교(`torch.equal`) 또는 PyTorch 기준값과의 PCC 로 확인했습니다.
6. **시뮬레이터 클럭은 사실상 RISC-V 명령 수입니다.** 직접 재 보니 NoC·DRAM 전송은 지연과 대역폭 없이 처리되고(2KB 페이지 읽기 = 명령 발행 32 클럭, 8KB 로컬 복사 = 24 클럭), 행렬곱도 타일당 1 클럭 안팎입니다(실제 칩은 HiFi4 기준 타일당 약 64 클럭). 그래서 **아래 배수를 실제 칩의 속도 향상으로 읽으면 안 됩니다.** 줄어든 것은 데이터 재배치와 연산 실행의 명령 수이고, 계산이 대부분인 conv 는 실제 칩에서 이득이 훨씬 작을 수 있습니다. 실제 칩에서 손해가 될 방법(같은 DRAM 뱅크로 몰기, 모든 코어가 가중치를 각자 읽기 등)은 시뮬레이터에서 빨라도 쓰지 않았습니다.
7. 빈 프로그램(커널 5개, CB 9개) 하나를 실행하는 데 약 1,000 클럭이 듭니다(대기 중인 코어가 256 클럭 단위로 깨어나는 시뮬레이터 특성 포함).

## 3. 패치 목록 — 무엇을, 어떻게, 얼마나

| # | 커밋 | 대상 | 원본의 문제 | 바꾼 방법 | 효과 (20코어) | 끄는 방법 |
|---|---|---|---|---|---|---|
| 1 | `b2d12851` | DRAM 뱅크 주소 계산 | 뱅크 수가 상수 12로 고정 | 컴파일 타임 magic 나눗셈(`const_divisor_magic<d>`)으로 임의 뱅크 수 지원 | 정확성(새 칩 구성) | — |
| 2 | `e657d59e` | `udivsi3_const_divisor` | 큰 입력에서 몫이 틀림 | 수정 + 장치 단위 테스트 | 정확성 | — |
| 3 | `ce2b3e1c` | conv2d 자동 샤딩 | L1 에 들어가도 WIDTH/BLOCK 샤딩을 고르는 경우 | L1 에 맞으면 HEIGHT 우선, 넓거나 정렬 안 된 1x1 은 샤딩 | 4번과 합쳐 conv 20개 레이어 981,583 → 377,956 (2.60×) | `TT_CONV_AUTO_SHARD_POLICY=min_l1` |
| 4 | `b59310fc` | 첫 conv(3→16, 3x3/s2) | 채널 3개로 코어 활용이 매우 낮음 | 호스트에서 space-to-depth 로 접어 12채널 2x2/s1 로 변환, DRAM 경로 가중치 접기 버그 수정 | 591,527 → 165,888 (3.57×) | `TT_CONV_HOST_STEM_FOLD=0` |
| 5 | `d51ae17a` | 타일 concat | 폭이 32의 배수가 아니면 untilize → concat → tilize | 폭이 16의 배수면 16x16 면(face) 단위 NoC 복사로 바로 조립 | 51,972 → 6,920 (7.5×, 비트 동일) | `TT_CONCAT_FACE_PATH=0` |
| 6 | `b1c3522c` | max_pool2d 5x5 이상 | 창 k×k 를 매 출력마다 k² 번 비교 | 1×k 행 → k×1 열 두 번으로 분리(k² → 2k 비교) | SPPF @640 349,443 → 112,897 (3.1×, 비트 동일) | `TT_MAXPOOL_SEPARABLE=0` |
| 7 | `0b700825` | last-dim slice | 채널 분할(C2f)도 일반 경로(행 단위) | 16 정렬 slice 를 5번의 면 복사 프로그램으로 | 80,129 → 4,103 (19.5×, 비트 동일) | `TT_SLICE_FACE_PATH=0` |
| 8 | `f895b6ec` | DRAM 입력 conv | 한 번에 L1 에 들어가도 4D reshape(타일 재배치) 후 분할 경로 | 분할이 1장이면 평탄한 입력 그대로 L1 conv 실행 | 3x3 conv 80x80x16 14,613 → 7,445 | `TT_CONV_DRAM_SINGLE_SLICE_DIRECT=0` |
| 9 | `d6ff4136` | 1x1 conv(행렬곱) | 활성화(SiLU)가 별도 연산, 타일 입력도 샤딩 복사 | interleaved 행렬곱에 활성화 합치기, 이미 타일인 입력은 샤딩 안 함 | 1x1 conv 6개 21,501 → 13,822 (120코어 1.92×, 비트 동일) | `TT_CONV_MM_FUSE_ACT=0`, `TT_CONV_MM_TILED_INTERLEAVED=0` |
| 10 | `d07e34ad` | matmul, K%32=16 | 마지막 K 타일을 다 읽고 기다린 뒤 원소 단위로 0 채움 | 데이터 면 0·2 만 읽고 면 1·3 은 L1 의 0 영역에서 NoC 복사, 전체 면 채우기는 32비트 저장 | K=48 7,433 → 2,312 (3.2×, 비트 동일) | — |
| 11 | `acccddfb` | matmul, K%32=1~15 | 10번이 K%32=16 만 처리 | 10번을 1~16 전체로 확장, 부분 열 채우기도 32비트 저장 | K=40 10,742 → 4,346 (2.5×, 비트 동일) | — |
| 12 | `637e398d` | DRAM 입력 conv | halo 뒤 항상 L1 재배치(Move) | L1 여유가 예상 사용량(CB 포함)의 2배 이상이면 생략 | 3x3 conv 하나당 약 510 감소 | `TT_CONV_DRAM_HALO_MOVE=1` |
| 13 | `2de1d0e0` | conv 입력 샤딩 | halo 앞에 InterleavedToSharded 연산이 따로 실행 | halo reader 가 각 코어 몫의 DRAM 타일을 직접 읽도록 halo 에 "가상 입력 샤드 설정"을 추가 | 3x3 conv 하나당 770~1,280 감소(11~19%, 비트 동일) | `TT_CONV_HALO_FUSED_INPUT=0` |
| 14 | `7344702e` | conv 출력 | conv 뒤에 ShardedToInterleaved 연산이 따로 실행 | 호스트가 DRAM 출력 텐서를 미리 만들어 넘기고, conv 의 writer 커널이 끝에서 자기 샤드(연속 타일 구간)를 DRAM 페이지로 직접 씀 | 3x3 conv 하나당 512~770 감소(8~21%, 비트 동일) | `TT_CONV_FUSED_DRAM_OUT=0` |
| 15 | `3c3b185a` | 5·7번 면 복사 프로그램 | 출력 밴드(32행) 하나마다 읽기 완료를 기다리고 writer 와 주고받음 | 밴드를 최대 8타일씩 묶어 한 번에 읽고 기다림, 빈 면은 L1 의 0 영역에서 NoC 로 복사 | C2f 분할 3,878 → 2,368, C2f concat 6,679 → 5,004 (비트 동일) | — |
| 16 | `b4d92041` | 잔차 덧셈(bottleneck shortcut) | conv 뒤에 add 연산이 따로 실행 | `ttnn.conv2d(..., residual_tensor=x)` 추가. writer 가 잔차 샤드를 읽고 compute 가 활성화 뒤 출력에 더해 14번 경로로 DRAM 에 씀. 합칠 수 없으면 따로 add | conv+add 770~1,530 감소(비트 동일), C2f 31,234 → 29,366 | `TT_CONV_FUSED_RESIDUAL=0` |
| 17 | `de2e5403` | stride 1 max pool (TILE 출력) | 출력 한 행마다 창을 tilize·reduce | 출력 32개씩: 창 위치마다 연속 32행을 모아 tilize, 창 타일들의 원소별 SFPU max | 5x5 풀 80x80 TILE 50,688 → 40,192, SPPF @10 34,559 → 32,255 (정확히 같음) | `TT_POOL_SLIDE=0` |
| 18 | `db192a65` | max_pool2d | 채널이 8타일로 나누어떨어지지 않으면 마지막 블록을 8타일 폭으로 써 출력 버퍼를 넘침(원본 버그). halo 뒤 Move | 마지막 블록을 실제 폭으로 다시 초기화(버그 수정). max pool 은 가장 낮은 L1 버퍼 아래 공간이 추정치의 2배 이상이면 Move 생략 | SPPF @10 32,255 → 31,231 | `TT_POOL_HALO_MOVE=1` |
| 19 | `ee03cb9d` | 입력(stem) conv | 호스트에서 접은 입력을 DRAM 에 올린 뒤 장치에서 샤딩(행 24바이트, 느린 경로) | 접은 입력을 평탄한 호스트 텐서로 두고 L1 conv 가 샤딩된 형태로 바로 업로드 | stem 3→16 @320 약 165k → 17.7k (비트 동일) | `TT_CONV_STEM_HOST_SHARD=0` |
| 20 | `b6e417e9` | halo → conv | 3×3 conv 마다 별도 halo 연산(untilize + gather) | conv 의 읽기·쓰기·계산 커널이 halo 일을 먼저 하고 세마포로 코어 간 완료 확인 | YOLO 292,096 → 282,112, 연산 155 → 117 (출력 비트 동일) | `TT_CONV_FUSED_HALO=0` |
| 21 | `d352e753` | tilize_with_val_padding | 패딩 행을 CPU 가 4바이트씩 채움(400×256 bf16 의 절반이 패딩) | 0 패딩은 L1 의 0 영역에서 NoC 로 복사 | 7,941 → 2,050 (같은 결과) | — |
| 22 | `b2d42b72` | 20번 halo 단계 | 입력 샤드를 다 읽은 뒤 untilize 시작 | 첫 블록만 먼저 읽어 넘기고 나머지를 읽음 | conv 당 0~280 감소 (비트 동일) | — |
| 23 | `354dc855` | 업샘플 (넥) | untilize → upsample → tilize 세 연산 | `ttnn.upsample_tiled`: 한 프로그램에서 입력 타일 행을 풀고, 출력 행마다 채널 전체를 한 번에 복사해 다시 타일화 | 10×10×256 5,632 → 2,315, 20×20×128 8,448 → 3,858 (비트 동일) | 새 API |
| 24 | `07be7fa6` | C2f concat·slice | 각 conv 출력을 slice 로 나누고 concat 으로 다시 붙임 | `ttnn.conv2d(output_tensor=, output_channel_offset=)`: 3×3 conv(14번 쓰기 경로)와 1×1 conv(matmul `out_column_offset`, 1D·2D)가 concat 버퍼의 채널 구간에 바로 씀. 모델 쪽은 concat([y, …]) 로 앞 절반 slice 제거 | YOLO 275,968 → 250,112, concat 14 → 6, slice 15 → 9 (비트 동일) | 새 API |
| 25 | `07be7fa6` | 입력(stem) conv | 19번: 접은 입력을 샤딩해 sliding-window conv | 채널 ≤ 4 인 호스트 이미지는 호스트에서 im2col(3×3×3 → 32열) 후 matmul 한 번 | stem 16.7k → 약 2.1k, YOLO 250,112 → 234,752 (PCC 0.99999) | `TT_CONV_STEM_HOST_IM2COL=0` |
| 26 | `07be7fa6` | 1×1 conv matmul | 자동 설정 | 코어당 출력 타일 행 ≥ 2 면 1D in1 멀티캐스트, K(≤ 6타일) 전체를 한 블록으로 | 80×80 32→32 1,290 → 1,094, 40×40 192→64 1,769 → 1,324 (비트 동일) | `TT_CONV_MM_TALL_1D=0` |
| 27 | `0fecd6cb` | 출력 행이 적고 채널이 넓은 conv | 자동 샤딩이 항상 height(10×10 출력이면 20코어 중 4개만 일함) | height 가 그리드의 ¼ 이하만 쓰고 출력 채널 ≥ 8타일이면 block 샤딩 | 128→256 s2 @20 10,240 → 7,168, 256→256 @10 17,655 → 8,961 (PCC 0.99998) | `TT_CONV_SMALL_NHW_BLOCK=0` |
| 28 | `0fecd6cb` | 넥 concat, upsample | concat 4개 | `upsample_tiled` 를 별도 device op 로 분리하고 입력·출력 채널 구간 지원. C2f·SPPF 출력, 다운샘플 conv, upsample 이 넥 concat 버퍼에 바로 씀. max pool 은 샤드가 타일 단위면 DRAM 입력을 halo 가 직접 읽음 | YOLO 230,912 → 227,840, concat 6 → 2 (비트 동일) | `TT_POOL_HALO_FUSED_INPUT=0` |
| 29 | `86223cd3` | SPPF max pool 3개 | max pool 체인 (I2S·halo·pool×2·S2I ×3) + concat | 새 연산 `ttnn.max_pool2d_cascade`: 5×5 pool 3개를 한 프로그램으로. 16채널(face 한 칸)씩 코어에 나눠 -inf 테두리를 붙인 행 우선 이미지로 L1 에 두고, compute 가 밀린 창을 32바이트 페이지 CB 의 오프셋으로 바로 읽어 SFPU max (복사 없음). 결과는 SPPF concat 버퍼의 채널 구간에 바로 쓰고 cv1 도 같은 버퍼에 씀 | 모델 안의 pool+concat 24,755 → 11,171, YOLO 227,840 → 214,272 (비트 동일) | yolo.py `SPPF_CASCADE=0` |
| 30 | `c1528228` | 3×3 conv (패딩 1, stride 1·2, 이미지 1장) | 샤딩 → halo 교환 → 출력 픽셀마다 3×3 창을 복사해 조립 → tilize → 행렬곱 → bias 를 따로 한 번 더 | 새 연산 `conv2d_flat`. 각 코어가 필요한 입력 타일 행을 DRAM 에서 직접 읽어(halo 교환 없음) 테두리 없는 평탄한 이미지로 풀고, 창 위치마다 **그 이미지의 오프셋 주소에서 바로 tilize**. 행 끝 픽셀만 0 으로 바꾼 사본이 테두리를 대신함. stride 2 는 픽셀 두 개를 한 묶음으로, 짝수·홀수 행만 나눔. bias·활성화·잔차는 DST 안에서 한 번에. 채널 구간 입력·잔차(`input_channel_offset`, `residual_channel_offset`)를 그대로 읽어 slice 11개·concat 1개가 사라짐. 조건에 맞는 `ttnn.conv2d` 가 자동으로 사용 | 38개 conv 147,427 → 66,928, YOLO 214,272 → 119,808. 샤딩 conv 와 비트 동일(전에 block 샤딩이던 형상은 누적 순서가 달라 PCC 0.99998) | `TT_CONV_FLAT=0` |
| 31 | `c1528228` | 1×1 conv | 행렬곱 연산(자동 설정) | 30번 연산에 1×1 추가: 입력 타일 행이 도착하는 대로 곱하고 bias·활성화·잔차까지 한 번에 | 80×80 32→32 1,366 → 1,179, YOLO 전체 비트 동일 | `TT_CONV_FLAT=0` |
| 32 | `138f01b4` | SPPF pool, 넥 upsample | 29번: pool 마다 창 5칸 비교, 결과 쓰기가 끝나야 다음 계산. 23번: 픽셀마다 나눗셈으로 원본 위치 계산 | 두 번째 pool 부터 {-2, 0, +2} 세 칸만 비교(앞 결과가 이미 5×5 최댓값이라 정확히 같음), 결과 쓰기를 다음 계산과 겹침. upsample 은 위치를 하나씩 전진하고 NoC 명령을 한 번만 설정 | SPPF 11,171 → 7,335, upsample 2개 6,034 → 4,578 (비트 동일). 30~32번 합쳐 YOLO 110,080 | — |
| 33 | `9208dca3` | 이어지는 conv 들 | conv 하나가 프로그램 하나(빈 프로그램도 약 1,000 클럭) | `with ttnn.conv2d_sequence():` 안의 연속된 `ttnn.conv2d`(30·31번 대상)를 모아 한 프로그램으로 실행. 단계마다 모든 코어가 DRAM 쓰기를 끝낸 뒤 다음으로 넘어가고, L1 은 다시 씀. 다른 연산·텐서 읽기·이벤트·trace 등이 끼어들면 모아 둔 conv 를 먼저 실행하므로 결과와 순서는 그대로 | YOLO 110,080 → 86,934, 프로그램 66 → 23 (비트 동일) | `conv2d_sequence` 를 쓰지 않음 |

### conv 하나가 어떻게 바뀌었나 (8·12·13·14번)

![conv 하나의 연산 구성](docs/tt-opt/conv_ops.svg)

- 8번 이전에는 이 앞에 4D reshape(약 7.3k 클럭)도 있었습니다.
- 14번 후 Conv2d 연산 자체는 DRAM 쓰기를 맡아 406 클럭 늘었지만, 연산 하나(1,306)가 빠져 conv 하나가 900 클럭 줄었습니다.
- 13·14번 결과(3x3, s=1/2, 20코어, 켬/끔 출력 비트 동일):

| conv | 13번 전 | 13번 후 | 14번 후 | 전체 감소 |
|---|---:|---:|---:|---:|
| 16→16 @80 | 6,911 | 5,885 | 5,115 | 26.0% |
| 32→32 @40 | 4,607 | 3,842 | 3,327 | 27.8% |
| 64→64 @20 | 4,609 | 3,840 | 3,072 | 33.3% |
| 16→32 @160 s2 | 7,936 | 6,659 | 5,887 | 25.8% |
| 64→64 @40 s2 | 4,352 | 3,584 | 2,816 | 35.3% |
| 128→128 @10 | 7,168 | 6,400 | 5,888 | 17.9% |
| 48→32 @25 | 4,608 | 3,840 | 3,073 | 33.3% |

### matmul 패딩 (10·11번)

![matmul K 패딩](docs/tt-opt/matmul_k.svg)

- K 가 32의 배수가 아니면 마지막 K 타일의 빈 열을 0 으로 채워야 합니다. 원본은 이 채우기를 원소 하나씩 해서 K=48 이 K=64 보다 5배 느렸습니다.
- 남은 차이(K=48 2,312 대 K=64 1,466)는 타일 하나를 네 번의 작은 NoC 전송으로 나눠 읽는 비용입니다.

## 4. 전체 결과표 (시뮬레이터 클럭)

| 대상 | 원본 | tt-opt | 배수 |
|---|---:|---:|---:|
| YOLOv8n conv 20개 레이어 @320, 20코어 | 981,583 | 377,956 | 2.60 |
| 같은 것, 120코어 | 454,142 | 165,397 | 2.75 |
| stem conv 3→16 3x3/s2 @320 | 591,527 | 165,888 | 3.57 |
| concat 80x80 [16,16,16] | 51,972 | 5,128 | 10.1 (비트 동일) |
| SPPF maxpool @640 (5x5 세 번) | 349,443 | 112,897 | 3.1 (비트 동일) |
| slice [1,1,6400,32] → [..,16:32] | 80,129 | 2,568 | 31.2 (비트 동일) |
| 3x3 conv 80x80x16, DRAM 입력 | 14,613 | 5,115 | 2.86 |
| **YOLOv8n C2f 블록 @80 전체** | 136,105 | 29,366 | **4.63** |
| 1x1 conv 6개 (타일 입력 + SiLU) | 21,501 | 13,822 | 1.56 (비트 동일) |
| 같은 것, 120코어 | 15,868 | 8,248 | 1.92 (비트 동일) |
| YOLOv8n SPPF 블록 @10 | 38,655 | 31,231 | 1.24 |
| matmul [6400,48]x[48,32] | 7,433 | 2,312 | 3.2 (비트 동일) |
| matmul [6400,40]x[40,32] | 10,742 | 4,346 | 2.5 (비트 동일) |
| matmul [400,144]x[144,128] | 3,900 | 1,788 | 2.2 (비트 동일) |

- conv 20개 레이어 수치는 1~6번 기준입니다(7~16번 이후 다시 재지 않았습니다).

## 5. 회귀 테스트 (ttsim, 전체 그리드, 33번까지 적용)

| 묶음 | 결과 | 실패 설명 |
|---|---|---|
| conv 전체 (`test_conv3d`, 2904채널 `test_conv_dram` 2개 제외) | 611 통과 / 0 실패 | 2904채널 2개는 시뮬레이터 속도 때문에 300초 제한을 넘김(원본 경로도 같음). `test_conv1d` 는 4·25번이 `padding_mode=Replicate` 까지 0 패딩으로 접던 버그를 찾아 `d742800a` 에서 고침 |
| 기본 기능 (`base_functionality`) | 6,224 통과 / 0 실패 | 수집 오류 1개 파일은 컨테이너에 uid 사용자가 없어서 |
| concat, slice, `test_linear` | 1,688 통과 / 1 실패 | 호스트 시간 비율을 재는 `..._cache_hit_is_o1`. 이전 버전에서도 같은 실패(시뮬레이터의 slow dispatch) |
| pool 전체 | 1,265 통과 / 1 실패 | `test_rotate`: 컨테이너에 uid 사용자가 없어서. 코드와 무관 |
| matmul 6개 파일 (19번 후) | 1,658 통과 / 0 실패 | — |
| slice·concat·slice_write (15번 후) | 1,667 통과 / 1 실패 | `test_slice_write_nd` TILE rank 8 의 300초 시간 초과. 시간 제한을 늘리면 켬·끔 모두 통과 |

- `test_conv3d` 는 원본 커널의 L1 내 겹침 복사를 시뮬레이터가 거부해 중단됩니다(이 브랜치는 conv3d 를 바꾸지 않음).

## 6. 써 보기

```bash
git clone -b tt-opt https://github.com/ACORN0415/tt-metal-custom-optimization.git
cd tt-metal-custom-optimization && ./build_metal.sh
# 시뮬레이터: ttsim 을 받은 뒤
export TT_METAL_SIMULATOR=/path/to/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1
# 특정 패치만 끄고 비교
TT_CONV_HALO_FUSED_INPUT=0 python3 my_model.py
```

## 7. 알려진 한계와 다음 일

1. 모든 수치는 시뮬레이터 기준입니다. 실제 Blackhole 칩 검증이 필요합니다.
2. avg pool 은 일부 구성(290채널, 3x3/s2, count_include_pad=False)에서 아직 출력 버퍼를 넘쳐 써서 Move 를 유지합니다.
3. 13·14번은 HEIGHT 샤딩 conv 에만 적용됩니다. BLOCK·WIDTH 샤딩과 activation reuse 경로는 원래대로 복사 연산을 씁니다.
4. K 나머지가 16 보다 큰 matmul(K=56: 3,509, K=64 는 1,466)은 아직 CPU 로 0 을 채웁니다. 블록 끝으로 모으기와 NoC 복사 두 방법을 시도했으나 효과가 없거나 더 느렸습니다.

그래프는 `python3 docs/tt-opt/make_charts.py` 로 다시 만들 수 있습니다.
