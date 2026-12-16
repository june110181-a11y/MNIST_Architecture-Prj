# MNIST_Architecture_Prj

## 학습 목표
- FPGA 기반 Streaming 및 Resource-sharing MLP 추론 가속기의 성능 비교 분석
- 전체적인 설계 개발 단계를 알고, 직접 구현해본다.
- Python에서 Pytorch를 사용해 AI 모델을 학습시키고 가중치를 추출한다.
- C언어로 AI inference 단계를 reference 모델로 구현한다.
- Verilog로 AI inference architecture를 구상하고 구현한다.
- 다양한 Architecture를 구현하여 성능을 비교 분석한다.

## 사용 보드
- Xilinx

## 목표 사양
### 공통 제약 조건 (Common Constraints)
| Category | Parameter | Specification |
|-----|-----|-----|
| Application | Dataset | MNIST |
| Model | Network Type | MLP |
| Model | 	Input Neuron | 784 |
| Model | 	Output Neuron | 10 |
| Model | Accuracy | 95%($\pm 1$%) |
| Timing | Operating Frequency | FPGA 참고 |
| Precision | Weight Bit Width | 동일 조건 |
| Precision | Activation Bit Width | 	동일 조건 |
| Verification | 	Test Dataset | 동일 Dataset |
| Verification | Weight / Bias | 	동일 Parameter |


### 최적화 목표 (Optimization Objectives)
| Category | Parameter | Specification | 단위 |
|-----|-----|-----| -----|
| Performance | 	Inference Latency | Minimize | 	µs/Image |
| Performance | 	Layer Latency | Minimize | Cycle |
| Performance | 	Initiation Interval (II) | Minimize | 	Cycle |
| Performance | Throughput | Maximize |	Image/s | 
| Resource | 	DSP Usage | 보드 최대 | # |
| Resource | 	LUT Usage | Minimize | # |
| Resource | 	FF Usage | Minimize | # |
| Efficiency | Memory Access | Minimize | Byte/Image |

## Experiment 3 — 아키텍처별 최대 성능 비교 (Peak-performance Comparison)
비교 성능
- PPA, Latency, Throughput, Slack, II, stage별 균형.


## 사용 Tools
- vivado(Verilog HDL)
- Thonny(Python/Pytorch)
- Visual Studio(C)



### Python

### C

### Verilog



