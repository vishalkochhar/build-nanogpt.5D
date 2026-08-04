
### Introduction

This project is based on an assignment from amazing Raj Dandekar and it contains implementation from scratch of the five dimensions of parallelism (DP, PP, CP, EP, TP) including Online Softmax and RingAttention. It also contains re-implementation of Karpathy's build-nanogpt (with some functions copied verbatim such as DataLoaderLite and get_lr), and uses edu_fineweb10B dataset. 

There are some missing pieces, which I plan to tackle next. First, for expert parallelism, I used a simple approach in which each GPU allocates output tensor for all the tokens and fills only those slots that are handled by its experts, while leaving others untouched, containing zeros. Then, finally, results across all the members of the EP group are all-reduced. There is wasted space corresponding to unhandled tokens, that I would like to remove in the next version. Secondly, it doesn't evaluate hellasswag.


### Installation dependencies (same as build-nanogpt)

1) Install torch, tiktoken, datasets
2) Extract FineWeb-Edu dataset by running
		`python fineweb.py`
3) Run training by specifying settings in a json file. Sample json files in json folder:
	`torchrun --nproc_per_node=8 Main.py <json-file-name>`

### Throughput

The table below shows throughput using data parallelism (DP) with one, two, four, and eight H200 GPUs. The dataset used was edu_fineweb10B.

| **Number Of GPUs** | **Tokens/Sec** | **Memory/GPU** | StrongScaling Efficiency |
| ------------------ | -------------- | -------------- | ------------------------ |
| 1                  | 366**K**       | 73 GB          | 1                        |
| 2                  | 703**K**       | 82 GB          | 0.960                    |
| 4                  | 1.38**M**      | 82 GB          | 0.942                    |
| 8                  | 2.75**M**      | 82 GB          | 0.939                    |

---

The table below shows throughput with different parallelism configurations on eight H200 GPUs:

| **Configuration**     | **toks/sec**  | **Memory/GPU** | **loss at step 50** |
| --------------------- | ------------- | -------------- | ------------------- |
| TP=2, EP=2, PP=2, K=2 | **97K-220K**  | 14 GB          | 9.17                |
| TP=2, CP=2, DP=2      | 540K          | 24 GB          | 8.93                |
| EP=4, PP=2, K=2       | **130K-260K** | 18 GB          | 9.06                |
| PP=4, DP=2            | 1.3M          | 9 GB           | 8.98                |
| TP=4, DP=2            | 903K          | 43.7 GB        | 8.95                |

---

### **Per GPU memory stays constant with Context Parallelism**

Doubling both sequence length and context parallelism (CP) kept per-GPU memory constant, as shown in the table below.

| **T** | **CP** | **GPU 1** | **GPU 2** | **GPU 3** | **GPU 4** | **GPU 5** | **GPU 6** | **GPU 7** | **GPU 8** |
| ----- | ------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| 512   | 2      | 18 GB     | 18 GB     |           |           |           |           |           |           |
| 1024  | 4      | 19 GB     | 18 GB     | 18 GB     | 18 GB     |           |           |           |           |
| 2048  | 8      | 22 GB     | 18 GB     | 18 GB     | 18 GB     | 18 GB     | 18 GB     | 18 GB     | 18 GB     |

---

### Loss Curves

Loss at $100_{th}$ iteration.

![](docs/LossCurves.png)

### Expert Load in Expert Parallelism


The following figure shows average router probability (P) and fraction of tokens dispatched (F) to each expert at step 50:

![](docs/EP_Load_F.png)
![](docs/EP_Load_P.png)

