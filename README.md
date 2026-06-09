# Flexible Context Parallelism

This anonymous artifact contains the core implementation for Flexible Context
Parallelism (FCP), a dynamic context-parallel scheduler for heterogeneous
long-context LLM/MLLM training.

To adapt FCP to our hardware platform, we implemented it by extending
Megatron-LM, MindSpeed, and MindSpeed-MM.

## Usage

Place these files in a MindSpeed-MM/Megatron-compatible training tree with the
InternVL3 example configs and run:

```bash
bash launch_4node.sh
```

For a small synthetic-data smoke run, first replace
`examples/internvl3/hostfile.txt` with your 4 node IPs, then run:

```bash
bash run_minimal_synthetic.sh
```

## Citation

If you find this work helpful for your research, please cite our paper:

```bibtex
@misc{niu2026efficientscalingllmtraining,
      title={Efficient Scaling of LLM Training with Flexible Context Parallelism}, 
      author={Yifan Niu and Han Xiao and Dongyi Liu and Wei Zhou and Jia Li},
      year={2026},
      eprint={2602.21788},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2602.21788}, 
}
```