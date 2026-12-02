"""Optional: tokenize a config's data on CPU into its tokenized_path, so the GPU job only loads it.
Same LlamaFactory code path as training; only deepspeed and bf16 (which do not affect tokenization) are turned off.

  WORK_DIR=/path/to/work python tokenize_data.py configs/9B_stage1.yaml [--num_proc 64]
"""
import argparse
import os

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--num_proc", type=int, default=0)
    a = p.parse_args()
    cfg = yaml.safe_load(os.path.expandvars(open(a.config).read()))
    cfg.pop("deepspeed", None)
    cfg["bf16"] = False
    if a.num_proc:
        cfg["preprocessing_num_workers"] = a.num_proc
    cfg["output_dir"] = "/tmp/tokenize_only_unused"
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer
    model_args, data_args, training_args, finetuning_args, _ = get_train_args(cfg)
    assert data_args.tokenized_path and not os.path.exists(data_args.tokenized_path), "tokenized_path exists"
    tokenizer_module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)
    module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    print({k: len(v) for k, v in module.items() if hasattr(v, "__len__")})


if __name__ == "__main__":
    main()
