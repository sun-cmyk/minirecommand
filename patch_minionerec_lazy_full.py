from pathlib import Path


root = Path("/root/autodl-tmp/minionerec1/MiniOneRec_sports_sft")

data_path = root / "data.py"
sft_path = root / "sft.py"

(root / "data.py.bak_before_lazy_full").write_text(data_path.read_text())
(root / "sft.py.bak_before_lazy_full").write_text(sft_path.read_text())

data = data_path.read_text()
data = data.replace(
    "    def __getitem__(self, idx):\n        return self.inputs[idx]\n",
    "    def __getitem__(self, idx):\n"
    "        if self.inputs is None:\n"
    "            return self.pre(idx)\n"
    "        return self.inputs[idx]\n",
)

lazy_lines = []
for line in data.splitlines():
    if line.strip() == "self.get_inputs()":
        indent = line[: len(line) - len(line.lstrip())]
        lazy_lines.append(
            indent + 'if os.environ.get("MINIONEREC_LAZY_TOKENIZE") != "1":'
        )
        lazy_lines.append(indent + "    self.get_inputs()")
    else:
        lazy_lines.append(line)
data_path.write_text("\n".join(lazy_lines) + "\n")

sft = sft_path.read_text()
sft = sft.replace(
    "    sample: int = -1,\n    seed: int = 42,",
    "    sample: int = -1,\n    eval_sample: int = -1,\n    seed: int = 42,",
)
sft = sft.replace(
    "    val_data = SidSFTDataset(train_file=eval_file, tokenizer=tokenizer, "
    "max_len=cutoff_len,  sample=sample, seed=seed, category=category)",
    "    val_sample = eval_sample if eval_sample > 0 else sample\n"
    "    val_data = SidSFTDataset(train_file=eval_file, tokenizer=tokenizer, "
    "max_len=cutoff_len,  sample=val_sample, seed=seed, category=category)",
)

old = """    sample_frac = 1
    hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
    hf_train_dataset = hf_train_dataset.shuffle(seed=42).select(range(int(sample_frac * len(hf_train_dataset))))
    hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()}).shuffle(seed=seed)
    hf_val_dataset = hf_val_dataset.shuffle(seed=42)

    print(hf_train_dataset)
    print(hf_val_dataset)"""

new = """    if os.environ.get("MINIONEREC_LAZY_TOKENIZE") == "1":
        hf_train_dataset = train_data
        hf_val_dataset = val_data
        print(f"Using lazy torch datasets: train={len(hf_train_dataset)}, eval={len(hf_val_dataset)}")
    else:
        sample_frac = 1
        hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
        hf_train_dataset = hf_train_dataset.shuffle(seed=42).select(range(int(sample_frac * len(hf_train_dataset))))
        hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()}).shuffle(seed=seed)
        hf_val_dataset = hf_val_dataset.shuffle(seed=42)
        print(hf_train_dataset)
        print(hf_val_dataset)"""

if old not in sft:
    raise SystemExit("target block not found in sft.py")

sft_path.write_text(sft.replace(old, new))
