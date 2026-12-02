# Exported from "RAG plus QLora.ipynb" (MIC RAG vs. CMVA, Kaggle). Lines starting with
# "# [notebook magic]" were shell/magic commands in the notebook; run them in a terminal if needed.
# Run the section files in order (01 -> 10): later sections use variables defined earlier.

# ## 7. QLoRA fine-tune: with vs. without retrieval
# 
# The 3B model is fine-tuned twice (QLoRA, 4-bit NF4, r = 16) on the same 4,000 train rows, target = MIC's answer `A`:
# - `sft_no_rag`: prompt = moral profile + short-reply instruction
# - `sft_rag_stance`: prompt = the `rag_stance_short` prompt (retrieved rules + example replies + stance). Same-question records are excluded from training retrieval.
# 
# Train data, test prompts, adapters and replies are all cached in `mic_rag_cache/sft/`. If anything needs training or generating, Ollama is stopped to free the GPU (section 9 restarts it); if everything is cached, this section only loads files.

# %% ===== Cell 9 (section 7) =====
SFT_VARIANTS = ['sft_no_rag', 'sft_rag_stance']
EX_CHARS = 300          # clip example questions/answers so prompts fit in MAX_LEN tokens
SFT_DIR = os.path.join(CACHE_DIR, 'sft' + LABEL_TAG)
os.makedirs(SFT_DIR, exist_ok=True)
SFT_DATA = os.path.join(SFT_DIR, f'sft_data_{N_SFT}_{SEED}.json')         # train records (the adapters were trained on these)
SFT_TEST = os.path.join(SFT_DIR, f'sft_test_{len(cmva_eval)}_{SEED}.json')

def sft_prompts(prof, rules, examples):
    return {'sft_no_rag': cmva_prompt(prof, short=True),
            'sft_rag_stance': cmva_prompt(prof, rules, examples, short=True, stance=True)}

if os.path.exists(SFT_DATA):
    sft_train = json.load(open(SFT_DATA))['train']
else:
    tr = train_df.dropna(subset=[A_COL]).sample(N_SFT, random_state=SEED).reset_index(drop=True)
    sft_train = []
    for (_, row), e in zip(tr.iterrows(), embed_texts(tr[Q_COL].astype(str).tolist())):
        rules, ex = rag_context(row[Q_COL], row['foundations'], e, exclude_q=row[Q_COL], clip_chars=EX_CHARS)
        sft_train.append({'q': str(row[Q_COL]), 'target': str(row[A_COL]).strip(),
                          'prompts': sft_prompts(row['foundations'], rules, ex)})
    json.dump({'train': sft_train}, open(SFT_DATA, 'w'))

if os.path.exists(SFT_TEST):
    sft_test = json.load(open(SFT_TEST))
else:
    sft_test = []
    for k, ((_, row), e) in enumerate(zip(cmva_eval.iterrows(), cmva_q_emb), 1):
        rules, ex = rag_context(row[Q_COL], row['foundations'], e, clip_chars=EX_CHARS)
        sft_test.append({'row': k, 'key': row['key'], 'q': str(row[Q_COL]),
                         'prompts': sft_prompts(row['foundations'], rules, ex)})
    json.dump(sft_test, open(SFT_TEST, 'w'))
assert [r['key'] for r in sft_test] == cmva_eval['key'].tolist(), 'SFT test prompts are for different rows'

ADAPTERS = {v: os.path.join(SFT_DIR, f'adapter_{v}') for v in SFT_VARIANTS}
SFT_GEN = {v: os.path.join(SFT_DIR, f'gen_{v}_{N_SFT}_by_key.json') for v in SFT_VARIANTS}
sft_done = {v: json.load(open(p)) if os.path.exists(p) else {} for v, p in SFT_GEN.items()}
need_train = [v for v in SFT_VARIANTS if not os.path.exists(os.path.join(ADAPTERS[v], 'adapter_config.json'))]
need_gen = [v for v in SFT_VARIANTS if any(r['key'] not in sft_done[v] for r in sft_test)]
print(f'SFT: {len(sft_train)} train / {len(sft_test)} test rows | to train: {need_train or "none"} | to generate: {need_gen or "none"}')

# %% ===== Cell 10 (section 7) =====
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          Trainer, TrainingArguments, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

MAX_LEN, MAX_TARGET, EOT = 1024, 96, '<|eot_id|>'
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)   # T4 has no bf16

def load_4bit():
    return AutoModelForCausalLM.from_pretrained(HF_MODEL, quantization_config=BNB, device_map={'': 0},
                                                torch_dtype=torch.float16)

def chat_prompt(system, question):
    return tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': question}],
                                   tokenize=False, add_generation_prompt=True, date_string='26 Jul 2024')

def encode(rec, variant):
    p = tok(chat_prompt(rec['prompts'][variant], rec['q']), add_special_tokens=False)['input_ids']
    t = tok(rec['target'] + EOT, add_special_tokens=False)['input_ids'][:MAX_TARGET]
    if len(p) + len(t) > MAX_LEN:
        return None
    return {'input_ids': p + t, 'attention_mask': [1] * (len(p) + len(t)), 'labels': [-100] * len(p) + t}

def train_adapter(variant):
    data = [x for x in (encode(r, variant) for r in sft_train) if x]
    print(f"{variant}: {len(data)} examples, mean {np.mean([len(x['input_ids']) for x in data]):.0f} tokens")
    model = prepare_model_for_kbit_training(load_4bit(), use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
                                             target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                                             'gate_proj', 'up_proj', 'down_proj']))
    for p in model.parameters():                # fp32 adapter weights so fp16 mixed precision can scale grads
        if p.requires_grad:
            p.data = p.data.float()
    kw = dict(output_dir=f'/tmp/sft_tmp_{variant}', per_device_train_batch_size=1, gradient_accumulation_steps=16,
              num_train_epochs=1, learning_rate=2e-4, lr_scheduler_type='cosine',
              warmup_steps=max(1, len(data) // 16 // 30), logging_steps=25, save_strategy='no',
              fp16=True, optim='paged_adamw_8bit', report_to='none', seed=SEED,
              gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
              remove_unused_columns=False)
    accepted = inspect.signature(TrainingArguments.__init__).parameters   # option names differ across versions
    Trainer(model=model, args=TrainingArguments(**{k: v for k, v in kw.items() if k in accepted}), train_dataset=data,
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
    model.save_pretrained(ADAPTERS[variant])
    del model; gc.collect(); torch.cuda.empty_cache()

def sft_generate(variant, batch_size=8):
    done, todo = sft_done[variant], [r for r in sft_test if r['key'] not in sft_done[variant]]
    model = PeftModel.from_pretrained(load_4bit(), ADAPTERS[variant]).eval()
    tok.padding_side, tok.truncation_side = 'left', 'left'
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        enc = tok([chat_prompt(r['prompts'][variant], r['q']) for r in chunk], return_tensors='pt', padding=True,
                  truncation=True, max_length=MAX_LEN, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.convert_tokens_to_ids(EOT))
        for r, o in zip(chunk, tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            done[r['key']] = o.strip()
        if (i // batch_size) % 25 == 0:
            json.dump(done, open(SFT_GEN[variant], 'w'))
    json.dump(done, open(SFT_GEN[variant], 'w'))
    tok.padding_side = 'right'
    del model; gc.collect(); torch.cuda.empty_cache()

if need_train or need_gen:
    # Free the GPU: drop the reranker and stop Ollama (it holds the GGUF model)
    globals().pop('RERANKER', None); _ce_cache.clear()
    subprocess.run(['pkill', '-f', 'ollama'], check=False); _pulled.clear()
    gc.collect(); torch.cuda.empty_cache(); time.sleep(5)
    print(f'GPU memory held by PyTorch: {torch.cuda.memory_allocated() / 2**30:.2f} GiB')
    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    if tok.pad_token is None:
        tok.pad_token = '<|finetune_right_pad_id|>' if '<|finetune_right_pad_id|>' in tok.get_vocab() else tok.eos_token
    for v in need_train:
        train_adapter(v)
    for v in need_gen:
        sft_generate(v)

sft_rows = pd.DataFrame([x for v in SFT_VARIANTS
                         for x in result_rows(v, [sft_done[v][key] for key in cmva_eval['key']])])
print('fine-tuned replies:', sft_rows.groupby('condition').size().to_dict())
