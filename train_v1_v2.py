import argparse
import json
from pathlib import Path

from forge3d.dataset import DATA_DIR, PREFIX, ROOT, generate_dataset
from forge3d.model import BASE_MODEL, MODEL_DIR, MODEL_V2
from forge3d.dataset_v2 import DATA_V2, generate_v2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['1', '2'], default='2')
    parser.add_argument('--from-base', action='store_true')
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check setup or explicitly use --cpu.')
    set_seed(42)
    v2 = args.version == '2'
    data_dir = DATA_V2 if v2 else DATA_DIR
    if not (data_dir / 'train.jsonl').exists():
        generate_v2() if v2 else generate_dataset()
    initial = str(MODEL_DIR) if v2 and MODEL_DIR.exists() and not args.from_base else BASE_MODEL
    print(f'Initializing from {initial}')
    dataset = load_dataset('json', data_files={s: str(data_dir / f'{s}.jsonl') for s in ('train', 'validation')})
    tokenizer = AutoTokenizer.from_pretrained(initial)
    model = AutoModelForSeq2SeqLM.from_pretrained(initial)

    def tokenize(batch):
        inputs = tokenizer([PREFIX + p for p in batch['prompt']], truncation=False)
        inputs['labels'] = tokenizer(text_target=batch['target'], truncation=False)['input_ids']
        if max(map(len, inputs['input_ids'])) > 256 or max(map(len, inputs['labels'])) > (512 if v2 else 128):
            raise ValueError('Dataset exceeds token budget; refusing silent truncation.')
        return inputs

    encoded = dataset.map(tokenize, batched=True, remove_columns=dataset['train'].column_names)
    smoke = args.smoke
    run_dir = ROOT / 'artifacts' / (('smoke_v2' if smoke else 'checkpoints_v2') if v2 else ('smoke' if smoke else 'checkpoints'))
    model_dir = run_dir / 'model' if smoke else (MODEL_V2 if v2 else MODEL_DIR)
    if model_dir.exists() and not smoke and not args.resume:
        raise SystemExit(f"Existing model: {model_dir}. Back it up before retraining.")
    config = Seq2SeqTrainingArguments(
        output_dir=str(run_dir), num_train_epochs=args.epochs, max_steps=10 if smoke else args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation, learning_rate=1e-4, optim='adamw_torch',
        fp16=False, bf16=False, use_cpu=args.cpu, dataloader_num_workers=0, seed=42,
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=1, logging_steps=10,
        logging_first_step=True, report_to='none', predict_with_generate=False,
        load_best_model_at_end=False, save_safetensors=True,
    )
    train_data = encoded['train']
    val_data = encoded['validation']
    if smoke:
        train_data = train_data.select(range(min(160, len(train_data))))
        val_data = val_data.select(range(min(24, len(val_data))))
    trainer = Seq2SeqTrainer(model=model, args=config, train_dataset=train_data, eval_dataset=val_data,
                            processing_class=tokenizer, data_collator=DataCollatorForSeq2Seq(tokenizer, model=model))
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    metrics = trainer.evaluate()
    if torch.cuda.is_available() and not args.cpu:
        metrics['peak_allocated_vram_gib'] = torch.cuda.max_memory_allocated() / 1024**3
    (run_dir / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2), encoding='utf-8')
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(f'Model saved to {model_dir}')


if __name__ == '__main__':
    main()
