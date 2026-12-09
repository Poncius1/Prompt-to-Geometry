"""Fine-tune the compact Pons3D semantic planner; previous runs are untouched."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from forge3d.dataset import ROOT
from forge3d.dataset_v3 import DATA_V3, PREFIX_V3, generate_v3
from forge3d.model import BASE_MODEL, MODEL_V2, MODEL_V3


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--initial',choices=['v2','small','base'],default='v2',help='v2: continue trained small; base: larger FLAN-T5-base from upstream')
    parser.add_argument('--epochs',type=float,default=3)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--accumulation',type=int,default=4)
    parser.add_argument('--learning-rate',type=float,default=1e-4)
    parser.add_argument('--max-steps',type=int,default=-1)
    parser.add_argument('--max-minutes',type=float,default=0,help='Stop and save after this soft training-time budget; 0 disables it')
    parser.add_argument('--count',type=int,default=24000)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--keep-duplicates',action='store_true',help='Keep repeated synthetic prompts for an ablation')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--run-name',default='v3',help='Separate experiment/checkpoints under artifacts; use a new name for ablations')
    args=parser.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, TrainerCallback, set_seed)

    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable.')
    if args.batch_size<1 or args.accumulation<1 or args.epochs<=0 or args.max_minutes<0:
        parser.error('Invalid training parameters.')
    if not args.run_name.replace('-','').replace('_','').isalnum():
        parser.error('Use a simple run name.')
    set_seed(42)
    if not (DATA_V3/'train.jsonl').exists():
        generate_v3(count=args.count)
    initial={'v2':str(MODEL_V2),'small':BASE_MODEL,'base':'google/flan-t5-base'}[args.initial]
    if args.initial=='v2' and not MODEL_V2.exists():
        raise SystemExit('v2 missing; use --initial small or --initial base.')
    if args.resume:
        # Tokenizer is saved by Trainer in the checkpoint; the architecture must match the selected run.
        initial=str(args.resume)
    print(f'Initializing from {initial}')
    dataset=load_dataset('json',data_files={s:str(DATA_V3/f'{s}.jsonl') for s in ('train','validation')})
    if not args.keep_duplicates:
        for split in dataset:
            seen=set()
            indices=[]
            for index,prompt in enumerate(dataset[split]['prompt']):
                key=prompt.casefold()
                if key not in seen:
                    seen.add(key)
                    indices.append(index)
            dataset[split]=dataset[split].select(indices)
    print('Unique training/validation counts:', {k:len(v) for k,v in dataset.items()})
    tokenizer=AutoTokenizer.from_pretrained(initial)
    model=AutoModelForSeq2SeqLM.from_pretrained(initial)
    def tokenize(batch):
        inputs=tokenizer([PREFIX_V3+p for p in batch['prompt']],truncation=False)
        inputs['labels']=tokenizer(text_target=batch['target'],truncation=False)['input_ids']
        if max(map(len,inputs['input_ids']))>256 or max(map(len,inputs['labels']))>96:
            raise ValueError('Dataset exceeds the token budget; refusing silent truncation.')
        return inputs
    encoded=dataset.map(tokenize,batched=True,remove_columns=dataset['train'].column_names)
    train_data,val_data=encoded['train'],encoded['validation']
    if args.smoke:
        train_data=train_data.select(range(min(160,len(train_data))))
        val_data=val_data.select(range(min(24,len(val_data))))
    run=ROOT/'artifacts'/('smoke_v3' if args.smoke else f'checkpoints_{args.run_name}')
    destination=run/'model' if args.smoke else MODEL_V3 if args.run_name=='v3' else ROOT/'artifacts'/'models'/f'pons3d-t5-{args.run_name}'
    if destination.exists() and not args.resume and not args.smoke:
        raise SystemExit(f'{destination} already exists. Use a new --run-name or --resume; do not overwrite a completed model.')
    config=Seq2SeqTrainingArguments(output_dir=str(run),num_train_epochs=args.epochs,max_steps=10 if args.smoke else args.max_steps,
        per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,gradient_accumulation_steps=args.accumulation,
        learning_rate=args.learning_rate,optim='adamw_torch',fp16=False,bf16=False,use_cpu=args.cpu,dataloader_num_workers=0,seed=42,
        eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,logging_steps=25,logging_first_step=True,
        report_to='none',predict_with_generate=False,save_safetensors=True)
    class TimeLimit(TrainerCallback):
        def on_train_begin(self,args,state,control,**kwargs):
            self.start=perf_counter()
        def on_step_end(self,args_,state,control,**kwargs):
            if args.max_minutes and perf_counter()-self.start>=args.max_minutes*60:
                control.should_training_stop=True
                control.should_save=True
                control.should_evaluate=True
            return control
    trainer=Seq2SeqTrainer(model=model,args=config,train_dataset=train_data,eval_dataset=val_data,processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer,model=model),callbacks=[TimeLimit()])
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(str(destination))
    metrics=trainer.evaluate()
    if torch.cuda.is_available() and not args.cpu:
        metrics['peak_allocated_vram_gib']=torch.cuda.max_memory_allocated()/1024**3
    metrics.update(initial=initial,train_examples=len(train_data),validation_examples=len(val_data),optimizer_steps=trainer.state.global_step,
                   parameter_count=sum(p.numel() for p in model.parameters()))
    (run/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2),encoding='utf-8')
    (run/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(f'Model saved to {destination}')


if __name__=='__main__':
    main()
