"""Fine-tune TimesFM-3 on QT beats and compare with the frozen model and the templates.

Records are split into folds, so a test record is never used for training or early stopping.
Methods: head (output layer only), lora and dora (PEFT library), full (every weight).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

import qt_context as q

METHODS = ['head', 'lora', 'dora', 'full']


def load_records(data):
    out = {}
    for path in sorted(data.glob('*.q1c')):
        name = path.stem
        record = wfdb.rdrecord(str(data / name))
        ann = wfdb.rdann(str(data / name), 'q1c')
        items = list(q.targets(record.p_signal[:, 0], q.beats_from_annotation(ann.sample, ann.symbol)))
        if items:
            out[name] = items
    return out


def split(names, fold, folds, seed):
    """Record-level train, validation and test names."""
    order = np.random.default_rng(seed).permutation(sorted(names))
    test = list(order[fold::folds])
    rest = [n for n in order if n not in test]
    nval = max(1, round(.15 * len(rest)))
    return rest[nval:], rest[:nval], test


def batch_tensors(items, ks, device):
    """Left-pad contexts to a shared multiple of the 32-sample patch, as inference does."""
    contexts = [t['past'][t['starts'][k]:] for t, k in zip(items, ks)]
    length = -(-max(map(len, contexts)) // 32) * 32
    x = np.zeros((len(items), 1, length), 'float32')
    mask = np.ones((len(items), length), bool)
    for i, c in enumerate(contexts):
        x[i, 0, -len(c):] = c
        mask[i, -len(c):] = False
    y = np.stack([t['y'] for t in items]).astype('float32')
    return (torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device),
            torch.from_numpy(y).to(device))


def pinball(model, items, ks, device):
    x, mask, y = batch_tensors(items, ks, device)
    decode = type(model).decode.__wrapped__          # decode() without its no_grad wrapper
    out = decode(model, x, horizon=q.H, mask=mask)[:, 0, :q.H]
    levels = torch.tensor(model.quantiles, device=device, dtype=out.dtype)
    error = y[..., None] - out
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def prepare(model, method, rank):
    """Set which weights train. Returns the module to call and to save."""
    if method == 'full':
        model.requires_grad_(True)
        return model
    model.requires_grad_(False)
    if method == 'head':
        model.output_head.requires_grad_(True)
        return model
    from peft import LoraConfig, get_peft_model
    config = LoraConfig(r=rank, lora_alpha=rank, use_dora=method == 'dora',
                        target_modules=['query_proj', 'key_proj', 'value_proj', 'out_proj', 'ff0', 'ff1'])
    return get_peft_model(model, config)


def train(wrapped, data, train_names, val_names, args, lr):
    base = wrapped.get_base_model() if hasattr(wrapped, 'get_base_model') else wrapped
    params = [p for p in wrapped.parameters() if p.requires_grad]
    print(f'  trainable parameters: {sum(p.numel() for p in params):,}')
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    items = [t for n in train_names for t in data[n]]
    val = [t for n in val_names for t in data[n]]
    val_ks = [q.CONTEXT_BEATS[i % len(q.CONTEXT_BEATS)] for i in range(len(val))]
    rng = np.random.default_rng(args.seed)

    def validate():
        wrapped.eval()
        with torch.no_grad():
            total = sum(pinball(base, val[i:i + args.batch], val_ks[i:i + args.batch], args.device).item()
                        * len(val[i:i + args.batch]) for i in range(0, len(val), args.batch))
        return total / len(val)

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in wrapped.named_parameters() if p.requires_grad}

    best, state, history, stale = validate(), snapshot(), [], 0      # epoch 0 = frozen model
    history.append(dict(epoch=0, train_loss=np.nan, val_loss=best))
    for epoch in range(1, args.epochs + 1):
        wrapped.train()
        order, losses, start = rng.permutation(len(items)), [], time.time()
        steps = -(-len(items) // args.batch)
        for step in range(steps):
            chunk = [items[i] for i in order[step * args.batch:(step + 1) * args.batch]]
            k = int(rng.choice(q.CONTEXT_BEATS))          # one model serves every context length
            optimiser.zero_grad()
            loss = pinball(base, chunk, [k] * len(chunk), args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimiser.step()
            losses.append(loss.item())
            if step == 4:
                print(f'  about {(time.time() - start) / 5 * steps / 60:.0f} min per epoch', flush=True)
        score = validate()
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=score))
        print(f'  epoch {epoch}: train {np.mean(losses):.5f}  val {score:.5f}', flush=True)
        if score < best:
            best, state, stale = score, snapshot(), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    with torch.no_grad():
        for n, p in wrapped.named_parameters():
            if n in state:
                p.copy_(state[n])
    wrapped.eval()
    return history


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--out', type=Path, default=Path('results_finetune'))
    a.add_argument('--model', default='google/timesfm-3.0-pytorch')
    a.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a.add_argument('--methods', nargs='+', default=['head', 'lora', 'full'], choices=METHODS)
    a.add_argument('--folds', type=int, default=5)
    a.add_argument('--run-folds', type=int, nargs='+', default=[0], help='which folds to run')
    a.add_argument('--epochs', type=int, default=5)
    a.add_argument('--patience', type=int, default=2)
    a.add_argument('--batch', type=int, default=4)
    a.add_argument('--rank', type=int, default=8)
    a.add_argument('--lr', type=float, help='override the per-method learning rate')
    a.add_argument('--seed', type=int, default=0)
    args = a.parse_args()
    rates = dict(head=1e-4, lora=1e-4, dora=1e-4, full=1e-5)

    from timesfm3 import TimesFM3Forecaster
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_records(args.data)
    if len(data) < args.folds:
        raise SystemExit(f'need at least {args.folds} records with targets in {args.data}, found {len(data)}')
    for fold in args.run_folds:
        train_names, val_names, test_names = split(data, fold, args.folds, args.seed)
        for method in ['frozen'] + args.methods:
            target = args.out / f'fold{fold}_{method}.csv'
            if target.exists():
                print('skip (already done)', target)
                continue
            print(f'fold {fold}, {method}: {len(train_names)} train / {len(val_names)} val / '
                  f'{len(test_names)} test records', flush=True)
            torch.manual_seed(args.seed)
            forecaster = TimesFM3Forecaster.from_pretrained(args.model, device=args.device)
            if method != 'frozen':
                wrapped = prepare(forecaster.model, method, args.rank)
                history = train(wrapped, data, train_names, val_names, args, args.lr or rates[method])
                pd.DataFrame(history).to_csv(args.out / f'fold{fold}_{method}_history.csv', index=False)
                forecaster.model = (wrapped.merge_and_unload() if hasattr(wrapped, 'merge_and_unload')
                                    else wrapped).eval()
            rows = []
            for name in test_names:
                items = data[name]
                for k in q.CONTEXT_BEATS:
                    contexts = [t['past'][t['starts'][k]:].astype('float32') for t in items]
                    preds = {f'{method}_k{k}': [r.forecast[:q.H]
                                                for r in forecaster.predict_batch(contexts, horizon=q.H)]}
                    if method == 'frozen':
                        preds[f'template_k{k}'] = [q.template(t['past'], t['peaks'], k, t['rr']) for t in items]
                    for label, values in preds.items():
                        rows += [dict(record=name, origin=t['origin'], method=label, fold=fold,
                                      skipped=t['skipped'], **q.score(p, t)) for t, p in zip(items, values)]
            pd.DataFrame(rows).to_csv(target, index=False)
            del forecaster

    # Combine whatever folds are finished, using only methods present in all of them.
    done = {m: {f for f in range(args.folds) if (args.out / f'fold{f}_{m}.csv').exists()}
            for m in ['frozen'] + METHODS}
    methods = [m for m in done if done[m] >= set(args.run_folds)]
    folds = sorted(set.intersection(*(done[m] for m in methods)))
    df = pd.concat(pd.read_csv(args.out / f'fold{f}_{m}.csv') for f in folds for m in methods)
    df.to_csv(args.out / 'per_target.csv', index=False)
    pairs = [(f'{m}_k{k}', f'{ref}_k{k}') for ref in ('frozen', 'template')
             for m in methods if m != ref for k in q.CONTEXT_BEATS]
    print('folds combined:', folds, 'test records:', df.record.nunique())
    q.analyse(df, args.out, pairs=pairs)
    q.analyse(df, args.out, suffix='_aligned', metrics=q.ALIGNED, pairs=pairs)


if __name__ == '__main__':
    main()
